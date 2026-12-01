"""RLVR with a simplified group-relative, sequence-level policy gradient."""

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from math_verifier import Verdict, compare_answers, get_last_boxed, grade_response
from reasoning_model import KVCache


def grade_answer(pred_text, gt_text):
    return compare_answers(pred_text, gt_text) == Verdict.CORRECT


def reward_rlvr(answer_text, ground_truth):
    verdict, _ = grade_response(answer_text, ground_truth)
    return float(verdict == Verdict.CORRECT)


def _top_p_mask(probas, top_p):
    sorted_probas, sorted_idx = probas.sort(dim=-1, descending=True, stable=True)
    keep = sorted_probas.cumsum(dim=-1) - sorted_probas < top_p
    keep[..., 0] = True
    return torch.zeros_like(keep).scatter(-1, sorted_idx, keep)


def top_p_filter(probas, top_p):
    if top_p is None or top_p >= 1.0:
        return probas
    filtered = probas.masked_fill(~_top_p_mask(probas, top_p), 0.0)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def policy_logprobs(logits, temperature, top_p):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    logprobs = torch.log_softmax(logits.float() / temperature, dim=-1)
    if top_p is None or top_p == 1:
        return logprobs
    keep = _top_p_mask(logprobs.exp(), top_p)
    logprobs = logprobs.masked_fill(~keep, -torch.inf)
    return logprobs - torch.logsumexp(logprobs, dim=-1, keepdim=True)


def render_prompt(prompt):
    return (
        "You are a helpful math assistant.\n"
        "Answer the question and write the final result on a new line as:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )


@torch.no_grad()
def sample_response(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=512,
    temperature=1.0,
    top_p=1.0,
):
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("The prompt produced no tokens")
    if max_new_tokens < 1 or len(token_ids) + max_new_tokens > model.cfg["context_length"]:
        raise ValueError("Prompt plus generated tokens must fit the model context")
    input_ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    cache = KVCache(model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]
    generated = []
    for index in range(max_new_tokens):
        next_token = torch.multinomial(
            policy_logprobs(logits, temperature, top_p).exp(), num_samples=1
        )
        token_id = next_token.item()
        generated.append(token_id)
        if token_id == tokenizer.eos_token_id or index + 1 == max_new_tokens:
            break
        logits = model(next_token, cache=cache)[:, -1]

    full_token_ids = torch.cat((input_ids, input_ids.new_tensor(generated)))
    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)


def sequence_logprob(model, token_ids, prompt_len, temperature=1.0, top_p=1.0):
    logits = model(token_ids.unsqueeze(0)).squeeze(0)[prompt_len - 1:-1]
    logprobs = policy_logprobs(logits, temperature, top_p)
    selected = logprobs.gather(1, token_ids[prompt_len:].unsqueeze(-1))
    return selected.sum()


def compute_grpo_loss(
    model,
    tokenizer,
    example,
    device,
    num_rollouts=2,
    max_new_tokens=256,
    temperature=1.0,
    top_p=1.0,
    *,
    use_bf16_autocast=False,
):
    if num_rollouts < 2:
        raise ValueError("num_rollouts must be at least two")
    prompt = render_prompt(example["problem"])
    samples, rollouts, roll_rewards = [], [], []
    was_training = model.training
    model.eval()
    try:
        # Give sampling and scoring distinct autocast caches. Sampling casts
        # weights under no_grad; those casts must not be reused for backward.
        device_type = torch.device(device).type
        with torch.no_grad(), torch.autocast(
            device_type, dtype=torch.bfloat16, enabled=use_bf16_autocast
        ):
            for _ in range(num_rollouts):
                token_ids, prompt_len, text = sample_response(
                    model, tokenizer, prompt, device, max_new_tokens, temperature, top_p
                )
                verdict, answer = grade_response(text, example["answer"])
                reward = float(verdict == Verdict.CORRECT)
                rollouts.append((token_ids, prompt_len))
                roll_rewards.append(reward)
                samples.append({
                    "text": text,
                    "answer": answer,
                    "verdict": verdict.value,
                    "reward": reward,
                    "gen_len": token_ids.numel() - prompt_len,
                })

        rewards = torch.tensor(roll_rewards, device=device)
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
        no_signal = min(roll_rewards) == max(roll_rewards)
        if no_signal:
            loss = next(model.parameters()).reshape(-1)[0].float() * 0
        else:
            with torch.autocast(
                device_type, dtype=torch.bfloat16, enabled=use_bf16_autocast
            ):
                logps = torch.stack([
                    sequence_logprob(model, ids, length, temperature, top_p)
                    for ids, length in rollouts
                ])
            if not torch.isfinite(logps).all():
                raise FloatingPointError(
                    "A sampled token had non-finite log probability during scoring. "
                    "Use top_p=1.0 to avoid a cutoff that is sensitive to rounding."
                )
            loss = -(advantages * logps).mean()

        return {
            "loss": loss.item(),
            "pg_loss": loss.item(),
            "rewards": roll_rewards,
            "advantages": advantages.tolist(),
            "samples": samples,
            "no_signal": no_signal,
            "loss_tensor": loss,
        }
    finally:
        model.train(was_training)


def _atomic_write(path, write, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w+b" if binary else "w"
    kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
    with NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **kwargs) as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.flush()
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _save_metrics(path, history):
    def write(file):
        csv_writer = csv.DictWriter(file, fieldnames=list(history[0]))
        csv_writer.writeheader()
        csv_writer.writerows(history)

    _atomic_write(path, write)


def train_rlvr_grpo(
    model,
    tokenizer,
    math_data,
    device,
    steps=None,
    num_rollouts=2,
    max_new_tokens=256,
    temperature=1.0,
    top_p=1.0,
    lr=1e-5,
    checkpoint_every=50,
    checkpoint_dir=".",
    csv_log_path=None,
    *,
    seed=0,
    resume_from=None,
    checkpoint_metadata=None,
    use_bf16_autocast=False,
):
    if not math_data or any(
        not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("problem", "answer")
        ) for row in math_data
    ):
        raise ValueError("Training data must contain rows with non-empty problem and answer strings")
    steps = len(math_data) if steps is None else steps
    if steps < 1 or checkpoint_every < 0:
        raise ValueError("Provide at least one step and a non-negative checkpoint interval")
    if num_rollouts < 2 or max_new_tokens < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Provide at least two rollouts, positive generation length and learning rate")
    device = torch.device(device)
    if use_bf16_autocast and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 autocast requires a supported CUDA GPU")

    order = list(range(len(math_data)))
    random.Random(seed).shuffle(order)
    data = [[row["problem"], row["answer"]] for row in math_data]
    data_hash = hashlib.sha256(json.dumps(data).encode("utf-8")).hexdigest()
    settings = {
        "seed": seed,
        "data_sha256": data_hash,
        "device_type": device.type,
        "torch_version": str(torch.__version__),
        "model_config": {key: str(value) for key, value in model.cfg.items()},
        "num_rollouts": num_rollouts,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "lr": lr,
        "bf16_autocast": use_bf16_autocast,
        "metadata": checkpoint_metadata or {},
    }

    destination = Path(checkpoint_dir)
    checkpoint = destination / "checkpoint-latest.pth"
    metrics = Path(csv_log_path) if csv_log_path is not None else destination / "metrics.csv"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    first_step = 0

    if resume_from is not None:
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1 or state.get("settings") != settings:
            raise ValueError("Resume requires a training checkpoint and the original settings")
        first_step = state["step"]
        history = state["history"]
        if steps < first_step:
            raise ValueError("The target step cannot precede the checkpoint step")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        del state
        if history:
            _save_metrics(metrics, history)
        if first_step == steps:
            return model
    else:
        if checkpoint.exists() or metrics.exists():
            raise FileExistsError("This output already contains a run. Resume or choose a new directory.")
        torch.manual_seed(seed)

    model.train()
    for step in range(first_step, steps):
        optimizer.zero_grad(set_to_none=True)
        example = math_data[order[step % len(order)]]
        stats = compute_grpo_loss(
            model, tokenizer, example, device, num_rollouts, max_new_tokens,
            temperature, top_p, use_bf16_autocast=use_bf16_autocast,
        )

        if not stats["no_signal"]:
            stats["loss_tensor"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

        verdicts = Counter(sample["verdict"] for sample in stats["samples"])
        reward_avg = sum(stats["rewards"]) / num_rollouts
        avg_len = sum(sample["gen_len"] for sample in stats["samples"]) / num_rollouts
        del stats["loss_tensor"]
        completed = step + 1
        history.append({
            "step": completed,
            "total_steps": steps,
            "loss": stats["loss"],
            "reward_avg": reward_avg,
            "avg_resp_len": avg_len,
            "no_signal": int(stats["no_signal"]),
            **{verdict.value: verdicts[verdict.value] for verdict in Verdict},
        })
        _save_metrics(metrics, history)
        print(
            f"[Step {completed}/{steps}] loss={stats['loss']:.4f} "
            f"reward_avg={reward_avg:.3f} avg_resp_len={avg_len:.1f} "
            f"no_signal={stats['no_signal']}", flush=True,
        )

        if completed == steps or (checkpoint_every and completed % checkpoint_every == 0):
            state = {
                "format_version": 1,
                "step": completed,
                "settings": settings,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "history": history,
            }
            _atomic_write(checkpoint, lambda file: torch.save(state, file), binary=True)
            print(f"Saved checkpoint to {checkpoint}", flush=True)
    return model


if __name__ == "__main__":
    import sys

    from run_experiment import main

    main(["train", *sys.argv[1:]])
