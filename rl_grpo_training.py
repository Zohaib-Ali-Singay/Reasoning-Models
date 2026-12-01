"""RLVR with clipped GRPO and a sequence-level baseline."""

import csv
import hashlib
import json
import math
import random
import time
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


def response_logprobs(model, token_ids, prompt_len, temperature=1.0, top_p=1.0):
    logits = model(token_ids.unsqueeze(0)).squeeze(0)[prompt_len - 1:-1]
    logprobs = policy_logprobs(logits, temperature, top_p)
    return logprobs.gather(1, token_ids[prompt_len:].unsqueeze(-1)).squeeze(-1)


def sequence_logprob(model, token_ids, prompt_len, temperature=1.0, top_p=1.0):
    return response_logprobs(model, token_ids, prompt_len, temperature, top_p).sum()


@torch.no_grad()
def _sample_group(model, tokenizer, example, device, num_rollouts, max_new_tokens,
                  temperature, top_p, use_bf16_autocast):
    prompt = render_prompt(example["problem"])
    rollouts, samples, rewards = [], [], []
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16,
                        enabled=use_bf16_autocast):
        for _ in range(num_rollouts):
            ids, length, response = sample_response(
                model, tokenizer, prompt, device, max_new_tokens, temperature, top_p
            )
            verdict, answer = grade_response(response, example["answer"])
            reward = float(verdict == Verdict.CORRECT)
            rollouts.append((ids, length))
            rewards.append(reward)
            samples.append({
                "text": response, "answer": answer, "verdict": verdict.value,
                "reward": reward, "gen_len": ids.numel() - length,
            })
    values = torch.tensor(rewards, device=device)
    advantages = (values - values.mean()) / (values.std() + 1e-4)
    return rollouts, advantages, {
        "rewards": rewards, "advantages": advantages.tolist(), "samples": samples,
        "no_signal": min(rewards) == max(rewards),
    }


def _score_group(model, rollouts, device, temperature, top_p, use_bf16_autocast):
    # Give sampling and differentiable scoring separate autocast caches.
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16,
                        enabled=use_bf16_autocast):
        scores = [response_logprobs(model, ids, length, temperature, top_p)
                  for ids, length in rollouts]
    if not torch.stack([torch.isfinite(score).all() for score in scores]).all():
        raise FloatingPointError("Non-finite sampled-token log probability. Try top_p=1.0.")
    return scores


def compute_grpo_loss(
    model, tokenizer, example, device, num_rollouts=2, max_new_tokens=256,
    temperature=1.0, top_p=1.0, *, use_bf16_autocast=False,
):
    """Compute the sequence-level baseline loss for callers using the original API."""
    if num_rollouts < 2:
        raise ValueError("num_rollouts must be at least two")
    was_training = model.training
    model.eval()
    try:
        rollouts, advantages, stats = _sample_group(
            model, tokenizer, example, device, num_rollouts, max_new_tokens,
            temperature, top_p, use_bf16_autocast,
        )
        if stats["no_signal"]:
            loss = next(model.parameters()).reshape(-1)[0].float() * 0
        else:
            scores = _score_group(
                model, rollouts, device, temperature, top_p, use_bf16_autocast,
            )
            loss = -(advantages * torch.stack([value.sum() for value in scores])).mean()
        return {**stats, "loss": loss.item(), "pg_loss": loss.item(), "loss_tensor": loss}
    finally:
        model.train(was_training)


def clipped_grpo_loss(current, old, reference, advantages, epsilon, beta):
    """Average per-token contributions within each response, then across responses."""
    objectives, penalties, clipped = [], [], []
    for index, (new_logp, old_logp) in enumerate(zip(current, old)):
        ratio = (new_logp - old_logp).exp()
        bounded = ratio.clamp(1 - epsilon, 1 + epsilon)
        advantage = advantages[index]
        policy = ratio * advantage
        clipped_policy = bounded * advantage
        objectives.append(-torch.minimum(policy, clipped_policy).mean())
        clipped.append((clipped_policy < policy).float().mean())
        if beta:
            log_ratio = reference[index] - new_logp
            penalties.append((log_ratio.expm1() - log_ratio).mean())

    policy_loss = torch.stack(objectives).mean()
    kl = torch.stack(penalties).mean() if penalties else policy_loss.new_zeros(())
    return policy_loss + beta * kl, kl, torch.stack(clipped).mean()


def _update_policy(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def _train_clipped_group(
    model, reference, optimizer, tokenizer, example, device, num_rollouts,
    max_new_tokens, temperature, top_p, use_bf16_autocast, epsilon, beta, updates,
):
    model.eval()
    try:
        rollouts, advantages, stats = _sample_group(
            model, tokenizer, example, device, num_rollouts, max_new_tokens,
            temperature, top_p, use_bf16_autocast,
        )
        if stats["no_signal"]:
            return {**stats, "loss": 0.0, "reference_kl": 0.0,
                    "clip_fraction": 0.0, "optimizer_updates": 0}

        reference_scores = None
        if beta:
            with torch.no_grad():
                reference_scores = _score_group(
                    reference, rollouts, device, temperature, top_p, use_bf16_autocast,
                )

        for update in range(updates):
            current = _score_group(
                model, rollouts, device, temperature, top_p, use_bf16_autocast,
            )
            if update == 0:
                # Same weights as rollout generation. Keep this denominator
                # fixed across all updates to this group.
                old = [value.detach() for value in current]
            loss, kl, clip_fraction = clipped_grpo_loss(
                current, old, reference_scores, advantages, epsilon, beta,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("The clipped GRPO loss became non-finite")
            _update_policy(model, optimizer, loss)

        return {**stats, "loss": loss.item(), "reference_kl": kl.item(),
                "clip_fraction": clip_fraction.item(), "optimizer_updates": updates}
    finally:
        model.train()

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
    clip_epsilon=None,
    kl_beta=0.0,
    policy_updates=1,
    reference_model=None,
    reference_id=None,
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

    if not math.isfinite(kl_beta) or kl_beta < 0 or policy_updates < 1:
        raise ValueError("KL coefficient must be finite and non-negative, and policy updates positive")
    if clip_epsilon is None:
        if kl_beta or policy_updates != 1 or reference_model is not None:
            raise ValueError("KL and multiple policy updates require a clipped objective")
    else:
        if not 0 < clip_epsilon < 1:
            raise ValueError("Clip epsilon must be between zero and one")
        if top_p not in (None, 1.0):
            raise ValueError("Clipped GRPO requires full-support sampling (top_p=1.0)")
        if kl_beta:
            if reference_model is None or reference_model is model or not reference_id:
                raise ValueError("KL requires a separate frozen reference and a reference ID")
            reference_model.requires_grad_(False).eval()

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

    if clip_epsilon is not None:
        settings.update(clip_epsilon=clip_epsilon, kl_beta=kl_beta,
                        policy_updates=policy_updates, reference_id=reference_id)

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
        started = time.perf_counter()
        example = math_data[order[step % len(order)]]
        if clip_epsilon is None:
            stats = compute_grpo_loss(
                model, tokenizer, example, device, num_rollouts, max_new_tokens,
                temperature, top_p, use_bf16_autocast=use_bf16_autocast,
            )
            if not stats["no_signal"]:
                _update_policy(model, optimizer, stats["loss_tensor"])
            del stats["loss_tensor"]
        else:
            stats = _train_clipped_group(
                model, reference_model, optimizer, tokenizer, example, device,
                num_rollouts, max_new_tokens, temperature, top_p, use_bf16_autocast,
                clip_epsilon, kl_beta, policy_updates,
            )

        verdicts = Counter(sample["verdict"] for sample in stats["samples"])
        reward_avg = sum(stats["rewards"]) / num_rollouts
        avg_len = sum(sample["gen_len"] for sample in stats["samples"]) / num_rollouts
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
        if clip_epsilon is not None:
            history[-1].update({key: stats[key] for key in
                                ("reference_kl", "clip_fraction", "optimizer_updates")})
        _save_metrics(metrics, history)
        diagnostics = ""
        if clip_epsilon is not None:
            diagnostics = (
                f" updates={stats['optimizer_updates']} kl={stats['reference_kl']:.6f}"
                f" clip_fraction={stats['clip_fraction']:.3f}"
            )
        print(
            f"[Step {completed}/{steps}] loss={stats['loss']:.4f} "
            f"reward_avg={reward_avg:.3f} avg_resp_len={avg_len:.1f} "
            f"no_signal={stats['no_signal']}{diagnostics} "
            f"group_seconds={time.perf_counter() - started:.1f}", flush=True,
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
