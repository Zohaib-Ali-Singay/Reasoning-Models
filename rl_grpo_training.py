"""
Reinforcement learning code — RLVR with GRPO (Group Relative Policy Optimization).

This is the RL training part of the pipeline — it is separate from the base
model architecture (see reasoning_model.py, which defines Qwen3Model,
Qwen3Tokenizer, KVCache, get_device, etc., all imported below).

Pipeline implemented here:
  1. Math-answer verification/grading utilities             -> used to build
     a verifiable reward signal.
  2. top_p_filter                                            -> used for
     stochastic rollout sampling.
  3. render_prompt, sample_response, reward_rlvr             -> generate a
     rollout and score it.
  4. sequence_logprob                                        -> sequence-level
     log-probability of a rollout, used as the training signal.
  5. compute_grpo_loss                                       -> combines
     rollouts + rewards + advantages + logprobs into the GRPO policy
     gradient loss.
  6. train_rlvr_grpo                                         -> the full
     training loop (optimizer step, checkpointing, CSV logging).

Requires: torch, sympy, tokenizers
"""

import re
import time
from pathlib import Path

import torch

from reasoning_model import (
    Qwen3Model,
    Qwen3Tokenizer,
    KVCache,
    QWEN_CONFIG_06_B,
    get_device,
)


# =============================================================================
# Math answer verification / grading utilities
# (Used to build the verifiable reward signal for RLVR.)
# =============================================================================

def get_last_boxed(text):
    boxed_start_idx = text.rfind(r"\boxed")  # Find the last occurrence of "\boxed".
    if boxed_start_idx == -1:
        return None

    current_idx = boxed_start_idx + len(r"\boxed")  # Position after "\boxed".

    while current_idx < len(text) and text[current_idx].isspace():  # Skip whitespace.
        current_idx += 1

    if current_idx >= len(text) or text[current_idx] != "{":  # Expect opening brace.
        return None

    current_idx += 1
    brace_depth = 1
    content_start_idx = current_idx

    while current_idx < len(text) and brace_depth > 0:  # Parse braces with nesting.
        char = text[current_idx]
        if char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
        current_idx += 1

    if brace_depth != 0:  # Account for unbalanced braces.
        return None

    return text[content_start_idx:current_idx - 1]  # Content inside outer braces.


RE_NUMBER = re.compile(  # Regex for extracting numeric values from text.
    r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


def extract_final_candidate(text, fallback="number_then_full"):
    result = ""  # Default return value if nothing matches.

    if text:
        boxed = get_last_boxed(text.strip())  # Prefer the last boxed expression.
        if boxed:
            result = boxed.strip().strip("$ ")
        elif fallback in ("number_then_full", "number_only"):  # No boxed expr: fallback.
            m = RE_NUMBER.findall(text)
            if m:
                result = m[-1]  # Use the last number.
            elif fallback == "number_then_full":
                result = text  # Else return full text if no number is found.
    return result


LATEX_FIXES = [  # LaTeX formatting to be replaced (original -> new).
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\,|\\!|\\;|\\:", ""),
    (r"\\cdot", "*"),
    (r"\u00B7|\u00D7", "*"),
    (r"\\\^\\circ", ""),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"°", ""),
]

RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")  # Strip chat special tokens.
SUPERSCRIPT_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁽": "(", "⁾": ")",
}


def normalize_text(text):
    if not text:
        return ""
    text = RE_SPECIAL.sub("", text).strip()

    match = re.match(r"^[A-Za-z]\s*[.:]\s*(.+)$", text)  # Strip leading MC labels.
    if match:
        text = match.group(1)

    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)  # Remove degree markers.
    text = re.sub(r"\^\s*\\circ", "", text)
    text = text.replace("°", "")

    match = re.match(r"^\\text\{(?P<x>.+?)\}$", text)  # Unwrap \text{...}.
    if match:
        text = match.group("x")

    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)  # Strip math wrappers.

    for pat, rep in LATEX_FIXES:  # LaTeX canonicalization.
        text = re.sub(pat, rep, text)

    def convert_superscripts(s, base=None):
        converted = "".join(
            SUPERSCRIPT_MAP[ch] if ch in SUPERSCRIPT_MAP else ch
            for ch in s
        )
        if base is None:
            return converted
        return f"{base}**{converted}"

    text = re.sub(
        r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
        lambda m: convert_superscripts(m.group(2), base=m.group(1)),
        text,
    )
    text = convert_superscripts(text)

    text = text.replace("\\%", "%").replace("$", "").replace("%", "")
    text = re.sub(
        r"\\sqrt\s*\{([^}]*)\}",
        lambda match: f"sqrt({match.group(1)})",
        text,
    )
    text = re.sub(
        r"\\sqrt\s+([^\\\s{}]+)",
        lambda match: f"sqrt({match.group(1)})",
        text,
    )

    text = re.sub(  # Convert LaTeX fractions into division form.
        r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )
    text = re.sub(
        r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )

    text = text.replace("^", "**")  # Handle exponents and mixed numbers.
    text = re.sub(
        r"(?<=\d)\s+(\d+/\d+)",
        lambda match: "+" + match.group(1),
        text,
    )

    text = re.sub(  # Remove thousands separators in numbers.
        r"(?<=\d),(?=\d\d\d(\D|$))",
        "",
        text,
    )

    return text.replace("{", "").replace("}", "").strip().lower()


def sympy_parser(expr):
    from sympy.parsing import sympy_parser as spp
    from sympy.core.sympify import SympifyError
    from sympy.polys.polyerrors import PolynomialError
    from tokenize import TokenError

    if expr is None or len(expr) > 2000:  # Avoid crashing on long garbage responses.
        return None

    try:
        return spp.parse_expr(
            expr,
            transformations=(
                *spp.standard_transformations,
                spp.implicit_multiplication_application,  # Allow "2y" -> "2*y".
            ),
            evaluate=True,
        )
    except (SympifyError, SyntaxError, TypeError, AttributeError,
            IndexError, TokenError, ValueError, PolynomialError):
        return None


def equality_check(expr_gtruth, expr_pred):
    from sympy import simplify
    from sympy.core.sympify import SympifyError

    if expr_gtruth == expr_pred:  # Exact string match.
        return True

    gtruth, pred = sympy_parser(expr_gtruth), sympy_parser(expr_pred)

    if gtruth is not None and pred is not None:  # Symbolic comparison.
        try:
            return simplify(gtruth - pred) == 0
        except (SympifyError, TypeError):
            pass

    return False


def split_into_parts(text):
    result = [text]

    if text:
        if (
            len(text) >= 2
            and text[0] in "([" and text[-1] in ")]"
            and "," in text[1:-1]
        ):
            items = [p.strip() for p in text[1:-1].split(",")]
            if all(items):
                result = items
    else:
        result = []

    return result


def grade_answer(pred_text, gt_text):
    result = False  # Default outcome if checks fail.
    if pred_text is not None and gt_text is not None:
        gt_parts = split_into_parts(normalize_text(gt_text))
        pred_parts = split_into_parts(normalize_text(pred_text))

        if (gt_parts and pred_parts
                and len(gt_parts) == len(pred_parts)):
            result = all(
                equality_check(gt, pred)
                for gt, pred in zip(gt_parts, pred_parts)
            )

    return result


# =============================================================================
# Top-p (nucleus) filtering, used for stochastic rollout sampling
# =============================================================================

def top_p_filter(probas, top_p):
    if top_p is None or top_p >= 1.0:
        return probas

    sorted_probas, sorted_idx = torch.sort(probas, dim=1, descending=True)  # Step 4.1
    cumprobas = torch.cumsum(sorted_probas, dim=1)  # Step 4.2

    prefix = cumprobas - sorted_probas
    keep = prefix < top_p  # Step 4.3: apply top-p threshold.
    keep[:, 0] = True

    kept_sorted = torch.where(
        keep, sorted_probas,
        torch.zeros_like(sorted_probas)
    )

    filtered = torch.zeros_like(probas).scatter(1, sorted_idx, kept_sorted)

    denom = torch.sum(filtered, dim=1, keepdim=True).clamp_min(1e-12)
    return filtered / denom  # Step 4.4: renormalize.


# =============================================================================
# RLVR with GRPO
# =============================================================================

def render_prompt(prompt):
    template = (
        "You are a helpful math assistant.\n"
        "Answer the question and write the final result on a new line as:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )
    return template


@torch.no_grad()
def sample_response(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=512,
    temperature=0.8,
    top_p=0.9,
):
    input_ids = torch.tensor(
        tokenizer.encode(prompt),
        device=device
    )

    cache = KVCache(n_layers=model.cfg["n_layers"])  # Cache K/V for efficient generation.
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]

    generated = []
    for _ in range(max_new_tokens):
        if temperature and temperature != 1.0:  # Apply temperature scaling.
            logits = logits / temperature

        probas = torch.softmax(logits, dim=-1)
        probas = top_p_filter(probas, top_p)  # Apply top-p filter.
        next_token = torch.multinomial(
            probas.cpu(), num_samples=1
        ).to(device)

        token_id = next_token.item()
        generated.append(token_id)

        if (
            tokenizer.eos_token_id is not None
            and token_id == tokenizer.eos_token_id
        ):
            break

        logits = model(next_token, cache=cache)[:, -1]

    full_token_ids = torch.cat(
        [input_ids,
         torch.tensor(generated, device=device, dtype=input_ids.dtype)]
    )
    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)


def reward_rlvr(answer_text, ground_truth):
    extracted = extract_final_candidate(
        answer_text, fallback=None  # Require \boxed{} format to return an answer.
    )
    if not extracted:
        return 0.0
    correct = grade_answer(extracted, ground_truth)
    return float(correct)


def sequence_logprob(model, token_ids, prompt_len):
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    selected = logprobs[:-1].gather(
        1, token_ids[1:].unsqueeze(-1)
    ).squeeze(-1)
    return torch.sum(selected[prompt_len - 1:])


def compute_grpo_loss(
    model,
    tokenizer,
    example,
    device,
    num_rollouts=2,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.9,
):
    assert num_rollouts >= 2
    roll_logps, roll_rewards, samples = [], [], []
    prompt = render_prompt(example["problem"])

    was_training = model.training
    model.eval()

    for _ in range(num_rollouts):  # Generate rollouts.
        token_ids, prompt_len, text = sample_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        reward = reward_rlvr(text, example["answer"])  # Compute reward.

        logp = sequence_logprob(model, token_ids, prompt_len)  # Sequence logprob.

        roll_logps.append(logp)
        roll_rewards.append(reward)
        samples.append(
            {
                "text": text,
                "reward": reward,
                "gen_len": token_ids.numel() - prompt_len,
            }
        )

    if was_training:
        model.train()

    rewards = torch.tensor(roll_rewards, device=device)  # Collect rewards.

    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)  # Group-relative advantages.

    logps = torch.stack(roll_logps)  # Collect all logprobs.

    pg_loss = -(advantages.detach() * logps).mean()  # Policy gradient loss.
    loss = pg_loss  # No KL term in this simplified GRPO objective.

    return {
        "loss": loss.item(),
        "pg_loss": pg_loss.item(),
        "rewards": roll_rewards,
        "advantages": advantages.detach().cpu().tolist(),
        "samples": samples,
        "loss_tensor": loss,
    }


def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    ckpt_path = (
        checkpoint_dir /
        f"qwen3-0.6B-rlvr-grpo-step{step:05d}{suffix}.pth"
    )
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


def append_csv_metrics(
    csv_log_path, step_idx, total_steps,
    loss, reward_avg, avg_response_len,
):
    if not csv_log_path.exists():
        csv_log_path.write_text(
            "step,total_steps,loss,reward_avg,avg_response_len\n",
            encoding="utf-8",
        )
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{step_idx},{total_steps},{loss:.6f},{reward_avg:.6f},"
            f"{avg_response_len:.6f}\n"
        )


def train_rlvr_grpo(
    model,
    tokenizer,
    math_data,
    device,
    steps=None,
    num_rollouts=2,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.9,
    lr=1e-5,
    checkpoint_every=50,
    checkpoint_dir=".",
    csv_log_path=None,
):
    if steps is None:
        steps = len(math_data)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)  # Initialize optimizer.
    model.train()
    current_step = 0

    if csv_log_path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_log_path = f"train_rlvr_grpo_metrics_{timestamp}.csv"
    csv_log_path = Path(csv_log_path)

    try:
        for step in range(steps):  # Iterate over training steps.
            optimizer.zero_grad()  # Reset gradients.

            current_step = step + 1
            example = math_data[step % len(math_data)]

            stats = compute_grpo_loss(  # Compute GRPO loss.
                model=model,
                tokenizer=tokenizer,
                example=example,
                device=device,
                num_rollouts=num_rollouts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

            stats["loss_tensor"].backward()  # Backward pass.

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Gradient clipping.

            optimizer.step()  # Update weights.

            reward_avg = torch.tensor(stats["rewards"]).mean().item()
            step_tokens = sum(
                sample["gen_len"] for sample in stats["samples"]
            )
            avg_response_len = (
                step_tokens / len(stats["samples"]) if stats["samples"] else 0.0
            )
            append_csv_metrics(  # Log metrics.
                csv_log_path, current_step, steps,
                stats["loss"], reward_avg, avg_response_len,
            )
            print(
                f"[Step {current_step}/{steps}] "
                f"loss={stats['loss']:.4f} "
                f"reward_avg={reward_avg:.3f} "
                f"avg_resp_len={avg_response_len:.1f}"
            )

            if checkpoint_every and current_step % checkpoint_every == 0:  # Periodic checkpoint.
                ckpt_path = save_checkpoint(
                    model=model,
                    checkpoint_dir=checkpoint_dir,
                    step=current_step,
                )
                print(f"Saved checkpoint to {ckpt_path}")

    except KeyboardInterrupt:
        ckpt_path = save_checkpoint(
            model=model,
            checkpoint_dir=checkpoint_dir,
            step=max(1, current_step),
            suffix="interrupt",
        )
        print(f"\nKeyboardInterrupt. Saved checkpoint to {ckpt_path}")
        return model

    return model


# =============================================================================
# Example usage (requires local tokenizer + pretrained checkpoint + a
# math_train dataset of dicts with "problem" and "answer" keys, e.g. MATH-500
# training split).
# =============================================================================
def main():
    device = get_device()

    tokenizer_file_path = Path("qwen3") / "tokenizer-base.json"
    model_file = Path("qwen3") / "qwen3-0.6B-base.pth"

    tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_file_path)
    model = Qwen3Model(QWEN_CONFIG_06_B)
    model.load_state_dict(torch.load(model_file, map_location="cpu"))
    model.to(device)

    # Placeholder: replace with the actual MATH training split, a list of
    # dicts like {"problem": "...", "answer": "..."}.
    math_train = []

    torch.manual_seed(0)
    train_rlvr_grpo(
        model=model,
        tokenizer=tokenizer,
        math_data=math_train,
        device=device,
        steps=50,
        num_rollouts=4,
        max_new_tokens=512,
        temperature=0.8,
        top_p=0.9,
        lr=1e-5,
        checkpoint_every=5,
        checkpoint_dir=".",
    )


if __name__ == "__main__":
    main()
