"""Set up, train, resume, and evaluate the Qwen3-0.6B RLVR experiment."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from math_verifier import Verdict, grade_response
from reasoning_model import QWEN_CONFIG_06_B, Qwen3Model, Qwen3Tokenizer, generate_text_basic_stream_cache
from rl_grpo_training import _atomic_write, render_prompt, train_rlvr_grpo


MODEL_SOURCE = "https://huggingface.co/rasbt/qwen3-from-scratch/resolve/8a3862bde98adf1c10e551bc4a400bf836f11e78"
MATH_SOURCE = "https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/math_splits"
BASE_WEIGHTS = "qwen3-0.6B-base.pth"
TOKENIZER = "tokenizer-base.json"
TRAIN_DATA = "math-train.jsonl"
EVAL_DATA = "math-500.jsonl"
ASSETS = {
    BASE_WEIGHTS: (
        f"{MODEL_SOURCE}/{BASE_WEIGHTS}", 1503380444,
        "ff38e5cc1530161ca5d68f6284f9343e58d637358b2bee9cc37e781b1c440443",
    ),
    TOKENIZER: (f"{MODEL_SOURCE}/{TOKENIZER}", 7031645, None),
    TRAIN_DATA: (
        f"{MATH_SOURCE}/train.jsonl", 10896985,
        "90d96daeac3fe343ebb1e22ce93dd99690f75983e957f88de42f87cffe1e8076",
    ),
    EVAL_DATA: (
        f"{MATH_SOURCE}/test.jsonl", 446564,
        "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    ),
}


def file_sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def ensure_asset(path, url, size, expected_sha):
    if path.is_file() and path.stat().st_size == size and (
        not expected_sha or file_sha256(path) == expected_sha
    ):
        return
    print(f"Downloading {path.name} ({size / 1e6:.1f} MB)", flush=True)

    def write(file):
        checksum = hashlib.sha256()
        fetched = 0
        request = Request(url, headers={"User-Agent": "Reasoning-Models/1.0"})
        with urlopen(request, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                fetched += len(chunk)
                if fetched > size:
                    raise ValueError(f"Unexpected download size for {path.name}")
                file.write(chunk)
                checksum.update(chunk)
        if fetched != size or (expected_sha and checksum.hexdigest() != expected_sha):
            raise ValueError(f"Download verification failed for {path.name}")

    _atomic_write(path, write, binary=True)


def read_dataset(path, *, skip_missing_answers=False):
    rows = []
    skipped = 0
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict) or not isinstance(row.get("problem"), str) or not row["problem"].strip():
                raise ValueError(f"{path}:{line_number}: expected a non-empty problem")
            answer = row.get("answer")
            if answer is None or (isinstance(answer, str) and not answer.strip()):
                if skip_missing_answers:
                    skipped += 1
                    continue
                raise ValueError(f"{path}:{line_number}: expected a non-empty answer")
            if not isinstance(answer, str):
                raise ValueError(f"{path}:{line_number}: expected an answer string")
            rows.append(row)
    if skipped:
        print(f"Skipped {skipped} rows without reference answers in {path}", flush=True)
    if not rows:
        raise ValueError(f"{path}: no examples")
    return rows


def exclude_heldout(training, heldout):
    heldout_ids = {row["unique_id"] for row in heldout if row.get("unique_id")}
    heldout_problems = {" ".join(row["problem"].split()) for row in heldout}
    eligible = [
        row for row in training
        if row.get("unique_id") not in heldout_ids
        and " ".join(row["problem"].split()) not in heldout_problems
    ]
    excluded = len(training) - len(eligible)
    if excluded:
        print(f"Excluded {excluded} training rows matching held-out IDs or questions", flush=True)
    if not eligible:
        raise ValueError("No training examples remain after excluding held-out problems")
    return eligible


def official_splits(directory):
    heldout = read_dataset(directory / EVAL_DATA)
    if len(heldout) != 500:
        raise ValueError(f"Expected 500 MATH-500 examples, found {len(heldout)}")
    training = read_dataset(directory / TRAIN_DATA, skip_missing_answers=True)
    return exclude_heldout(training, heldout), heldout


def setup_assets(directory):
    for name, (url, size, checksum) in ASSETS.items():
        ensure_asset(directory / name, url, size, checksum)
    train, heldout = official_splits(directory)
    print(f"Ready: {len(train):,} training and {len(heldout):,} held-out problems")


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but PyTorch cannot see a CUDA GPU")
    return torch.device(requested)


def load_model(weights, device):
    # FP32 trainable parameters preserve small AdamW updates. CUDA forwards can use BF16.
    model = Qwen3Model(dict(QWEN_CONFIG_06_B, dtype=torch.float32))
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state["model"] if state.get("format_version") == 1 else state)
    del state
    return model.to(device)


def train(args):
    data = read_dataset(args.train_data) if args.train_data else official_splits(args.assets)[0]
    if args.steps < 1 or args.rollouts < 2 or args.max_new_tokens < 1:
        raise ValueError("Training requires positive steps and generation length, and at least two rollouts")
    if not 0 < args.clip_epsilon < 1 or args.policy_updates < 1:
        raise ValueError("Clip epsilon must be in (0, 1), and policy updates must be positive")
    if not math.isfinite(args.kl_beta) or args.kl_beta < 0:
        raise ValueError("KL beta must be finite and non-negative")
    device = resolve_device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer_file = args.assets / TOKENIZER
    tokenizer = Qwen3Tokenizer(tokenizer_file)
    if args.resume:
        if args.initial_weights:
            raise ValueError("--resume already includes the model weights")
        model = Qwen3Model(dict(QWEN_CONFIG_06_B, dtype=torch.float32)).to(device)
    else:
        model = load_model(args.initial_weights or args.assets / BASE_WEIGHTS, device)

    objective = {}
    if args.objective == "clipped":
        objective = {
            "clip_epsilon": args.clip_epsilon,
            "policy_updates": args.policy_updates,
            "kl_beta": args.kl_beta,
        }
        if args.kl_beta:
            reference_path = args.assets / BASE_WEIGHTS
            objective["reference_id"] = file_sha256(reference_path)
            with torch.no_grad():
                objective["reference_model"] = load_model(reference_path, device).eval()

    train_rlvr_grpo(
        model, tokenizer, data, device, steps=args.steps, num_rollouts=args.rollouts,
        max_new_tokens=args.max_new_tokens, lr=args.lr, checkpoint_every=args.checkpoint_every,
        checkpoint_dir=args.output, seed=args.seed, resume_from=args.resume,
        checkpoint_metadata={"tokenizer_sha256": file_sha256(tokenizer_file)},
        use_bf16_autocast=bf16, **objective,
    )


@torch.inference_mode()
def evaluate_model(model, tokenizer, rows, device, max_new_tokens, bf16=False):
    predictions = []
    for index, row in enumerate(rows, 1):
        ids = tokenizer.encode(render_prompt(row["problem"]))
        if not ids or len(ids) + max_new_tokens > model.cfg["context_length"]:
            raise ValueError(f"Evaluation example {index} exceeds the model context or is empty")
        prompt = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            tokens = list(generate_text_basic_stream_cache(
                model, prompt, max_new_tokens, eos_token_id=tokenizer.eos_token_id
            ))
        generated = torch.cat(tokens, dim=-1).flatten().tolist() if tokens else []
        response = tokenizer.decode(generated)
        verdict, candidate = grade_response(response, row["answer"])
        predictions.append({
            "id": row.get("unique_id", str(index)),
            "problem": row["problem"],
            "target": row["answer"],
            "answer": candidate,
            "verdict": verdict.value,
            "tokens": len(generated),
            "hit_token_limit": len(generated) == max_new_tokens,
            "response": response,
        })
        if index % 25 == 0 or index == len(rows):
            print(f"Evaluated {index}/{len(rows)}", flush=True)
    return predictions


def write_comparison(path, base, trained, dataset_sha, max_new_tokens):
    def summary(predictions):
        counts = Counter(row["verdict"] for row in predictions)
        return {
            "accuracy": counts[Verdict.CORRECT.value] / len(predictions),
            "verdict_counts": {verdict.value: counts[verdict.value] for verdict in Verdict},
            "hit_token_limit": sum(row["hit_token_limit"] for row in predictions),
        }

    if not base or len(base) != len(trained) or any(
        old["id"] != new["id"] for old, new in zip(base, trained)
    ):
        raise ValueError("Base and trained predictions must cover the same non-empty set")
    base_summary, trained_summary = summary(base), summary(trained)
    report = {
        "examples": len(base),
        "dataset_sha256": dataset_sha,
        "generation": {"method": "greedy", "max_new_tokens": max_new_tokens},
        "base": base_summary,
        "trained": trained_summary,
        "delta_percentage_points": 100 * (trained_summary["accuracy"] - base_summary["accuracy"]),
        "predictions": [{"base": old, "trained": new} for old, new in zip(base, trained)],
    }
    _atomic_write(path, lambda file: json.dump(report, file, ensure_ascii=False, indent=2))
    return report


def compare(args):
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Generation length and any evaluation limit must be positive")
    dataset = args.eval_data or args.assets / EVAL_DATA
    rows = read_dataset(dataset)[:args.limit]
    device = resolve_device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer = Qwen3Tokenizer(args.assets / TOKENIZER)

    print("Base model", flush=True)
    model = load_model(args.base or args.assets / BASE_WEIGHTS, device)
    base = evaluate_model(model, tokenizer, rows, device, args.max_new_tokens, bf16)
    del model
    print("Trained model", flush=True)
    model = load_model(args.trained, device)
    trained = evaluate_model(model, tokenizer, rows, device, args.max_new_tokens, bf16)
    report = write_comparison(args.output, base, trained, file_sha256(dataset), args.max_new_tokens)
    print(f"Base: {report['base']['accuracy']:.1%}")
    print(f"Trained: {report['trained']['accuracy']:.1%}")
    print(f"Change: {report['delta_percentage_points']:+.2f} percentage points")
    print(f"Report: {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Download verified model and dataset files")
    training = commands.add_parser("train", help="Start or resume a training run")
    evaluation = commands.add_parser("compare", help="Compare base and trained checkpoints")
    for command in (setup, training, evaluation):
        command.add_argument("--assets", type=Path, default=Path("assets"))
    for command in (training, evaluation):
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        command.add_argument("--max-new-tokens", type=int, default=512)
    training.add_argument("--train-data", type=Path)
    training.add_argument("--initial-weights", type=Path)
    training.add_argument("--resume", type=Path)
    training.add_argument("--output", type=Path, default=Path("runs/grpo"))
    training.add_argument("--steps", type=int, default=50, help="Total steps, including resumed steps")
    training.add_argument("--rollouts", type=int, default=4)
    training.add_argument("--checkpoint-every", type=int, default=10)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--lr", type=float, default=1e-5)
    training.add_argument("--objective", choices=("clipped", "simple"), default="clipped",
                          help="Clipped token-level GRPO or the sequence-level baseline")
    training.add_argument("--policy-updates", type=int, default=2,
                          help="Optimizer passes per informative rollout group")
    training.add_argument("--clip-epsilon", type=float, default=0.2)
    training.add_argument("--kl-beta", type=float, default=0.04,
                          help="Frozen-base KL regularization strength for clipped GRPO")
    evaluation.add_argument("--eval-data", type=Path)
    evaluation.add_argument("--base", type=Path)
    evaluation.add_argument("--trained", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, default=Path("runs/comparison.json"))
    evaluation.add_argument("--limit", type=int, help="Use the first N questions for a smoke run")
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            setup_assets(args.assets)
        elif args.command == "train":
            train(args)
        else:
            compare(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
