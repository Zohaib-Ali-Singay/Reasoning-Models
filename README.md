# Reasoning Model (From Scratch)

A from-scratch PyTorch implementation of a small reasoning language model (Qwen3-style architecture) plus a reinforcement-learning training pipeline (RLVR with GRPO) to teach it step-by-step math reasoning.

## Files

### `reasoning_model.py`
The core model architecture and text generation code.

- **RMSNorm** — root-mean-square layer normalization
- **FeedForward** — SwiGLU-style gated feedforward block
- **RoPE** (`compute_rope_params`, `apply_rope`) — rotary position embeddings
- **GroupedQueryAttention** — grouped-query attention with QK-Norm and KV-cache support
- **TransformerBlock** — combines attention + feedforward + norms
- **Qwen3Model** — the full 28-layer, 0.6B-parameter transformer model
- **KVCache** — key/value cache for fast incremental decoding
- **QWEN_CONFIG_06_B** — model configuration dictionary
- **Qwen3Tokenizer** — tokenizer wrapper supporting both plain and "thinking" (reasoning) chat modes
- **Generation utilities** — `generate_text_basic_stream`, `generate_text_basic_stream_cache`, `generate_stats`, `get_device`

To run generation you need a `tokenizer-base.json` file and a matching pretrained checkpoint (`qwen3-0.6B-base.pth`) on disk — this file defines the model/tokenizer/generation code only, not the weights.

### `rl_grpo_training.py`
Reinforcement learning code — RLVR (Reinforcement Learning with Verifiable Rewards) using the GRPO (Group Relative Policy Optimization) algorithm. Imports the model classes from `reasoning_model.py`.

Pipeline:

1. **Math-answer verification/grading utilities** (`get_last_boxed`, `extract_final_candidate`, `normalize_text`, `equality_check`, `grade_answer`) — parse and verify a model's answer against a ground-truth answer, used to build a verifiable reward signal.
2. **`top_p_filter`** — nucleus sampling used for stochastic rollout generation.
3. **`render_prompt`, `sample_response`, `reward_rlvr`** — format a prompt, generate a rollout (a full model response), and score it.
4. **`sequence_logprob`** — differentiable sequence-level log-probability of a rollout, the core training signal.
5. **`compute_grpo_loss`** — combines rollouts, rewards, group-relative advantages, and log-probabilities into the GRPO policy-gradient loss.
6. **`train_rlvr_grpo`** — the full training loop: optimizer step, gradient clipping, checkpointing, and CSV metric logging.

To actually train, you need a real math dataset (a list of `{"problem": ..., "answer": ...}` dicts, e.g. a MATH-style dataset) passed as `math_data`.

## Requirements

```
pip install torch tokenizers sympy
```

## Usage

```python
from pathlib import Path
import torch

from reasoning_model import Qwen3Model, Qwen3Tokenizer, QWEN_CONFIG_06_B, get_device
from rl_grpo_training import train_rlvr_grpo

device = get_device()
tokenizer = Qwen3Tokenizer(tokenizer_file_path=Path("qwen3/tokenizer-base.json"))
model = Qwen3Model(QWEN_CONFIG_06_B)
model.load_state_dict(torch.load("qwen3/qwen3-0.6B-base.pth", map_location="cpu"))
model.to(device)

math_train = [
    {"problem": "What is 2 + 2?", "answer": "4"},
    # ... more examples
]

train_rlvr_grpo(
    model=model,
    tokenizer=tokenizer,
    math_data=math_train,
    device=device,
    steps=50,
    num_rollouts=4,
    max_new_tokens=512,
    lr=1e-5,
    checkpoint_every=5,
    checkpoint_dir=".",
)
```

## Notes

- Both files have been verified to compile and run: the model instantiates correctly, a forward pass and KV-cache generation step run end-to-end, and the full GRPO loss + backward pass (rollout → reward → advantage → loss → gradients) completes without error on a small test model.
- Batching is not implemented in the RL loop — each training step generates rollouts one at a time, since RL training already requires generating multiple long sequences per step.
