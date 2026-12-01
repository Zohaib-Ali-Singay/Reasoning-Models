# Reasoning Models

A from-scratch PyTorch implementation of a Qwen3-style 0.6B decoder, with a reproducible reinforcement-learning experiment for mathematical reasoning. The model loads pretrained weights and learns from a binary reward for the final boxed answer.

The default trainer uses **outcome-supervised clipped GRPO** with the per-token clipped probability ratio and sampled reference-policy KL penalty from [DeepSeekMath](https://arxiv.org/html/2402.03300#S4.SS1). It generates one group per question, fixes the old token probabilities for that group, and takes **two optimizer updates** on the same responses. It uses a clipping width of **0.2** and a KL coefficient of **0.04** against the frozen pretrained Qwen3 model. Groups with identical rewards are logged and skip both updates, including KL-only updates. The earlier sequence-level baseline is available with `--objective simple`.

## Install and set up

Use Python 3.12 and run commands from the repository root. On Windows or Linux with NVIDIA, first select the appropriate CUDA build from the [PyTorch install guide](https://pytorch.org/get-started/locally/). For example, the CUDA 12.6 build of the pinned PyTorch version is available for Windows x64 and Linux x86-64. On molab, enable the GPU and use the same pinned version if a different version is preinstalled.

~~~sh
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python run_experiment.py setup
~~~

For a CPU-only environment, substitute /whl/cpu for /whl/cu126 in the first command, using the same download.pytorch.org URL. CPU can run regression tests and short checks. Use a CUDA GPU for a full training run.

Setup downloads the Qwen3 base checkpoint and tokenizer from [rasbt/qwen3-from-scratch](https://huggingface.co/rasbt/qwen3-from-scratch) and separate JSONL files from [OpenAI PRM800K](https://github.com/openai/prm800k#math-splits). It checks the sources against expected sizes and checksums where specified, validates the rows, and keeps all 500 evaluation rows. It reports and omits training rows without reference answers or with IDs or question text that match held-out examples. Keeping these files in assets/ lets subsequent runs reuse them.

## Train and resume

~~~sh
python run_experiment.py train --device cuda --steps 50 --output runs/grpo
~~~

The run writes metrics.csv and checkpoint-latest.pth. A step is one question and its rollout group. The console prints each group’s wall time and the number of optimizer updates. For clipped runs, metrics.csv also records the final update’s sampled KL and the mean fraction of tokens whose reward term was clipped. The metrics break down correct, incorrect, missing boxed, and unparseable answers, and mark groups without a reward difference. A checkpoint contains the model, optimizer, RNG state, settings, and metrics through its completed step. The latest checkpoint is replaced only after a new one has been written. By default, the trainer checkpoints every 10 steps and at the final step.

~~~sh
python run_experiment.py train --device cuda --steps 50 --output runs/grpo --resume runs/grpo/checkpoint-latest.pth
~~~

Use the same data, tokenizer, device type, PyTorch version, and training settings when resuming. Add `--objective simple` when resuming a checkpoint from the original sequence-level trainer. Start a separate output directory for a new clipped run. The frozen reference is loaded from the base weights on each launch and its checksum is checked on resume. The step count is the total target. Steps after the last saved checkpoint will be replayed. The full-model workflow keeps FP32 parameters and uses BF16 autocast on supported CUDA GPUs. After the optimizer has taken a step, a resumable checkpoint can be about **7.2 GB**. When replacing it, temporary disk usage can reach about **14.4 GB** for the two checkpoint copies, plus the downloaded assets. On molab, export checkpoint-latest.pth to persistent remote storage before the session ends. Bring it back into a new session and pass its path to --resume.

The standalone training script accepts the same flags as the train command. To use custom data, supply --train-data pointing to JSONL records with non-empty problem and answer strings.

## Compare on held-out MATH-500

~~~sh
python run_experiment.py compare --device cuda --trained runs/grpo/checkpoint-latest.pth
~~~

The default uses all 500 evaluation problems, greedy decoding, the same prompt and generation budget for both checkpoints, and the same final-answer verifier. The JSON report at runs/comparison.json contains both accuracies, the percentage-point change, verdict counts, and paired predictions. Use --limit 10 for a smoke comparison. Accuracy can increase, stay flat, or decrease. A small run alone does not establish a reasoning improvement.

## Verify the code

~~~sh
python -m unittest discover -s tests -v
~~~

The tests use a tiny CPU model and synthetic data. They cover grading, policy probabilities, cached decoding, immediate EOS, no-update groups, deterministic checkpoint resume, and paired evaluation. They don't require downloading the real model or the MATH dataset.

GitHub Actions also runs a short CPU smoke test with the published Qwen3 checkpoint and both MATH splits. It exercises setup, checkpoint resume, and a two-question comparison. Its four-token generation limit is for workflow verification only.
