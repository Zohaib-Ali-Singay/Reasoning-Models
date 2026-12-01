import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from math_verifier import Verdict, grade_response
from reasoning_model import (
    QWEN_CONFIG_06_B, Qwen3Model, Qwen3Tokenizer,
    generate_text_basic_stream, generate_text_basic_stream_cache,
)
from rl_grpo_training import clipped_grpo_loss, compute_grpo_loss, policy_logprobs, train_rlvr_grpo
from run_experiment import (
    ensure_asset, evaluate_model, exclude_heldout, file_sha256, read_dataset, write_comparison,
)


torch.set_num_threads(1)
CPU = torch.device("cpu")
CFG = dict(QWEN_CONFIG_06_B, dtype=torch.float32, context_length=64, hidden_dim=24,
           emb_dim=16, n_heads=2, n_layers=2, head_dim=8, n_kv_groups=1, vocab_size=4)
EXAMPLE = {"problem": "What is 2 + 2?", "answer": "4", "unique_id": "toy/1"}


class VerifierTest(unittest.TestCase):
    def test_truth_preserving_comparison(self):
        cases = [
            (r"\boxed{25\%}", "0.25", Verdict.CORRECT),
            (r"\boxed{25}", r"25\%", Verdict.INCORRECT),
            (r"\boxed{(0,1)}", "[0,1]", Verdict.INCORRECT),
            (r"\boxed{\frac{2}{4}}", "0.5", Verdict.CORRECT),
            (r"\boxed{\frac{1}{4}}", r"\frac{1}{2}", Verdict.INCORRECT),
            (r"The result is 4", "4", Verdict.MISSING_BOXED),
            (r"\boxed{4} \boxed{5}", "4", Verdict.INCORRECT),
            (r"\boxed{" + "x" * 1025 + "}", "4", Verdict.UNPARSEABLE),
        ]
        for raw, target, expected in cases:
            with self.subTest(raw=raw, target=target):
                self.assertEqual(grade_response(raw, target)[0], expected)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        tokenizer_path = self.directory / "tokenizer-base.json"
        tokenizer = Tokenizer(WordLevel(
            {"[UNK]": 0, r"\boxed{4}": 1, r"\boxed{5}": 2, "Answer:": 3},
            unk_token="[UNK]",
        ))
        tokenizer.pre_tokenizer = WhitespaceSplit()
        tokenizer.save(str(tokenizer_path))
        self.tokenizer = Qwen3Tokenizer(tokenizer_path)
        torch.manual_seed(14)
        self.base = Qwen3Model(CFG)

    def test_cached_generation_and_immediate_eos(self):
        input_ids = torch.tensor([[0, 1, 3]])
        uncached = list(generate_text_basic_stream(self.base, input_ids, 4))
        cached = list(generate_text_basic_stream_cache(self.base, input_ids, 4))
        torch.testing.assert_close(torch.cat(cached, dim=1), torch.cat(uncached, dim=1))
        eos = cached[0].item()
        self.assertEqual(list(generate_text_basic_stream_cache(self.base, input_ids, 4, eos)), [])

    def test_sampling_distribution(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        full = policy_logprobs(logits, 2.0, 1.0)
        torch.testing.assert_close(full, torch.log_softmax(logits / 2, dim=-1))
        top = policy_logprobs(logits, 1.0, 0.5)
        torch.testing.assert_close(top.exp(), torch.tensor([[0.0, 0.0, 1.0]]))
        top[0, -1].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_clipped_ratio_and_sampled_reference_kl(self):
        probabilities = torch.tensor([1.4, 0.6, 1.1]).log().requires_grad_()
        current = [token.reshape(1) for token in probabilities]
        old = [torch.zeros(1)] * 3
        loss, kl, fraction = clipped_grpo_loss(
            current, old, None, torch.tensor([1.0, -1.0, 1.0]), 0.2, 0.0,
        )
        torch.testing.assert_close(loss, torch.tensor(-0.5))
        torch.testing.assert_close(fraction, torch.tensor(2 / 3))
        self.assertEqual(kl.item(), 0)
        loss.backward()
        torch.testing.assert_close(probabilities.grad, torch.tensor([0.0, 0.0, -1.1 / 3]))

        new_logp = torch.tensor([-1.5], requires_grad=True)
        reference_logp = torch.tensor([-1.0])
        loss, kl, _ = clipped_grpo_loss(
            [new_logp], [new_logp.detach()], [reference_logp], torch.zeros(1), 0.2, 0.04,
        )
        torch.testing.assert_close(kl, torch.expm1(torch.tensor(0.5)) - 0.5)
        loss.backward()
        self.assertLess(new_logp.grad.item(), 0.0)

    def test_clipped_training_resume_keeps_reference_frozen(self):
        policy, resumed, reference = (Qwen3Model(CFG) for _ in range(3))
        for model in (policy, resumed, reference):
            model.load_state_dict(self.base.state_dict())
        options = dict(
            num_rollouts=32, max_new_tokens=1, seed=87, temperature=20.0, lr=1e-2,
            clip_epsilon=0.2, kl_beta=0.04, policy_updates=2,
            reference_model=reference, reference_id="toy-reference",
        )
        full_path, resume_path = self.directory / "clipped-full", self.directory / "clipped-resume"
        train_rlvr_grpo(policy, self.tokenizer, [EXAMPLE], CPU,
                       steps=2, checkpoint_dir=full_path, **options)
        train_rlvr_grpo(resumed, self.tokenizer, [EXAMPLE], CPU,
                       steps=1, checkpoint_dir=resume_path, **options)
        saved = resume_path / "checkpoint-latest.pth"
        train_rlvr_grpo(resumed, self.tokenizer, [EXAMPLE], CPU,
                       steps=2, checkpoint_dir=resume_path, resume_from=saved, **options)
        state = torch.load(saved, weights_only=True)
        self.assertEqual([row["optimizer_updates"] for row in state["history"]], [2, 2])
        self.assertGreater(state["history"][0]["reference_kl"], 0)
        first_parameter = next(iter(state["optimizer"]["state"].values()))
        self.assertEqual(first_parameter["step"].item(), 4)
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, self.base.state_dict()[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in reference.parameters()))
        with self.assertRaisesRegex(ValueError, "original settings"):
            train_rlvr_grpo(
                resumed, self.tokenizer, [EXAMPLE], CPU, steps=3,
                checkpoint_dir=resume_path, resume_from=saved,
                **dict(options, reference_id="different-reference"),
            )

    def test_bf16_autocast_keeps_scoring_gradients(self):
        torch.manual_seed(87)
        result = compute_grpo_loss(
            self.base, self.tokenizer, EXAMPLE, CPU, num_rollouts=32,
            max_new_tokens=1, temperature=20.0, use_bf16_autocast=True,
        )
        self.assertFalse(result["no_signal"])
        result["loss_tensor"].backward()
        query_gradient = self.base.trf_blocks[0].att.W_query.weight.grad
        self.assertIsNotNone(query_gradient)
        self.assertTrue(torch.isfinite(query_gradient).all())

    def test_no_signal_leaves_weights_unchanged(self):
        original = {key: value.clone() for key, value in self.base.state_dict().items()}
        target = dict(EXAMPLE, answer="9999")
        train_rlvr_grpo(
            self.base, self.tokenizer, [target], CPU,
            steps=1, max_new_tokens=1, checkpoint_dir=self.directory / "zero",
        )
        checkpoint = torch.load(
            self.directory / "zero" / "checkpoint-latest.pth", weights_only=True,
        )
        self.assertEqual(checkpoint["history"][0]["no_signal"], 1)
        self.assertFalse(checkpoint["optimizer"]["state"])
        for key, value in self.base.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)

    def test_train_save_resume_compare(self):
        uninterrupted, resumed = Qwen3Model(CFG), Qwen3Model(CFG)
        uninterrupted.load_state_dict(self.base.state_dict())
        resumed.load_state_dict(self.base.state_dict())
        full_path, resume_path = self.directory / "full", self.directory / "resume"
        options = dict(num_rollouts=32, max_new_tokens=1, seed=87, temperature=20.0, lr=1e-3)
        train_rlvr_grpo(uninterrupted, self.tokenizer, [EXAMPLE], CPU,
                       steps=2, checkpoint_dir=full_path, **options)
        train_rlvr_grpo(resumed, self.tokenizer, [EXAMPLE], CPU,
                       steps=1, checkpoint_dir=resume_path, **options)
        checkpoint_path = resume_path / "checkpoint-latest.pth"
        trained = Qwen3Model(CFG)
        train_rlvr_grpo(trained, self.tokenizer, [EXAMPLE], CPU, steps=2,
                       checkpoint_dir=resume_path, resume_from=checkpoint_path, **options)
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        self.assertEqual(checkpoint["step"], 2)
        self.assertEqual(len(checkpoint["history"]), 2)
        self.assertTrue(checkpoint["optimizer"]["state"])
        for key, value in uninterrupted.state_dict().items():
            torch.testing.assert_close(value, trained.state_dict()[key], rtol=0, atol=0)

        before = evaluate_model(self.base, self.tokenizer, [EXAMPLE], CPU, 1)
        after = evaluate_model(trained, self.tokenizer, [EXAMPLE], CPU, 1)
        report_path = self.directory / "comparison.json"
        write_comparison(report_path, before, after, "toy", 1)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["examples"], 1)
        self.assertEqual(report["predictions"][0]["trained"]["id"], EXAMPLE["unique_id"])

    def test_heldout_examples_excluded_by_id_and_question(self):
        kept = dict(EXAMPLE, unique_id="train/1")
        same_id = dict(EXAMPLE, problem="A different question?", unique_id="test/1")
        same_question = dict(EXAMPLE, problem="The  held-out  question", unique_id="train/2")
        heldout = dict(EXAMPLE, problem="The held-out question", unique_id="test/1")
        self.assertEqual(exclude_heldout([kept, same_id, same_question], [heldout]), [kept])

    def test_verified_asset_and_bad_dataset(self):
        source = self.directory / "source.jsonl"
        source.write_text(json.dumps(EXAMPLE) + "\n", encoding="utf-8")
        target = self.directory / "nested" / "download.jsonl"
        ensure_asset(target, source.as_uri(), source.stat().st_size, file_sha256(source))
        self.assertEqual(read_dataset(target), [EXAMPLE])
        unlabeled = dict(EXAMPLE, answer="")
        target.write_text(
            json.dumps(EXAMPLE) + "\n" + json.dumps(unlabeled) + "\n", encoding="utf-8",
        )
        self.assertEqual(read_dataset(target, skip_missing_answers=True), [EXAMPLE])
        with self.assertRaises(ValueError):
            read_dataset(target)
        target.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_dataset(target)


if __name__ == "__main__":
    unittest.main()
