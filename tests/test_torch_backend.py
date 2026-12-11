import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lclm.torch_backend import ByteTokenizer, CausalLanguageModel, LCLMTrainer, ModelConfig
from lclm.torch_lclm import TorchLCLM, TorchRegion, TorchModelAPI


class TorchBackendTests(unittest.TestCase):
    def test_http_handler_exposes_model_request_response_contract(self):
        from lclm.http_api import make_server

        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=32, dimension=16, seed=9)
        model.add_region(TorchRegion("hello", "hello", "Hello there.", torch.randn(16)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model.save(path)
            server = make_server("127.0.0.1", 0, path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/generate"
                request = urllib.request.Request(url, data=json.dumps({"query":"hello", "debug":True, "max_new_tokens":2}).encode(), headers={"Content-Type":"application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=10) as response:
                    payload = json.loads(response.read())
                self.assertIn("answer", payload)
                self.assertIn("trace", payload)
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()

    def test_geometry_and_physical_vectors_affect_torch_router(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dimension=16, seed=2)
        region = TorchRegion("shape", "object", "round object", torch.ones(16), geometry_vector=torch.eye(16)[0], physical_vector=torch.eye(16)[1])
        other = TorchRegion("other", "object", "other", -torch.ones(16), geometry_vector=-torch.eye(16)[0], physical_vector=-torch.eye(16)[1])
        model.add_region(region)
        model.add_region(other)
        with torch.no_grad():
            model.router[-1].weight.zero_()
            model.router[-1].bias.zero_()
            model.router[-1].weight[0, 0] = 1.0
            model.router[-1].weight[0, -1] = 1.0
        ranked = model.route("object", geometry_vector=torch.eye(16)[0], physical_vector=torch.eye(16)[1])
        self.assertEqual(ranked[0][0], "shape")

    def test_router_handles_key_and_hidden_dimensions_independently(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dimension=128, seed=4)
        model.add_region(TorchRegion("large-key", "alpha", "answer", torch.randn(128)))
        model.add_region(TorchRegion("other-key", "beta", "other", torch.randn(128)))
        self.assertEqual(len(model.route("alpha")), 2)

    def test_checkpoint_round_trip_restores_router_and_region_state(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dimension=128, seed=7)
        model.add_region(TorchRegion("a", "alpha", "A", torch.randn(128), claims=[{"subject":"x","predicate":"is","object":"a"}]))
        model.add_region(TorchRegion("b", "beta", "B", torch.randn(128)))
        model.train_router("alpha", "a", ["b"])
        before_route = model.route("alpha")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full.pt"
            model.save(path)
            restored = TorchLCLM.load(path)
        self.assertEqual([item[0] for item in before_route], [item[0] for item in restored.route("alpha")])
        self.assertEqual(restored.regions["a"].claims, model.regions["a"].claims)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.feature_projection.parameters(), restored.feature_projection.parameters())))

    def test_read_jsonl_dataset_and_split_prevents_exact_leak(self):
        from lclm.data import load_jsonl_corpus, split_corpus

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_text(
                json.dumps({"text": "第一段文本。"}, ensure_ascii=False) + "\n"
                + json.dumps({"text": "Second paragraph."}) + "\n",
                encoding="utf-8",
            )
            texts = list(load_jsonl_corpus(path, text_field="text"))
        self.assertEqual(len(texts), 2)
        train, validation = split_corpus(texts, validation_fraction=0.5, seed=3)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(len(train) + len(validation), 2)

    def test_cli_trains_saves_checkpoint_and_runs_validation(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "data.jsonl"
            rows = ["alpha beta gamma " * 8, "one two three " * 8, "cat dog bird " * 8]
            corpus.write_text("".join(json.dumps({"text": row}) + "\n" for row in rows), encoding="utf-8")
            checkpoint = root / "model.pt"
            env = os.environ.copy()
            env.update({
                "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
                "LCLM_DEVICE": "cpu", "LCLM_HIDDEN_SIZE": "16", "LCLM_N_HEADS": "2",
                "LCLM_N_LAYERS": "1", "LCLM_MAX_SEQ_LEN": "32", "LCLM_KEY_DIMENSION": "16",
                "LCLM_VALIDATION_FRACTION": "0.34", "LCLM_SEED": "3",
            })
            result = subprocess.run(
                [str(Path(__file__).resolve().parents[1] / ".lclm/bin/python"), "-m", "lclm.train",
                 "--corpus", str(corpus), "--checkpoint", str(checkpoint), "--steps", "2", "--env-file", str(root / "none.env")],
                env=env, capture_output=True, text=True, check=True,
            )
            self.assertTrue(checkpoint.exists())
            self.assertIn("validation_loss=", result.stdout)

    def test_collaboration_relation_classifier_learns_explicit_relation(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dimension=16, seed=12)
        model.add_region(TorchRegion("a", "same", "A", torch.ones(16)))
        model.add_region(TorchRegion("b", "same", "B", torch.ones(16)))
        initial = model.relation_loss("a", "b", "support")
        for _ in range(12):
            model.train_relation("a", "b", "support")
        self.assertLess(model.relation_loss("a", "b", "support"), initial)
        messages = model.collaborate(["a", "b"], "same")
        self.assertIn("relations", messages[0])

    def test_value_reader_trains_on_structured_claim_targets(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=128, dimension=16, seed=13)
        examples = [{"query":"What color is the sky?", "context":"The sky is blue.", "claims":[{"subject":"sky","predicate":"color","object":"blue"}], "evidence":["doc-1"]}]
        target_text = model.format_reader_example(examples[0])
        initial_loss = model.evaluate_text(target_text)
        losses = model.train_value_reader(examples, steps=4)
        self.assertEqual(len(losses), 4)
        self.assertLess(model.evaluate_text(target_text), initial_loss)
        parsed = model.parse_structured_response('{"claims":[{"subject":"sky","predicate":"color","object":"blue"}],"evidence":["doc-1"]}')
        self.assertEqual(parsed["claims"][0]["object"], "blue")
        with self.assertRaises(ValueError):
            model.parse_structured_response('{"claims":[{"subject":"x"}],"evidence":[]}')

    def test_ingest_batch_rejects_duplicate_and_malformed_records(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dimension=16, seed=15)
        with self.assertRaises(ValueError):
            model.ingest_batch([{"key_text":"alpha", "content":"fact"}, {"key_text":"alpha", "content":""}])
        self.assertEqual(len(model.regions), 0)

    def test_ingest_batch_rolls_back_on_failed_regression_gate(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=32, dimension=16, seed=14)
        model.add_region(TorchRegion("base", "alpha", "alpha fact", torch.ones(16)))
        before = model.regions["base"].content
        with self.assertRaises(RuntimeError):
            model.ingest_batch([{"key_text":"alpha", "content":"new fact"}], regression_gate=lambda candidate: False)
        self.assertEqual(model.regions["base"].content, before)

    def test_torch_model_api_loads_checkpoint_and_answers(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=32, dimension=16, seed=8)
        model.add_region(TorchRegion("greet", "hello", "Hello there.", torch.randn(16), evidence=["greeting-source"]))
        model.train_text("Question: hello Answer: Hello there. " * 8, steps=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "integrated.pt"
            model.save(path)
            api = TorchModelAPI.load(path, device="cpu")
            response = api.generate({"query": "hello", "debug": True, "max_new_tokens": 4})
            self.assertIn("answer", response)
            self.assertIn("trace", response)

    def test_supervised_batch_masks_prompt_tokens_and_keeps_response(self):
        trainer = LCLMTrainer(
            CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=32)),
            ByteTokenizer(), device="cpu", batch_size=2,
        )
        inputs, targets = trainer.supervised_batch([("question: alpha", "answer: beta")])
        prompt_length = len(trainer.tokenizer.encode("question: alpha"))
        self.assertTrue(torch.all(targets[0, : prompt_length - 1] == -100))
        self.assertTrue(torch.any(targets[0, prompt_length - 1 :] != -100))
        self.assertEqual(inputs.shape, targets.shape)

    def test_reader_training_reduces_response_only_loss(self):
        trainer = LCLMTrainer(
            CausalLanguageModel(ModelConfig(vocab_size=256, d_model=16, n_heads=2, n_layers=1, max_seq_len=96, dropout=0)),
            ByteTokenizer(), device="cpu", seed=12, batch_size=1, learning_rate=0.02,
        )
        pair = [("reader task: question sky color; context sky is blue", '{"claims":[{"subject":"sky","predicate":"color","object":"blue"}],"evidence":["doc1"]}')]
        before = trainer.evaluate_supervised_pairs(pair)
        trainer.train_pairs(pair, steps=20)
        after = trainer.evaluate_supervised_pairs(pair)
        self.assertLess(after, before)

    def test_environment_selects_device_if_not_explicit(self):
        previous = os.environ.get("LCLM_DEVICE")
        os.environ["LCLM_DEVICE"] = "cpu"
        try:
            model = CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=8))
            trainer = LCLMTrainer(model, ByteTokenizer())
            self.assertEqual(trainer.device.type, "cpu")
        finally:
            if previous is None:
                os.environ.pop("LCLM_DEVICE", None)
            else:
                os.environ["LCLM_DEVICE"] = previous


if __name__ == "__main__":
    unittest.main()
