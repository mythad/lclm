import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lclm import CharacterLanguageModel, LogicChainAPI, LogicChainModel, LogicRegion, default_encoder  # noqa: E402
from lclm.torch_lclm import TorchLCLM, TorchRegion


class LogicChainModelTests(unittest.TestCase):
    def test_byte_tokenizer_round_trip_for_mixed_languages(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=32, seed=1)
        text = "你好, hello 🌏"
        self.assertEqual(model.tokenizer.decode(model.tokenizer.encode(text)), text)

    def test_tiny_torch_lm_learns_and_generates(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dropout=0.0, seed=1)
        initial = model.evaluate_text("abcabcabc" * 4)
        model.train_text("abcabcabc" * 30, steps=40)
        self.assertLess(model.evaluate_text("abcabcabc" * 4), initial)
        generated = model.generate("a", max_new_tokens=5)
        self.assertTrue(generated.startswith("a"))
        generated.encode("utf-8").decode("utf-8", errors="strict")

    def test_checkpoint_round_trip_restores_trainer(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, dropout=0.0, seed=2)
        model.train_text("tiny corpus tiny corpus", steps=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            model.save(path)
            restored = TorchLCLM.load(path, device="cpu")
            self.assertAlmostEqual(model.evaluate_text("tiny corpus"), restored.evaluate_text("tiny corpus"), places=6)
            self.assertEqual(restored.trainer.step, model.trainer.step)

    def test_lclm_training_from_paragraphs_and_value_reader(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=32, dimension=16, seed=5)
        regions = [
            TorchRegion("r1", "alpha", "alpha means first", torch.randn(16), claims=[{"subject":"alpha","predicate":"means","object":"first"}], evidence=["d1"]),
            TorchRegion("r2", "beta", "beta means second", torch.randn(16), claims=[{"subject":"beta","predicate":"means","object":"second"}], evidence=["d2"]),
        ]
        for region in regions:
            model.add_region(region)
        before = model.evaluate_text("alpha means first. beta means second.")
        model.train_text("alpha means first. beta means second. " * 20, steps=30)
        after = model.evaluate_text("alpha means first. beta means second.")
        self.assertLess(after, before)
        route = model.route("alpha")
        self.assertTrue(route)
        old_value = model.value_parameters["r1"].detach().clone()
        model.train_value("r1", torch.ones(16), steps=2)
        self.assertFalse(torch.equal(old_value, model.value_parameters["r1"]))

    def test_router_gradient_is_separate_from_lm_answer_loss(self):
        model = TorchLCLM.create(hidden_size=16, n_heads=2, n_layers=1, max_seq_len=16, seed=3)
        self.assertEqual(model.dimension, 128)
        self.assertEqual(model.key_dimension, 16)
        self.assertEqual(model.value_dimension, 128)
        model.add_region(TorchRegion("good", "alpha", "answer", torch.ones(128), claims=[]))
        model.add_region(TorchRegion("bad", "beta", "other", -torch.ones(128), claims=[]))
        model.train_text("alpha answer", steps=1)
        self.assertTrue(all(p.grad is None for p in model.router.parameters()))
        before = [p.detach().clone() for p in model.router.parameters()]
        loss = model.train_router("alpha", "good")
        self.assertGreater(loss, 0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.router.parameters())))

    def test_end_to_end_debug_includes_plan_evidence_and_verification(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=7)
        model.add_region(
            "greeting", "hello hi", "Hello!", "greeting",
            claims=[{"subject": "system", "predicate": "greets", "object": "user"}],
            evidence=["greeting-rule"],
        )
        debug = model.answer("hello", debug=True)
        self.assertTrue(debug["answer"])
        self.assertIn("plan", debug["trace"])
        self.assertIn("verification", debug["trace"])
        self.assertEqual(debug["trace"]["plan"]["claims"][0]["predicate"], "greets")
        self.assertTrue(debug["trace"]["verification"]["consistent"])

    def test_geometry_and_physical_vectors_affect_region_routing(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=7)
        model.add_region("shape", "object", "round object", "shape",
                         geometry_vector=np.eye(16)[0], physical_vector=np.eye(16)[1])
        result = model.route("object", geometry_vector=np.eye(16)[0], physical_vector=np.eye(16)[1])
        self.assertEqual(result[0][0], "shape")

    def test_collaboration_relations_detect_conflicting_claims(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=7)
        model.add_region("yes", "sky", "The sky is blue.", "fact",
                         claims=[{"subject": "sky", "predicate": "color", "object": "blue"}])
        model.add_region("no", "sky", "The sky is not blue.", "fact",
                         claims=[{"subject": "sky", "predicate": "color", "object": "gray"}])
        _, messages = model._collaborate([("yes", 0.5), ("no", 0.49)])
        self.assertTrue(any(m["relation"] == "conflict" for m in messages))

    def test_answer_explicitly_marks_conflicting_claims(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=7, topn_value=2, topn_collab=2)
        model.add_region("blue", "sky", "Claim one.", "fact",
                         key_vector=np.ones(16), claims=[{"subject": "sky", "predicate": "color", "object": "blue"}])
        model.add_region("gray", "sky", "Claim two.", "fact",
                         key_vector=np.ones(16), claims=[{"subject": "sky", "predicate": "color", "object": "gray"}])
        result = model.answer("sky", debug=True)
        self.assertIn("存在相互矛盾的信息", result["answer"])
        self.assertFalse(result["trace"]["verification"]["consistent"])

    def test_answer_loss_does_not_update_router_parameters(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=2)
        model.add_region("r", "alpha", "one", "alpha")
        before = model.router_weights.copy()
        with self.assertRaises(NotImplementedError):
            model.train_answer_loss("alpha", "changed answer")
        np.testing.assert_array_equal(before, model.router_weights)

    def test_router_supervision_updates_router_and_reduces_loss(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=3, learning_rate=0.2)
        model.add_region("good", "alpha", "one", "alpha", key_vector=np.eye(16)[0])
        model.add_region("bad", "beta", "two", "beta", key_vector=-np.eye(16)[0])
        before = model.router_weights.copy()
        old_loss = model.router_loss("alpha", "good")
        model.train_router("alpha", "good")
        self.assertFalse(np.array_equal(before, model.router_weights))
        self.assertLess(model.router_loss("alpha", "good"), old_loss)

    def test_incremental_update_merges_and_expands_similar_region(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=4, merge_threshold=0.5)
        region = model.add_region("math", "arithmetic numbers", "addition facts", "math")
        count = len(model.regions)
        region_id = model.ingest("arithmetic numbers", "new multiplication fact")
        self.assertEqual(region_id, "math")
        self.assertEqual(len(model.regions), count)
        self.assertGreater(region.capacity, 1)
        self.assertIn("new multiplication fact", region.content)

    def test_incremental_update_adds_new_region_when_dissimilar(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=5, merge_threshold=0.99)
        model.add_region("math", "arithmetic", "numbers", "math")
        region_id = model.ingest("ocean coral reef", "marine biology")
        self.assertNotEqual(region_id, "math")
        self.assertEqual(len(model.regions), 2)

    def test_ingest_text_splits_paragraphs_and_deduplicates(self):
        model = LogicChainModel.create(encoder=default_encoder(32), seed=10, merge_threshold=1.0)
        ids = model.ingest_text("alpha paragraph.\n\nbeta paragraph.\n\nalpha paragraph.")
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(model.regions), 2)

    def test_model_round_trip(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=6)
        model.add_region("r", "hello", "world", "greeting", evidence=["source"], geometry_vector=np.eye(16)[0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            loaded = LogicChainModel.load(path)
            self.assertEqual(loaded.regions["r"].evidence, ["source"])
            self.assertEqual(loaded.answer("hello")["answer"], model.answer("hello")["answer"])

    def test_character_lm_learns_tiny_corpus(self):
        model = CharacterLanguageModel.create("abcabcabc", seed=1, hidden_size=12, max_context=12)
        initial = model.loss("abcabc")
        model.train("abcabcabc" * 20, epochs=20, learning_rate=0.1, batch_size=32)
        self.assertLess(model.loss("abcabc"), initial * 0.6)

    def test_character_lm_rejects_empty_training_text(self):
        model = CharacterLanguageModel.create("abc", seed=1, hidden_size=8)
        with self.assertRaises(ValueError):
            model.train("", epochs=1)

    def test_region_merge_weighting_uses_pre_growth_capacity(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=12, merge_threshold=0.5)
        region = model.add_region("math", "arithmetic numbers", "addition facts", "math")
        old_capacity = region.capacity
        incoming_key = model._query_vector("arithmetic numbers")
        expected = (region.key_vector * old_capacity + incoming_key)
        expected /= np.linalg.norm(expected)
        model.ingest("arithmetic numbers", "multiplication details")
        np.testing.assert_allclose(region.key_vector, expected)

    def test_model_api_loads_path_and_supports_debug_flag(self):
        model = LogicChainModel.create(encoder=default_encoder(16), seed=9)
        model.add_region("r", "hello", "Hello.", evidence=["source"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lclm.json"
            model.save(path)
            api = LogicChainAPI.load(path)
            self.assertNotIn("trace", api.generate({"query": "hello"}))
            self.assertIn("trace", api.generate({"query": "hello", "debug": True}))

    def test_region_capacity_expands(self):
        region = LogicRegion("r", np.ones(4), np.ones(4), "math", "math", capacity=1)
        region.add_content("more math")
        self.assertGreater(region.capacity, 1)

    def test_bad_vector_dimension_is_rejected(self):
        model = LogicChainModel.create(encoder=default_encoder(8), seed=1)
        with self.assertRaises(ValueError):
            model.add_region("r", "hello", "world", "tag", key_vector=np.ones(3))


if __name__ == "__main__":
    unittest.main()
