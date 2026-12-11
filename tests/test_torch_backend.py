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
    def test_chat_retriever_finds_matching_example_and_rejects_unrelated_query(self):
        from lclm.retrieval import ChatRetriever

        conversations = [
            "<user> 我最近总是很焦虑，不知道怎么缓解。\n<assistant> 可以尝试缓慢呼吸，并找可信任的人聊聊。",
            "<user> Python 如何读取 JSON 文件？\n<assistant> 使用 json.load 打开文件后解析。",
        ]
        retriever = ChatRetriever.from_conversations(conversations)
        hit = retriever.search("最近很焦虑，怎样才能缓解？", min_score=0.1)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertIn("呼吸", hit["response"])
        self.assertGreater(hit["score"], 0.1)
        self.assertIsNone(retriever.search("量子色动力学的拉格朗日量"))
        held_out = [
            ("我最近有些焦虑该如何缓解", 0),
            ("Python怎么读取json文件", 1),
        ]
        results = [retriever.search(query, min_score=0.01) for query, _ in held_out]
        recall_at_one = sum(result is not None and result["index"] == expected
                            for result, (_, expected) in zip(results, held_out)) / len(held_out)
        self.assertEqual(recall_at_one, 1.0)

    def test_chat_retriever_updates_by_atomic_add_and_round_trips_json(self):
        from lclm.retrieval import ChatRetriever

        retriever = ChatRetriever([("我有些焦虑", "可以试试慢呼吸。")])
        restored = ChatRetriever.from_json(retriever.to_json())
        before = restored.search("焦虑怎么办", min_score=0.01)
        self.assertIsNotNone(before)
        restored.add("如何保存模型?", "调用 model.save(path)。", source_id="doc-2")
        hit = restored.search("模型保存方式", min_score=0.01)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit["source_id"], "doc-2")

    def test_sft_trainer_uses_minibatches_and_reports_progress(self):
        model = CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=24))
        trainer = LCLMTrainer(model, ByteTokenizer(), device="cpu", seed=3)
        pairs = [(f"<user> 问题{i}\n<assistant>", f"回答{i}。") for i in range(40)]
        events = []
        losses = trainer.train_pairs(pairs, steps=4, batch_size=2, progress_callback=events.append)
        self.assertEqual(len(losses), 4)
        self.assertEqual([event["step"] for event in events], [1, 2, 3, 4])
        self.assertEqual(events[-1]["total_steps"], 4)

    def test_sft_trainer_truncates_long_prompts_to_keep_response_targets(self):
        trainer = LCLMTrainer(
            CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=24)),
            ByteTokenizer(), device="cpu", seed=3,
        )
        inputs, targets = trainer.supervised_batch([("问" * 80, "回复")])
        self.assertLessEqual(inputs.shape[1], 24)
        self.assertEqual(int((targets != -100).sum()), len("回复".encode("utf-8")))
        self.assertEqual(int((targets == -100).sum()), inputs.numel() - len("回复".encode("utf-8")))

    def test_sft_truncation_keeps_response_beginning_not_ending(self):
        trainer = LCLMTrainer(
            CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=12)),
            ByteTokenizer(), device="cpu", seed=3,
        )
        _, targets = trainer.supervised_batch([("<assistant>", "ABCDEFGHJKLMN")])
        predicted = bytes(targets[0][targets[0] != -100].tolist()).decode("utf-8")
        self.assertEqual(predicted, "ABCDEFGHJKL")

    def test_web_json_corpus_reader_streams_and_selects_deterministic_records(self):
        from lclm.web_app import WebConsole

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.json"
            items = [
                {"id": 1, "messages": [{"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}]},
                {"id": 2, "messages": [{"role": "user", "content": "长" * 70000}, {"role": "assistant", "content": "回答"}]},
                {"id": 3, "messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好呀"}]},
            ]
            path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
            console = WebConsole(Path(directory) / "models", Path(directory) / "corpus")
            first = console._read_corpus(path, max_records=2, seed=7)
            second = console._read_corpus(path, max_records=2, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(text.startswith("<user>") and "<assistant>" in text for text in first))

    def test_web_console_trains_loads_and_chats_through_http_api(self):
        from lclm.web_app import make_server

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            corpora = root / "corpus"
            models.mkdir()
            corpora.mkdir()
            corpus = corpora / "tiny.jsonl"
            corpus.write_text(
                "".join(json.dumps({"text": text}) + "\n" for text in [
                    "<user> 你好\n<assistant> 你好，很高兴认识你。",
                    "<user> 你好呀\n<assistant> 你好，有什么想聊的吗？",
                    "<user> 再见\n<assistant> 再见，祝你一切顺利。",
                    "<user> 早上好\n<assistant> 早上好，今天也请多关照。",
                ]), encoding="utf-8",
            )
            server = make_server("127.0.0.1", 0, models_dir=models, corpus_dir=corpora)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(base + "/", timeout=10) as response:
                    self.assertIn(b"LCLM", response.read())
                request = urllib.request.Request(
                    base + "/api/train",
                    data=json.dumps({"corpus": "tiny.jsonl", "steps": 2, "hidden_size": 8, "n_heads": 2,
                                     "n_layers": 1, "context": 32, "validation_fraction": 0.34}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(request, timeout=10) as response:
                    job = json.loads(response.read())
                self.assertIn("job_id", job)
                import time
                deadline = time.time() + 30
                while time.time() < deadline:
                    with urllib.request.urlopen(base + "/api/train/status", timeout=10) as response:
                        status = json.loads(response.read())
                    if status["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.1)
                self.assertEqual(status["status"], "completed", status)
                self.assertTrue((models / status["checkpoint"]).exists())
                request = urllib.request.Request(base + "/api/load", data=json.dumps({"model": status["checkpoint"]}).encode(), headers={"Content-Type":"application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=10) as response:
                    self.assertEqual(json.loads(response.read())["loaded"], status["checkpoint"])
                request = urllib.request.Request(base + "/api/chat", data=json.dumps({"message":"你好"},ensure_ascii=False).encode(), headers={"Content-Type":"application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=20) as response:
                    chat = json.loads(response.read())
                self.assertTrue(chat["answer"])
                self.assertIn("model", chat)
                with urllib.request.urlopen(base + "/api/retrieval", timeout=10) as response:
                    retrieval = json.loads(response.read())
                self.assertEqual(retrieval["count"], 3)
                request = urllib.request.Request(base + "/api/chat", data=json.dumps({"message":"你好"},ensure_ascii=False).encode(), headers={"Content-Type":"application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=10) as response:
                    retrieved_chat = json.loads(response.read())
                self.assertEqual(retrieved_chat["mode"], "retrieval_example")
                self.assertIn("很高兴", retrieved_chat["answer"])
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()

    def test_corpus_storage_uses_one_byte_per_token(self):
        trainer = LCLMTrainer(
            CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=8)),
            ByteTokenizer(), device="cpu",
        )
        trainer.set_corpus("中文")
        self.assertIsNotNone(trainer._tokens)
        assert trainer._tokens is not None
        self.assertEqual(trainer._tokens.dtype, torch.uint8)
        self.assertEqual(trainer._tokens.numel(), len("中文".encode("utf-8")))

    def test_byte_generation_never_emits_invalid_utf8(self):
        class InvalidByteBiasedModel(CausalLanguageModel):
            def forward(self, token_ids):
                logits = torch.full((token_ids.shape[0], token_ids.shape[1], 256), -100.0, device=token_ids.device)
                logits[:, :, 0xFF] = 100.0
                logits[:, :, ord("A")] = 10.0
                return logits

        tokenizer = ByteTokenizer()
        model = InvalidByteBiasedModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=16))
        trainer = LCLMTrainer(model, tokenizer, device="cpu", seed=4)
        output = trainer.generate("", max_new_tokens=8, temperature=1.0, top_k=1)
        output.encode("utf-8").decode("utf-8", errors="strict")
        self.assertNotIn("\ufffd", output)

    def test_byte_generation_does_not_end_inside_multibyte_character(self):
        class LeadingByteModel(CausalLanguageModel):
            def forward(self, token_ids):
                logits = torch.full((token_ids.shape[0], token_ids.shape[1], 256), -100.0, device=token_ids.device)
                logits[:, :, 0xE4] = 100.0  # UTF-8 lead byte for a three-byte code point.
                logits[:, :, ord("A")] = 10.0
                return logits

        model = LeadingByteModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=16))
        trainer = LCLMTrainer(model, ByteTokenizer(), device="cpu", seed=6)
        output = trainer.generate("", max_new_tokens=1, temperature=1.0, top_k=1)
        output.encode("utf-8").decode("utf-8", errors="strict")
        self.assertNotIn("\ufffd", output)

    def test_generation_with_multibyte_prompt_preserves_valid_utf8(self):
        model = CausalLanguageModel(ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, max_seq_len=16))
        trainer = LCLMTrainer(model, ByteTokenizer(), device="cpu", seed=5)
        output = trainer.generate("问题：", max_new_tokens=12, temperature=0.8, top_k=8)
        self.assertEqual(output[:3], "问题：")
        output.encode("utf-8").decode("utf-8", errors="strict")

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
