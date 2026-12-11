# lclm

#### Description

Logical Chain Language Model (LCLM)

#### Software Architecture

The prototype combines a byte-level causal language model with internal trainable Key/Value regions, routing, collaboration, checkpoint persistence, and an optional HTTP API. See [README.md](README.md) for the full design document and [corpus/README.md](corpus/README.md) for training data provenance.

#### Installation

Python and PyTorch are required. In this repository, the project environment is `.lclm`.

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.serve --help
```

#### Instructions

1. Train a model with the JSONL corpus using `python -m lclm.train` (see below).
2. Load the checkpoint with `TorchLCLM.load()` or serve it with `python -m lclm.serve`.
3. Run the test suite with `PYTHONPATH=src ./.lclm/bin/python -m unittest discover -s tests -v`.

#### Train and Evaluate on SoulChatCorpus

The source file `corpus/SoulChatCorpus-sft-multi-Turn.json` contains 258,353 Chinese multi-turn conversations (about 907 MB). To keep the CPU prototype run bounded, this experiment uses a deterministic SHA-256-selected subset of 20,000 conversations, serialized as `corpus/soulchat_sample.jsonl`.

```bash
PYTHONPATH=src LCLM_DEVICE=cpu LCLM_HIDDEN_SIZE=32 LCLM_N_HEADS=4 LCLM_N_LAYERS=1 LCLM_MAX_SEQ_LEN=128 LCLM_KEY_DIMENSION=32 LCLM_VALIDATION_FRACTION=0.05 LCLM_SEED=42 ./.lclm/bin/python -m lclm.train --corpus corpus/soulchat_sample.jsonl --checkpoint models/soulchat-sample.pt --steps 8000 --env-file /dev/null
```

Observed validation byte-level cross-entropy was 1.9984 after training, compared with 5.5503 for the same seeded model before training. The checkpoint has 24,928 parameters. A held-out prompt produced valid UTF-8 but incoherent text; this is only a training-pipeline check, not an empathy, safety, or clinical evaluation. The dataset page lists Apache License 2.0, while the upstream README also includes additional restrictions and a non-commercial research statement. Review and follow all applicable upstream terms. Model output is not a substitute for qualified mental-health professionals. See [corpus/README.md](corpus/README.md).

#### Load and Test a Trained Model

From the repository root, load the example checkpoint and generate a sample:

```bash
PYTHONPATH=src ./.lclm/bin/python - <<'PY'
from lclm.torch_lclm import TorchLCLM

model = TorchLCLM.load("models/soulchat-sample.pt", device="cpu")
print("training step:", model.trainer.step)
print("parameter count:", model.model.num_parameters())
print(model.generate("<user> 我最近总是很焦虑，不知道怎么缓解。\n<assistant>", max_new_tokens=80, temperature=0.7, top_k=20))
PY
```

Replace the checkpoint path with your own model file as needed. Use `device="cuda"` only when CUDA is available in PyTorch.

To start the HTTP API:

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.serve \
  --checkpoint models/soulchat-sample.pt \
  --host 127.0.0.1 --port 8000 --device cpu
```

In a separate terminal, send a request:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"query":"The game","max_new_tokens":80,"debug":true}'
```

The response is JSON. `answer` contains generated text; `debug: true` includes a structured execution trace. Stop the server with Ctrl+C.

#### Local Web Console

Start the web console (it binds to localhost by default):

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.web_app --host 127.0.0.1 --port 8001 --device cpu
```

Open http://127.0.0.1:8001. The page can load `.pt` checkpoints, test multi-turn chat, start background training from a JSON/JSONL corpus, and show training steps, live loss, validation loss, and record counts. For large SoulChat JSON arrays, it parses incrementally and deterministically samples up to 20,000 conversations to limit memory use. Training writes a new checkpoint instead of overwriting a source model; load it from the model list when training completes.

This is an unauthenticated, single-user local development tool. Do not expose it to the public internet or untrusted networks. SoulChat outputs are not clinically validated and cannot replace professional mental-health advice.

Run the test suite with:

```bash
PYTHONPATH=src ./.lclm/bin/python -m unittest discover -s tests -v
```

The SoulChat checkpoint is a tiny Chinese pipeline-validation model, not a general-purpose language model. It may generate incoherent text; lower loss does not guarantee useful dialogue. See [corpus/README.md](corpus/README.md) for the sample corpus notes and upstream restrictions.

Train from JSONL text data:

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.train \
  --corpus corpus/wikitext2_sample.jsonl \
  --checkpoint models/my-model.pt --steps 3000
```

#### License

This project is licensed under the PolyForm Noncommercial License 1.0.0. Use, modification, and redistribution are permitted only for noncommercial purposes; commercial use requires a separate license. This is not an OSI-approved Open Source license. See [LICENSE](LICENSE) and the [official terms](https://polyformproject.org/licenses/noncommercial/1.0.0). This summary is for convenience only; the LICENSE text controls.

#### Contribution

1. Fork the repository.
2. Create a feature branch (for example, `Feat_xxx`).
3. Commit your changes.
4. Create a pull request.


#### Gitee Feature

1. Use localized README files such as `README.md` and `README.en.md` to support multiple languages.
2. Visit the [Gitee blog](https://blog.gitee.com).
3. Explore projects at [Gitee Explore](https://gitee.com/explore).
4. Learn about GVP at [Gitee GVP](https://gitee.com/gvp).
5. Read the [Gitee help documentation](https://gitee.com/help).
6. Browse popular members at [Gitee Stars](https://gitee.com/gitee-stars/).
