"""Train a from-scratch PyTorch LCLM from JSONL corpus records."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from .data import load_jsonl_corpus, split_corpus
from .torch_lclm import TorchLCLM


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="JSONL UTF-8 corpus")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--checkpoint", default="models/lclm.pt")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--context", type=int, default=None)
    args = parser.parse_args()
    _load_env_file(Path(args.env_file))
    fraction = float(os.getenv("LCLM_VALIDATION_FRACTION", "0.02"))
    seed = int(os.getenv("LCLM_SEED", "0"))
    train, validation = split_corpus(load_jsonl_corpus(args.corpus, args.text_field), fraction, seed)
    if not train:
        raise SystemExit("training corpus is empty after split")
    model = TorchLCLM.create(
        hidden_size=args.hidden_size or int(os.getenv("LCLM_HIDDEN_SIZE", "128")),
        n_heads=int(os.getenv("LCLM_N_HEADS", "4")),
        n_layers=args.layers or int(os.getenv("LCLM_N_LAYERS", "2")),
        max_seq_len=args.context or int(os.getenv("LCLM_MAX_SEQ_LEN", "256")),
        dropout=float(os.getenv("LCLM_DROPOUT", "0.1")),
        dimension=int(os.getenv("LCLM_KEY_DIMENSION", "128")),
        topn_key=int(os.getenv("LCLM_TOPN_KEY", "50")),
        topn_value=int(os.getenv("LCLM_TOPN_VALUE", "8")),
        topn_collab=int(os.getenv("LCLM_TOPN_COLLAB", "8")),
        device=os.getenv("LCLM_DEVICE", "cpu"),
        seed=seed,
    )
    steps = args.steps or int(os.getenv("LCLM_STEPS", "1000"))
    model.train_text("\n\n".join(train), steps=steps)
    if validation:
        validation_text = "\n\n".join(validation)
        print(f"validation_loss={model.evaluate_text(validation_text):.4f}")
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.checkpoint)
    print(f"checkpoint={args.checkpoint} step={model.trainer.step} params={model.model.num_parameters()}")


if __name__ == "__main__":
    main()
