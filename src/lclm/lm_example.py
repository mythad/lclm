"""Train and sample the tiny character model: PYTHONPATH=src python -m lclm.lm_example"""

from . import CharacterLanguageModel


def main() -> None:
    corpus = "你好，世界！你好，逻辑链模型。Hello, world! "
    model = CharacterLanguageModel.create(corpus, seed=7, hidden_size=24, max_context=32)
    print(f"initial loss: {model.loss(corpus):.3f}")
    model.train(corpus * 10, epochs=30, learning_rate=0.05, batch_size=32)
    print(f"final loss:   {model.loss(corpus):.3f}")
    print(model.generate("你好", max_new_tokens=40))


if __name__ == "__main__":
    main()
