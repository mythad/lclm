"""Run a tiny LCLM prototype: python -m lclm.example"""

from . import LogicChainModel, default_encoder


def main() -> None:
    model = LogicChainModel.create(encoder=default_encoder(64), seed=11)
    model.add_region("greeting", "hello hi 你好", "你好！有什么我可以帮忙的？", "conversation")
    model.add_region("thanks", "thank you 谢谢", "不客气。", "conversation")
    print(model.answer("你好", debug=True))


if __name__ == "__main__":
    main()
