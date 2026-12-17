from src.prompts import build_messages


def test_zero_shot_layout():
    msgs = build_messages("x")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[-1]["content"] == "Sentence: x"


def test_few_shot_layout():
    shots = [{"sentence": "a", "answer": {"entities": []}}] * 2
    msgs = build_messages("x", shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[2]["content"] == '{"entities": []}'
    assert msgs[-1]["content"] == "Sentence: x"