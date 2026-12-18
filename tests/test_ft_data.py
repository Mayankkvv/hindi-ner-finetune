from src.ft_data import IGNORE, collate, encode_example, lr_factor, make_batches, render_prompt
from src.prompts import FT_SYSTEM_PROMPT, build_ft_messages


class StubTok:
    """Character-level stand-in for a tokenizer, enough to test the masking logic."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, date_string):
        return "|".join(m["content"] for m in messages) + "|A:"

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}


def test_encode_masks_prompt_and_trains_answer():
    ex = encode_example(StubTok(), "दिल्ली", '{"entities": []}', eot_id=1, max_len=10_000)
    n_prompt = len(ex["input_ids"]) - ex["n_answer"]
    assert all(x == IGNORE for x in ex["labels"][:n_prompt])
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert ex["input_ids"][-1] == 1  # ends with the end-of-turn token
    assert ex["n_answer"] == len('{"entities": []}') + 1


def test_encode_returns_none_when_too_long():
    assert encode_example(StubTok(), "x", "y", eot_id=1, max_len=5) is None


def test_make_batches_covers_every_index_once():
    lengths = [5, 9, 3, 7, 1, 8, 2, 6, 4, 10, 11]
    batches = make_batches(lengths, batch_size=3, seed=0, window=2)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(lengths)))
    assert all(1 <= len(b) <= 3 for b in batches)


def test_make_batches_is_deterministic_per_seed():
    lengths = list(range(40))
    assert make_batches(lengths, 4, 0) == make_batches(lengths, 4, 0)
    assert make_batches(lengths, 4, 0) != make_batches(lengths, 4, 1)


def test_collate_pads_right_with_mask_and_ignore():
    exs = [{"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]}, {"input_ids": [4], "labels": [IGNORE]}]
    c = collate(exs, pad_id=0)
    assert c["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert c["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert c["labels"] == [[IGNORE, 2, 3], [IGNORE, IGNORE, IGNORE]]


def test_lr_factor_warms_up_then_decays_to_zero():
    assert lr_factor(0, 100, 5) == 0.2
    assert lr_factor(5, 100, 5) == 1.0
    assert lr_factor(99, 100, 5) < 0.001


def test_ft_prompt_layout():
    msgs = build_ft_messages("x")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == FT_SYSTEM_PROMPT
    assert msgs[1]["content"] == "Sentence: x"


def test_render_prompt_is_the_prompt_used_for_training():
    tok = StubTok()
    ex = encode_example(tok, "दिल्ली", "T", eot_id=1, max_len=10_000)
    prompt_ids = tok(render_prompt(tok, "दिल्ली"), add_special_tokens=False)["input_ids"]
    assert ex["input_ids"][:len(prompt_ids)] == prompt_ids
    assert ex["labels"][:len(prompt_ids)] == [IGNORE] * len(prompt_ids)