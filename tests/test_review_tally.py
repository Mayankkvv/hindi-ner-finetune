import pytest

from src.review_tally import parse_review, summarise, wilson

SAMPLE = """# Error sample

## 1. row 5 | automatic kind: spurious

sentence: x

your check -> kind OK? (Y/N; if N, the right kind): Y| who is right? (M/G/A): M


## 2. row 9 | automatic kind: boundary / too long: extra content words

your check -> kind OK? (Y/N; if N, the right kind): N, gold too short | who is right? (M/G/A): G
"""


def test_parse_handles_spacing_and_free_text():
    items = parse_review(SAMPLE)
    assert [i["kind"] for i in items] == ["spurious", "boundary"]
    assert [i["kind_ok"] for i in items] == [True, False]
    assert [i["verdict"] for i in items] == ["M", "G"]


def test_blank_item_is_rejected():
    blank = SAMPLE.replace("(M/G/A): G", "(M/G/A): ____")
    with pytest.raises(ValueError):
        parse_review(blank)


def test_summary_counts():
    s = summarise(parse_review(SAMPLE))
    assert s["verdicts"] == {"G": 1, "M": 1, "A": 0}
    assert s["kind_ok"] == 1


def test_wilson_is_sane():
    lo, hi = wilson(9, 40)
    assert 0.12 < lo < 0.13 and 0.37 < hi < 0.38