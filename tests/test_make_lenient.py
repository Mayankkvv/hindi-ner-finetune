from src.make_lenient import extract


def test_strips_code_fence():
    assert extract('```json\n{"entities": []}\n```') == '{"entities": []}'


def test_strips_preamble_and_trailing_text():
    raw = 'Here you go: {"entities": [{"text": "दिल्ली", "type": "LOC"}]} Hope this helps.'
    assert extract(raw) == '{"entities": [{"text": "दिल्ली", "type": "LOC"}]}'


def test_no_json_is_left_unchanged():
    assert extract("I cannot do that") == "I cannot do that"


def test_truncated_json_is_left_unchanged():
    raw = '{"entities": [{"text": "दि'
    assert extract(raw) == raw


def test_schema_is_not_repaired():
    assert extract('{"PER": []}') == '{"PER": []}'