import json

from src.make_predictions import to_prediction_line


def test_valid_output_is_rebuilt_in_the_specified_format():
    raw = '{"entities": [{"type": "LOC", "text": "दिल्ली"}]}'  # key order swapped by the model
    assert to_prediction_line(raw) == '{"entities": [{"text": "दिल्ली", "type": "LOC"}]}'


def test_empty_entities_format():
    assert to_prediction_line('{"entities": []}') == '{"entities": []}'


def test_invalid_output_stays_visible_and_on_one_line():
    line = to_prediction_line("garbage\nover two lines")
    assert "\n" not in line
    assert json.loads(line) == "garbage\nover two lines"