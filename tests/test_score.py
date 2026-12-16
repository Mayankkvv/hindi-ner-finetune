import json

import numpy as np
import pytest

from src.score import (boot_indices, metrics_from_totals, paired_delta, parse_output,
                       row_counts, score_run, untyped_counts)


def mk_gold(rows):
    return [{"idx": i, "sentence": s,
             "gold": {"entities": [{"text": t, "type": ty} for t, ty in ents]}}
            for i, (s, ents) in enumerate(rows)]


def out(*ents):
    return json.dumps({"entities": [{"text": t, "type": ty} for t, ty in ents]}, ensure_ascii=False)


def run(gold, raws, n_boot=50):
    return score_run(gold, raws, boot_indices(len(gold), n_boot, 0))


@pytest.mark.parametrize("raw,reason", [
    ("not json at all", "not_json"),
    ('{"entities": []} extra', "not_json"),
    ('```json\n{"entities": []}\n```', "not_json"),
    ("[]", "wrong_structure"),
    ('{"entities": {}}', "wrong_structure"),
    ('{"entities": [], "note": "x"}', "wrong_structure"),
    ('{"ents": []}', "wrong_structure"),
    ('{"entities": [{"text": "a"}]}', "bad_entity_item"),
    ('{"entities": [{"text": "a", "type": "PER", "score": 1}]}', "bad_entity_item"),
    ('{"entities": [{"text": "  ", "type": "PER"}]}', "bad_entity_item"),
    ('{"entities": ["a"]}', "bad_entity_item"),
    ('{"entities": [{"text": "a", "type": "MISC"}]}', "bad_entity_type"),
    (None, "not_json"),
])
def test_parse_invalid(raw, reason):
    ents, err = parse_output(raw)
    assert ents is None and err == reason


def test_parse_valid():
    assert parse_output('{"entities": []}') == ([], None)
    assert parse_output(out(("दिल्ली", "LOC"))) == ([("दिल्ली", "LOC")], None)


def test_perfect_score():
    gold = mk_gold([("a b", [("a", "PER")]), ("c", [("c", "ORG"), ("c", "LOC")])])
    res = run(gold, [out(("a", "PER")), out(("c", "ORG"), ("c", "LOC"))])
    assert res["normalised"]["overall"]["f1"] == 1.0
    assert res["invalid"]["count"] == 0
    assert res["pred_entities"]["not_in_sentence"] == 0


def test_duplicates_are_count_aware():
    gold = [("a", "PER"), ("a", "PER")]
    assert row_counts(gold, [("a", "PER")])[0].tolist() == [1, 0, 1]
    assert row_counts(gold, [("a", "PER")] * 3)[0].tolist() == [2, 1, 0]


def test_type_confusion_typed_vs_untyped():
    gold = mk_gold([("x", [("x", "PER")])])
    res = run(gold, [out(("x", "ORG"))])
    assert res["normalised"]["overall"]["f1"] == 0.0
    assert res["untyped_overall"]["f1"] == 1.0
    assert untyped_counts([("x", "PER")], [("x", "ORG")]).tolist() == [1, 0, 0]


def test_normalisation_nfc_and_whitespace():
    gold, pred = [("\u091c\u093c", "PER")], [("\u095b", "PER")]  # same letter, different code points
    assert row_counts(gold, pred, True)[0].tolist() == [1, 0, 0]
    assert row_counts(gold, pred, False)[0].tolist() == [0, 1, 1]
    assert row_counts([("a b", "LOC")], [("a   b ", "LOC")], True)[2].tolist() == [1, 0, 0]


def test_invalid_output_counts_as_empty():
    gold = mk_gold([("दिल्ली है", [("दिल्ली", "LOC")]), ("दिल्ली है", [("दिल्ली", "LOC")])])
    res = run(gold, [out(("दिल्ली", "LOC")), "garbage"])
    assert res["invalid"] == {"count": 1, "share": 0.5, "reasons": {"not_json": 1}}
    assert res["normalised"]["overall"]["precision"] == 1.0  # precision unaffected
    assert res["normalised"]["overall"]["recall"] == 0.5     # recall pays for the invalid row
    assert res["normalised"]["overall"]["f1"] == pytest.approx(0.6667, abs=1e-4)


def test_prediction_on_empty_gold_row_is_false_positive():
    gold = mk_gold([("s", [])])
    res = run(gold, [out(("x", "PER"))])
    assert res["counts"]["PER"] == {"tp": 0, "fp": 1, "fn": 0}
    assert res["normalised"]["overall"]["f1"] == 0.0


def test_zero_division_is_zero():
    m = metrics_from_totals(np.zeros((3, 3), dtype=np.int64))
    assert not np.isnan(m).any() and (m == 0).all()


def test_bootstrap_ci_of_perfect_run():
    gold = mk_gold([(f"यह {i} दिल्ली है", [("दिल्ली", "LOC")]) for i in range(20)])
    res = run(gold, [out(("दिल्ली", "LOC"))] * 20, n_boot=200)
    assert res["normalised"]["overall"]["f1_ci95"] == [1.0, 1.0]


def test_bootstrap_is_reproducible():
    assert np.array_equal(boot_indices(30, 10, 0), boot_indices(30, 10, 0))
    assert not np.array_equal(boot_indices(30, 10, 0), boot_indices(30, 10, 1))


def test_paired_delta():
    gold = mk_gold([(f"यह {i} दिल्ली है", [("दिल्ली", "LOC")]) for i in range(20)])
    idx = boot_indices(20, 200, 0)
    worse = score_run(gold, [out()] * 20, idx)
    better = score_run(gold, [out(("दिल्ली", "LOC"))] * 20, idx)
    d = paired_delta(worse["_rows_norm"], better["_rows_norm"], idx)["overall"]
    assert d["delta_f1"] == 1.0 and d["ci95"] == [1.0, 1.0] and d["share_resamples_delta_le_0"] == 0.0