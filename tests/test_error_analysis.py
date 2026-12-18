from src.error_analysis import pair_up, subkind, unmatched


def classify(G, P):
    return pair_up(*unmatched(G, P))


def test_unmatched_is_count_aware():
    left_gold, left_pred = unmatched([("a", "PER"), ("a", "PER")], [("a", "PER")])
    assert left_gold == [("a", "PER")] and left_pred == []


def test_type_confusion():
    items = classify([("x", "PER")], [("x", "ORG")])
    assert [i[0] for i in items] == ["type"]


def test_boundary_too_long_with_function_word():
    (kind, g, p), = classify([("दिल्ली", "LOC")], [("दिल्ली के", "LOC")])
    assert kind == "boundary"
    assert subkind(kind, g, p) == "too long: extra function word or punctuation"


def test_boundary_too_short_honorific_dropped():
    (kind, g, p), = classify([("श्री राम", "PER")], [("राम", "PER")])
    assert kind == "boundary" and subkind(kind, g, p) == "too short: honorific dropped"


def test_boundary_and_type():
    (kind, g, p), = classify([("राम सिंह", "PER")], [("राम", "ORG")])
    assert kind == "boundary_and_type" and subkind(kind, g, p) == "too short: content words dropped"


def test_missed_and_spurious_when_nothing_overlaps():
    items = classify([("अ", "PER")], [("ब", "ORG")])
    assert sorted(i[0] for i in items) == ["missed", "spurious"]