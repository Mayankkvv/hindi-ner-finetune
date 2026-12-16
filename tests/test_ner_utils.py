from src.ner_utils import bio_to_entities, clean_row, clean_token, dumps, to_target


def pairs(tokens, tags):
    return [(e["text"], e["type"]) for e in bio_to_entities(tokens, tags)]


def test_empty_sentence():
    assert bio_to_entities([], []) == []


def test_no_entities():
    assert pairs(["a", "b", "c"], ["O", "O", "O"]) == []


def test_single_token_entity():
    assert pairs(["a", "Delhi", "b"], ["O", "B-LOC", "O"]) == [("Delhi", "LOC")]


def test_multi_token_entity():
    tokens = ["रूसी", "व्यापार", "संघ", "को"]
    tags = ["B-ORG", "I-ORG", "I-ORG", "O"]
    assert pairs(tokens, tags) == [("रूसी व्यापार संघ", "ORG")]


def test_adjacent_entities_stay_separate():
    assert pairs(["x", "y"], ["B-PER", "B-PER"]) == [("x", "PER"), ("y", "PER")]


def test_orphan_I_starts_entity():
    assert pairs(["a", "b"], ["O", "I-PER"]) == [("b", "PER")]


def test_type_switch_starts_new_entity():
    assert pairs(["a", "b"], ["B-PER", "I-ORG"]) == [("a", "PER"), ("b", "ORG")]


def test_entity_at_end_of_sentence():
    assert pairs(["a", "b", "c"], ["O", "B-LOC", "I-LOC"]) == [("b c", "LOC")]


def test_offsets():
    ents = bio_to_entities(["a", "b", "c", "d"], ["O", "B-ORG", "I-ORG", "O"])
    assert (ents[0]["start"], ents[0]["end"]) == (1, 3)


def test_clean_token_removes_invisible_and_edge_space():
    assert clean_token("\u200eमोदी ") == "मोदी"
    assert clean_token("  x\u200f") == "x"


def test_clean_row_drops_token_that_becomes_empty():
    assert clean_row(["\u200e", "राहुल"], ["O", "B-PER"]) == (["राहुल"], ["B-PER"])


def test_json_format_matches_spec():
    target = to_target([{"text": "वाशिंगटन", "type": "LOC", "start": 0, "end": 1}])
    assert dumps(target) == '{"entities": [{"text": "वाशिंगटन", "type": "LOC"}]}'


def test_empty_target_format():
    assert dumps(to_target([])) == '{"entities": []}'



def test_nfc_composes_base_plus_nukta():
    assert clean_token("\u0928\u093c") == "\u0929"  # न + nukta -> ऩ
    assert clean_token("\u0930\u093c") == "\u0931"  # र + nukta -> ऱ


def test_nfc_reorders_nukta_before_virama():
    assert clean_token("\u092b\u094d\u093c\u092b") == "\u092b\u093c\u094d\u092b"


def test_nfc_decomposes_composition_exclusions():
    assert clean_token("\u0958") == "\u0915\u093c"  # क़ (U+0958) is excluded from recomposition


def test_clean_token_is_idempotent():
    for s in ["\u200e\u0928\u093c ", "\u092b\u094d\u093c\u092b", "मोदी", "x\u200f"]:
        assert clean_token(clean_token(s)) == clean_token(s)