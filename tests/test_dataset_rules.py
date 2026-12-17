from collections import Counter, defaultdict

from src.dataset_rules import apply_quality, fix_honorifics, norm_key, quality_flags

NO_STATS = (defaultdict(Counter), Counter(), Counter())


def flags(tokens, tags, stats=NO_STATS):
    return quality_flags(tokens, tags, *stats)


# ---------------------------------------------------------------- norm_key
def test_norm_key_ignores_punctuation_spaces_and_danda():
    assert norm_key("राम, गया ।") == norm_key("राम गया")


def test_norm_key_ignores_digits_and_case():
    assert norm_key("Raj 2017") == "raj"


def test_norm_key_keeps_devanagari_vowel_signs():
    assert norm_key("कि") == "कि"


# ---------------------------------------------------------------- honorific fix
def test_fix_honorific_basic():
    tags, n = fix_honorifics(["श्री", "नरेंद्र", "मोदी"], ["B-PER", "I-PER", "I-PER"])
    assert tags == ["O", "B-PER", "I-PER"] and n == 1


def test_fix_honorific_with_dot():
    tags, n = fix_honorifics(["डॉ", ".", "मनमोहन", "सिंह"], ["B-PER", "I-PER", "I-PER", "I-PER"])
    assert tags == ["O", "O", "B-PER", "I-PER"] and n == 1


def test_fix_honorific_alone_becomes_o():
    tags, n = fix_honorifics(["श्री", "आए"], ["B-PER", "O"])
    assert tags == ["O", "O"] and n == 1


def test_fix_leaves_normal_person_untouched():
    original = ["B-PER", "I-PER", "O"]
    tags, n = fix_honorifics(["राहुल", "गांधी", "आए"], original)
    assert tags == original and n == 0


# ---------------------------------------------------------------- quality rules
def test_clean_row_has_no_flags():
    assert flags(["राहुल", "गांधी", "दिल्ली", "गए"], ["B-PER", "I-PER", "B-LOC", "O"]) == []


def test_q1_broken_bio():
    assert "Q1_broken_bio" in flags(["यह", "राम", "सिंह", "है"], ["O", "B-PER", "I-LOC", "O"])


def test_q2_adjacent_same_type():
    assert "Q2_adjacent_same_type" in flags(["राम", "श्याम"], ["B-PER", "B-PER"])


def test_q3_nonper_start_function_word_but_per_is_exempt():
    assert "Q3_start_function_or_punct_nonPER" in flags(
        ["यह", "के", "कृषि", "संस्थान", "है"], ["O", "B-ORG", "I-ORG", "I-ORG", "O"])
    # K. C. Venugopal: a PER starting with "के" is a legitimate name (false flag found in Step 11)
    assert flags(["के", ".", "सी", ".", "वेणुगोपाल", "आए"],
                 ["B-PER", "I-PER", "I-PER", "I-PER", "I-PER", "O"]) == []


def test_q4_honorific_start_nonper_but_sri_lanka_exempt():
    assert "Q4_start_honorific_nonPER" in flags(["श्री", "राम", "मंदिर", "गया"], ["B-LOC", "I-LOC", "I-LOC", "O"])
    assert flags(["श्री", "लंका", "गया"], ["B-LOC", "I-LOC", "O"]) == []


def test_q5_per_starting_with_punctuation():
    assert "Q5_start_punct_PER" in flags(["यह", "-", "राम", "आए"], ["O", "B-PER", "I-PER", "O"])


def test_q6_entity_ending_with_function_word_or_honorific():
    assert "Q6_end_function_punct_or_honorific" in flags(
        ["विदेश", "मंत्रालय", "के", "आए"], ["B-ORG", "I-ORG", "I-ORG", "O"])
    assert "Q6_end_function_punct_or_honorific" in flags(["राम", "श्री", "आए"], ["B-PER", "I-PER", "O"])


def test_q7_entity_without_letters():
    assert "Q7_no_letters" in flags(["यह", "123", "है"], ["O", "B-ORG", "O"])


def test_q8_minority_type():
    ent_types = defaultdict(Counter)
    ent_types["दिल्ली"] = Counter({"LOC": 95, "ORG": 5})
    stats = (ent_types, Counter(), Counter())
    assert "Q8_minority_type" in flags(["दिल्ली", "आए"], ["B-ORG", "O"], stats)
    assert flags(["दिल्ली", "आए"], ["B-LOC", "O"], stats) == []


def test_q9_missed_entity():
    stats = (defaultdict(Counter), Counter({"मेहता": 200}), Counter({"मेहता": 199}))
    assert "Q9_missed_entity" in flags(["श्लोक", "मेहता", "आए"], ["B-PER", "O", "O"], stats)


def test_q10_non_hindi_sentence():
    assert "Q10_non_hindi_sentence" in flags(["foo", "bar", "baz"], ["O", "O", "O"])


# ---------------------------------------------------------------- apply_quality
def test_apply_quality_fixes_honorific_and_keeps_row():
    status, fl, tags, n = apply_quality(["श्री", "नरेंद्र", "मोदी", "आए"], ["B-PER", "I-PER", "I-PER", "O"], *NO_STATS)
    assert status == "keep" and fl == [] and tags == ["O", "B-PER", "I-PER", "O"] and n == 1


def test_apply_quality_drops_flagged_row():
    status, fl, tags, n = apply_quality(
        ["यह", "के", "कृषि", "संस्थान", "है"], ["O", "B-ORG", "I-ORG", "I-ORG", "O"], *NO_STATS)
    assert status == "drop" and fl[0] == "Q3_start_function_or_punct_nonPER" and n == 0