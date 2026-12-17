"""Quality rules and fixes for machine-labelled training rows (Step 12).

Rules come from the Step 11 verdicts. Every rule is justified by TRAIN evidence and manual reading of examples,
never by test scores. Thresholds and word lists are imported from analyze_noise so the detectors and the rules
cannot drift apart.
"""
import unicodedata

from src.analyze_noise import (DEVANAGARI, ENTITY_SHARE, FUNCTION_WORDS, HONORIFICS, MAJORITY_SHARE,
                               MIN_ENTITY_COUNT, MIN_TOKEN_COUNT, PUNCT)
from src.ner_utils import bio_to_entities

# Ordered: when several rules hit one row, the FIRST one in this order gets the "removed" credit.
QUALITY_RULES = {
    "Q1_broken_bio": "An I- tag that does not continue an entity of the same type.",
    "Q2_adjacent_same_type": "Two entities of the same type directly next to each other.",
    "Q3_start_function_or_punct_nonPER": "ORG/LOC entity starts with a function word or punctuation.",
    "Q4_start_honorific_nonPER": "ORG/LOC entity starts with an honorific (except 'श्री लंका' = Sri Lanka).",
    "Q5_start_punct_PER": "PER entity starts with punctuation.",
    "Q6_end_function_punct_or_honorific": "Entity ends with a function word, punctuation or an honorific.",
    "Q7_no_letters": "Entity text contains no letters (digits or punctuation only).",
    "Q8_minority_type": "Entity string whose type disagrees with a >=90% majority seen >=30 times in train.",
    "Q9_missed_entity": "O-tagged token that is inside an entity >=97% of its >=100 train occurrences.",
    "Q10_non_hindi_sentence": "Fewer than half of the tokens contain a Devanagari character.",
}
POST_FIX_RULE = "Q11_violation_after_honorific_fix"


def norm_key(text: str) -> str:
    """Normalised sentence key for near-duplicate detection: NFC, keep only letters and combining marks, casefold.

    Devanagari vowel signs, nukta and virama are combining marks (category M*), so they are kept.
    Spaces, digits and punctuation (including the danda) are dropped.
    """
    text = unicodedata.normalize("NFC", text)
    return "".join(c for c in text if unicodedata.category(c)[0] in ("L", "M")).casefold()


def quality_flags(tokens: list, tags: list, ent_types, tok_total, tok_ent) -> list:
    """Return the quality rules a row hits, in QUALITY_RULES order. Empty list = row passes."""
    ents = bio_to_entities(tokens, tags)
    hit = set()

    if len(ents) != sum(t.startswith("B-") for t in tags):
        hit.add("Q1_broken_bio")

    prev_end, prev_type = -1, None
    for e in ents:
        s, en, ty, text = e["start"], e["end"], e["type"], e["text"]
        first, last = tokens[s], tokens[en - 1]
        if s == prev_end and ty == prev_type:
            hit.add("Q2_adjacent_same_type")
        prev_end, prev_type = en, ty

        if ty != "PER":
            if first in FUNCTION_WORDS or first in PUNCT:
                hit.add("Q3_start_function_or_punct_nonPER")
            elif first in HONORIFICS and not (first == "श्री" and tokens[s + 1:s + 2] == ["लंका"]):
                hit.add("Q4_start_honorific_nonPER")
        elif first in PUNCT:
            hit.add("Q5_start_punct_PER")

        if last in FUNCTION_WORDS or last in PUNCT or last in HONORIFICS:
            hit.add("Q6_end_function_punct_or_honorific")
        if not any(c.isalpha() for c in text):
            hit.add("Q7_no_letters")

        counts = ent_types.get(text)
        if counts:
            total = sum(counts.values())
            top_type, top_n = counts.most_common(1)[0]
            if total >= MIN_ENTITY_COUNT and top_n / total >= MAJORITY_SHARE and ty != top_type:
                hit.add("Q8_minority_type")

    for w, t in zip(tokens, tags):
        if t == "O" and w not in PUNCT:
            n = tok_total.get(w, 0)
            if n >= MIN_TOKEN_COUNT and tok_ent.get(w, 0) / n >= ENTITY_SHARE:
                hit.add("Q9_missed_entity")
                break

    if sum(bool(DEVANAGARI.search(w)) for w in tokens) / len(tokens) < 0.5:
        hit.add("Q10_non_hindi_sentence")

    return [r for r in QUALITY_RULES if r in hit]


def fix_honorifics(tokens: list, tags: list) -> tuple:
    """Retag a leading honorific (and a following '.') of every PER entity as O.

    Justification (train evidence, Step 11): 72.9% of PER entities already keep the honorific outside the name.
    Returns (new_tags, number_of_entities_fixed). The input list is not modified.
    """
    new_tags, n_fixed = list(tags), 0
    for e in bio_to_entities(tokens, tags):
        s, en = e["start"], e["end"]
        if e["type"] != "PER" or tokens[s] not in HONORIFICS:
            continue
        k = s
        while k < en and tokens[k] in HONORIFICS:
            k += 1
            if k < en and tokens[k] == ".":
                k += 1
        for i in range(s, k):
            new_tags[i] = "O"
        if k < en:
            new_tags[k] = "B-PER"  # the first remaining name token now starts the entity
        n_fixed += 1
    return new_tags, n_fixed


def apply_quality(tokens: list, tags: list, ent_types, tok_total, tok_ent) -> tuple:
    """Returns (status, flags, final_tags, n_honorific_fixes).

    status: "keep", "drop" (a rule fired; flags[0] gets the credit) or "drop_after_fix"
    (the honorific fix itself produced a rule violation).
    """
    flags = quality_flags(tokens, tags, ent_types, tok_total, tok_ent)
    if flags:
        return "drop", flags, tags, 0
    new_tags, n_fix = fix_honorifics(tokens, tags)
    if n_fix and quality_flags(tokens, new_tags, ent_types, tok_total, tok_ent):
        return "drop_after_fix", [], tags, n_fix
    return "keep", [], new_tags, n_fix