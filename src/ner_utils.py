"""Shared helpers used by every later step: token cleaning, BIO decoding, JSON targets.

The rules here are documented in the README ("Data decisions").
"""
import json
import re
import unicodedata
from typing import Iterator

ENTITY_TYPES = ("PER", "ORG", "LOC")
VALID_TAGS = {"O"} | {f"{p}-{t}" for p in ("B", "I") for t in ENTITY_TYPES}

# Invisible characters found in the raw train/val data (Step 4):
# LEFT-TO-RIGHT MARK, RIGHT-TO-LEFT MARK, FUNCTION APPLICATION, LEFT-TO-RIGHT EMBEDDING.
# ZWNJ/ZWJ (U+200C/U+200D) are legitimate in Devanagari and are deliberately NOT removed.
INVISIBLE = re.compile("[\u200e\u200f\u2061\u202a]")


def clean_token(token: str) -> str:
    """Rule 1: drop the four invisible characters, normalise to Unicode NFC, strip edge whitespace."""
    return unicodedata.normalize("NFC", INVISIBLE.sub("", token)).strip()

def clean_row(words: list, tags: list) -> tuple:
    """Rules 1-2: clean every token; drop tokens that become empty (with their tags)."""
    out_words, out_tags = [], []
    for w, t in zip(words, tags):
        w = clean_token(w)
        if w:
            out_words.append(w)
            out_tags.append(t)
    return out_words, out_tags


def read_split(path) -> Iterator[dict]:
    """Yield one dict per line of a raw split file, in file order.

    Strict on purpose: the row index must equal the line index, because
    predictions.jsonl has to line up with the test split row by row.
    """
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                raise ValueError(f"{path}: blank line at index {idx}")
            row = json.loads(line)
            words, tags = row["words"], row["ner"]
            if len(words) != len(tags):
                raise ValueError(f"{path}: words/ner length differ at row {idx}")
            bad = [t for t in tags if t not in VALID_TAGS]
            if bad:
                raise ValueError(f"{path}: unknown tags {bad[:3]} at row {idx}")
            tokens, clean_tags = clean_row(words, tags)
            yield {
                "idx": idx,
                "tokens": tokens,
                "tags": clean_tags,
                "n_tokens_dropped": len(words) - len(tokens),
            }


def sentence_text(tokens: list) -> str:
    """Rule 3: the sentence is the cleaned tokens joined by single spaces."""
    return " ".join(tokens)


def bio_to_entities(tokens: list, tags: list) -> list:
    """Rule 5: lenient BIO decoding. Returns [{"text","type","start","end"}, ...].

    An I-X continues the current entity only if that entity has type X;
    otherwise it starts a new entity of type X. `end` is exclusive.
    """
    entities = []
    cur_type, cur_start = None, 0

    def close(end: int) -> None:
        nonlocal cur_type
        if cur_type is not None:
            entities.append({
                "text": " ".join(tokens[cur_start:end]),
                "type": cur_type,
                "start": cur_start,
                "end": end,
            })
            cur_type = None

    for i, tag in enumerate(tags):
        if tag == "O":
            close(i)
            continue
        prefix, etype = tag.split("-", 1)
        if prefix == "B" or etype != cur_type:
            close(i)
            cur_type, cur_start = etype, i
    close(len(tags))
    return entities


def to_target(entities: list) -> dict:
    """The exact object the model must produce: {"entities": [{"text":..., "type":...}]}."""
    return {"entities": [{"text": e["text"], "type": e["type"]} for e in entities]}


def dumps(obj) -> str:
    """Rule 7: canonical JSON string, real Hindi characters, the format shown in the PDF."""
    return json.dumps(obj, ensure_ascii=False)