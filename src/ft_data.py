"""Training-example construction and batching for the fine-tune (no torch needed, so it is unit-tested locally)."""
import math
import random

from src.prompts import CHAT_DATE_STRING, build_ft_messages

IGNORE = -100  # label value that the loss ignores


def encode_example(tok, sentence: str, target: str, eot_id: int, max_len: int):
    """Prompt tokens (masked out of the loss) + answer tokens (trained). Returns None if longer than max_len.

    The prompt ends right after the assistant header, exactly where generation starts at inference time, and the
    answer is tokenised separately so the boundary is identical in training and inference. The answer ends with the
    end-of-turn token so the model learns to stop.
    """
    prompt_ids = tok(render_prompt(tok, sentence), add_special_tokens=False)["input_ids"]  # template writes <|begin_of_text|>
    answer_ids = tok(target, add_special_tokens=False)["input_ids"] + [eot_id]
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [IGNORE] * len(prompt_ids) + answer_ids,
            "n_answer": len(answer_ids)}


def render_prompt(tok, sentence: str) -> str:
    """The exact prompt text for one sentence, ending right after the assistant header (where generation starts).

    Used by BOTH training (encode_example) and inference (src/predict.py), so the model sees the same prompt.
    """
    return tok.apply_chat_template(build_ft_messages(sentence), add_generation_prompt=True, tokenize=False,
                                   date_string=CHAT_DATE_STRING)

def make_batches(lengths: list, batch_size: int, seed: int, window: int = 50) -> list:
    """Shuffle, sort by length inside windows of batch_size*window rows (less padding), then shuffle the batches.

    Every index appears exactly once; the result depends only on (lengths, batch_size, seed, window).
    """
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches, chunk = [], batch_size * window
    for i in range(0, len(order), chunk):
        part = sorted(order[i:i + chunk], key=lambda j: lengths[j])
        batches += [part[k:k + batch_size] for k in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(examples: list, pad_id: int) -> dict:
    """Right-pad a batch. Padding gets attention 0 and label IGNORE."""
    width = max(len(e["input_ids"]) for e in examples)
    ids, mask, labels = [], [], []
    for e in examples:
        pad = width - len(e["input_ids"])
        ids.append(e["input_ids"] + [pad_id] * pad)
        mask.append([1] * len(e["input_ids"]) + [0] * pad)
        labels.append(e["labels"] + [IGNORE] * pad)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to 0. Multiplies the base learning rate."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))