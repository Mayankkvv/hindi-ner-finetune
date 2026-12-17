"""Prompt used for the zero-shot / few-shot baseline. Version-stamped so the report can cite it."""
from src.ner_utils import dumps

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You are an expert annotator of named entities in Hindi text.

Extract the named entities from the Hindi sentence the user gives you.

Entity types:
- PER: names of people
- ORG: names of organisations (companies, political parties, government bodies, institutions, ...)
- LOC: names of places (countries, states, cities, ...)

Rules:
- Copy each entity exactly as it appears in the sentence.
- Answer with JSON only, in exactly this format, and nothing else:
{"entities": [{"text": "<entity>", "type": "PER"}, {"text": "<entity>", "type": "LOC"}]}
- If the same entity appears twice in the sentence, list it twice.
- If there are no entities, answer {"entities": []}."""


def user_message(sentence: str) -> str:
    return f"Sentence: {sentence}"


def build_messages(sentence: str, shots=None) -> list:
    """Chat messages for one sentence. `shots` = list of {"sentence": str, "answer": {"entities": [...]}}."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots or []:
        messages.append({"role": "user", "content": user_message(s["sentence"])})
        messages.append({"role": "assistant", "content": dumps(s["answer"])})
    messages.append({"role": "user", "content": user_message(sentence)})
    return messages



# ---------------------------------------------------------------------------------------------------------------
# Prompt for FINE-TUNING and for evaluating the fine-tuned model. Short on purpose: the model learns the task from
# the examples. The baseline keeps its own longer prompt (v1) above. Training and inference MUST both use
# build_ft_messages so the model sees exactly the same prompt in both.
# ---------------------------------------------------------------------------------------------------------------
FT_PROMPT_VERSION = "ft-v1"
CHAT_DATE_STRING = "26 Jul 2024"  # Llama's template injects a date; pinned so prompts never change over time

FT_SYSTEM_PROMPT = (
    "Extract the named entities from the Hindi sentence. Types: PER (person), ORG (organisation), LOC (location). "
    'Answer with JSON only: {"entities": [{"text": "<entity>", "type": "PER"}]}. '
    'List an entity once per occurrence. If there are none, answer {"entities": []}.'
)


def build_ft_messages(sentence: str) -> list:
    """Chat messages for the fine-tuned model (no examples; the answer is what the model is trained to write)."""
    return [{"role": "system", "content": FT_SYSTEM_PROMPT}, {"role": "user", "content": user_message(sentence)}]