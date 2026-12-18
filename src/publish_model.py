"""Step 17: publish the LoRA adapter as a public Hugging Face model repo.

Phase 1 (default): download the best checkpoint from the private repo, build the
model card, NOTICE and the Llama 3.2 licence files locally in data/model_stage/.
Nothing is uploaded.

Phase 2 (--publish): upload everything to the repo root in ONE commit, remove the
old best_checkpoint/ folder in the same commit, make the repo public, then verify
by downloading it back anonymously and comparing SHA-256 hashes.

    python -m src.publish_model
    python -m src.publish_model --publish

Needs: `huggingface-cli login` (write token) and accepted access to
meta-llama/Llama-3.2-1B-Instruct (the licence files are copied from there).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
    snapshot_download,
)

REPO_ID = "Mayank2803/Llama-3.2-1B-Hindi-NER-LoRA"  # must start with "Llama" (licence)
SRC_SUBFOLDER = "best_checkpoint"
BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
DATASET_REPO = "Mayank2803/hindi-ner-naamapadam-clean"
DATASET_REVISION = "79c2a1344cf30d17264b391d3566c50814276140"
GITHUB = "https://github.com/Mayankkvv/hindi-ner-finetune"

STAGE = Path("data/model_stage")
UPLOAD = STAGE / "upload"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
VERIFY_OUT = Path("outputs/hub_model_verification.json")

NOTICE = (
    "Built with Llama\n\n"
    "Llama 3.2 is licensed under the Llama 3.2 Community License, "
    "Copyright © Meta Platforms, Inc. All Rights Reserved.\n\n"
    "This repository contains a LoRA adapter (a derivative of Llama 3.2). "
    "The adapter weights were trained by Mayank2803; the base model is not included.\n"
)

CARD = f"""---
license: llama3.2
base_model: {BASE_MODEL}
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- hi
datasets:
- {DATASET_REPO}
tags:
- ner
- hindi
- lora
- llama
---

# Llama-3.2-1B-Hindi-NER-LoRA

**Built with Llama.**

A LoRA adapter for `{BASE_MODEL}` that extracts PER / ORG / LOC entities from Hindi
sentences and answers in JSON: `{{"entities": [{{"text": ..., "type": ...}}]}}`.
Built as a take-home research exercise; all code, logs and the full report are in
the GitHub repo: {GITHUB}

## Results (human-labelled test split, 867 rows)

Entity-level match: normalised text (NFC, whitespace) and type must both match;
duplicates are matched by count. Invalid JSON counts as no entities. 95% intervals
are percentile bootstrap over sentences (2000 resamples).

| System | Overall P / R / F1 | 95% CI (F1) | PER | ORG | LOC | Invalid JSON |
|---|---|---|---|---|---|---|
| Few-shot baseline (same base model, no fine-tuning) | - / - / 0.5026 | 0.4739-0.5302 | 0.6031 | 0.3856 | 0.4925 | 5.54% |
| **This adapter** | 0.7678 / 0.8294 / **0.7974** | 0.7759-0.8176 | 0.8459 | 0.7297 | 0.7933 | 0% |

Cost on a Colab T4 (fp16, batch 16, adapter not merged): about 59.5 Llama tokens per
Hindi test sentence (45.4 answer tokens); 269.9 s for the 864 non-empty test sentences.

## Training

- Data: 30,000 rows sampled (seed 0) from the cleaned dataset
  [{DATASET_REPO}](https://huggingface.co/datasets/{DATASET_REPO})
  at revision `{DATASET_REVISION}`, derived from `ai4bharat/naamapadam` (Hindi).
  Test sentences were removed from training before sampling.
- LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down (about 11.27M trainable params).
- 936 steps, effective batch 32, lr 2e-4 with cosine decay and 5% warmup; loss on answer
  tokens only; fp16 autocast with fp32 LoRA weights. The checkpoint with the lowest
  validation loss was kept (it was the last one).

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained(
    "{BASE_MODEL}", torch_dtype=torch.float16, device_map="auto"
)
tok = AutoTokenizer.from_pretrained("{BASE_MODEL}")
model = PeftModel.from_pretrained(base, "{REPO_ID}")
```

The adapter expects the exact prompt it was trained with (prompt version `ft-v1`:
`build_ft_messages` in `src/prompts.py`, rendered by `render_prompt` in `src/ft_data.py`).
For the exact inference path behind the numbers above (greedy decoding,
`max_new_tokens` 384), use `src/predict.py` from the GitHub repo.
The base model is gated: accept Meta's licence on its page first.

## Limitations

- Training labels are machine-projected (word alignment), so they are noisy. In a hand
  review of 40 random test errors, 9 were wrong gold labels and 7 were ambiguous.
- One training run per condition. A filtered-versus-unfiltered data comparison came out
  within noise (F1 +0.0071, 95% CI -0.0049 to +0.0196).
- Small test set (867 sentences), one domain (news-style Hindi), 1B-parameter model.
  Not validated for production use.
- The model over-predicts: 2,084 predicted entities against 1,929 gold. The most
  common error is tagging generic nouns, festivals or abbreviations as entities.

## Licence

Built with Llama. Llama 3.2 is licensed under the Llama 3.2 Community License,
Copyright © Meta Platforms, Inc. All Rights Reserved. A copy of the licence and the
Acceptable Use Policy is included here (`LICENSE`, `USE_POLICY.md`, `NOTICE`). This
adapter is a derivative of Llama 3.2 and is used subject to that licence. See the
dataset card for the dataset's own licence and provenance.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage(api: HfApi) -> None:
    """Build data/model_stage/upload from the private repo plus licence files."""
    print(f"files currently in {REPO_ID}: {sorted(api.list_repo_files(REPO_ID))}")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    UPLOAD.mkdir(parents=True)

    raw_root = STAGE / "_raw"
    snapshot_download(
        repo_id=REPO_ID, allow_patterns=f"{SRC_SUBFOLDER}/*", local_dir=str(raw_root)
    )
    src = raw_root / SRC_SUBFOLDER
    missing = [f for f in ADAPTER_FILES if not (src / f).exists()]
    if missing:
        found = sorted(p.name for p in src.glob("*")) if src.exists() else []
        raise SystemExit(f"missing {missing} in {REPO_ID}/{SRC_SUBFOLDER}; found {found}")
    for f in ADAPTER_FILES:
        shutil.copy2(src / f, UPLOAD / f)
    ignored = sorted(p.name for p in src.iterdir() if p.is_file() and p.name not in ADAPTER_FILES)
    if ignored:
        print(f"not published (left out on purpose): {ignored}")

    cfg = json.loads((UPLOAD / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("base_model_name_or_path") != BASE_MODEL:
        raise SystemExit(f"adapter base model is {cfg.get('base_model_name_or_path')}, expected {BASE_MODEL}")
    print(f"adapter base model: {cfg['base_model_name_or_path']}, r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}")

    try:
        shutil.copy2(hf_hub_download(BASE_MODEL, "LICENSE.txt"), UPLOAD / "LICENSE")
        shutil.copy2(hf_hub_download(BASE_MODEL, "USE_POLICY.md"), UPLOAD / "USE_POLICY.md")
    except Exception as e:  # gated repo not accepted, not logged in, offline...
        raise SystemExit(
            f"could not fetch the licence files from {BASE_MODEL}: {e}\n"
            "Accept the licence on that model page and run `huggingface-cli login`."
        )
    (UPLOAD / "NOTICE").write_text(NOTICE, encoding="utf-8")
    (UPLOAD / "README.md").write_text(CARD, encoding="utf-8")

    print(f"\nStaged files in {UPLOAD}:")
    for p in sorted(UPLOAD.iterdir()):
        print(f"  {p.name:<28}{p.stat().st_size / 1024:>10.1f} KB")


def publish(api: HfApi) -> str:
    """One atomic commit: add the staged files, drop best_checkpoint/, then go public."""
    ops = [
        CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
        for p in sorted(UPLOAD.iterdir())
    ]
    if any(f.startswith(SRC_SUBFOLDER + "/") for f in api.list_repo_files(REPO_ID)):
        ops.append(CommitOperationDelete(path_in_repo=SRC_SUBFOLDER + "/", is_folder=True))
    commit = api.create_commit(
        repo_id=REPO_ID,
        operations=ops,
        commit_message="Publish LoRA adapter, model card, Llama 3.2 licence and NOTICE",
    )
    print(f"committed: {commit.oid}")
    try:
        api.update_repo_settings(repo_id=REPO_ID, private=False)
    except TypeError:  # older huggingface_hub
        api.update_repo_visibility(repo_id=REPO_ID, private=False)
    print("repo is now public")
    return commit.oid


def verify(oid: str) -> None:
    """Download the public repo anonymously at the commit and compare hashes."""
    anon = HfApi(token=False)
    info = anon.model_info(REPO_ID, revision=oid)
    if info.private:
        raise SystemExit("repo is still private")
    listed = sorted(s.rfilename for s in info.siblings)
    if any(f.startswith(SRC_SUBFOLDER + "/") for f in listed):
        raise SystemExit(f"old {SRC_SUBFOLDER}/ folder still present: {listed}")

    hashes: dict[str, str] = {}
    print("\nverification (anonymous download):")
    with tempfile.TemporaryDirectory() as tmp:
        for p in sorted(UPLOAD.iterdir()):
            got = hf_hub_download(REPO_ID, p.name, revision=oid, token=False, local_dir=tmp)
            ok = sha256(Path(got)) == sha256(p)
            print(f"  {p.name:<28}{'ok' if ok else 'MISMATCH'}")
            if not ok:
                raise SystemExit(f"hash mismatch for {p.name}")
            hashes[p.name] = sha256(p)
    VERIFY_OUT.parent.mkdir(parents=True, exist_ok=True)
    VERIFY_OUT.write_text(
        json.dumps(
            {
                "repo": REPO_ID,
                "commit": oid,
                "private": False,
                "license": getattr(info.card_data, "license", None),
                "files": hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"all hashes match staged files. wrote {VERIFY_OUT}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true", help="upload and make the repo public")
    args = ap.parse_args()

    if not REPO_ID.split("/")[-1].startswith("Llama"):
        raise SystemExit("repo name must begin with 'Llama' (Llama 3.2 licence)")
    api = HfApi()
    stage(api)
    if not args.publish:
        print("\nNothing published yet. Read data/model_stage/upload/README.md, then re-run with --publish.")
        return 0
    verify(publish(api))
    return 0


if __name__ == "__main__":
    sys.exit(main())