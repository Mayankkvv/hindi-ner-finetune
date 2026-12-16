"""Download the raw Hindi files of ai4bharat/naamapadam and record provenance.

Why not load_dataset()? The repo ships a Python loading script (naamapadam.py),
which recent versions of the `datasets` library no longer execute. We fetch the
zip that the script points at directly, pinned to an exact repo commit, and read
the JSON-lines files ourselves.
"""
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

# Hindi text in a Windows console needs UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8")

REPO_ID = "ai4bharat/naamapadam"
LANG = "hi"
ZIP_NAME = f"data/{LANG}_IndicNER_v1.0.zip"  # from the loading script's URL pattern
RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    api = HfApi()
    info = api.dataset_info(REPO_ID)
    print(f"Repo: {REPO_ID} | commit: {info.sha}")

    # 1) What Hindi files does the repo actually contain?
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    hindi_files = [f for f in files if Path(f).name.startswith(f"{LANG}_")]
    print("Hindi files in repo:", hindi_files)
    if ZIP_NAME not in files:
        sys.exit(f"Expected {ZIP_NAME} not found. Paste the line above to Claude.")

    # 2) Download that exact commit and unzip.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=ZIP_NAME,
            revision=info.sha,
            local_dir=RAW_DIR,
        )
    )
    extract_dir = RAW_DIR / LANG
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    # 3) Count rows per file.
    json_files = sorted(
        p for p in extract_dir.rglob("*.json")
        if not p.name.startswith("._") and "__MACOSX" not in p.parts
    )
    counts = {}
    print("\nExtracted files:")
    for p in json_files:
        counts[p.name] = count_lines(p)
        print(f"  {p.name:<18} {counts[p.name]:>10,} rows  ({p.stat().st_size / 1e6:.1f} MB)")

    # 4) Look at one raw row exactly as stored (keys and value types).
    test_file = next((p for p in json_files if p.stem.endswith("test")), None)
    if test_file:
        with open(test_file, encoding="utf-8") as f:
            row = json.loads(f.readline())
        print("\nFirst test row (lists cut to 12 items):")
        print("  keys:", list(row.keys()))
        print({k: (v[:12] if isinstance(v, list) else v) for k, v in row.items()})

    # 5) Save provenance (small, committed to git).
    OUT_DIR.mkdir(exist_ok=True)
    provenance = {
        "repo_id": REPO_ID,
        "commit_sha": info.sha,
        "zip_file": ZIP_NAME,
        "zip_sha256": sha256_of(zip_path),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row_counts": counts,
    }
    (OUT_DIR / "data_source.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSaved outputs/data_source.json")


if __name__ == "__main__":
    main()