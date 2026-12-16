"""Print the first raw rows of each Hindi split, with key names and value types."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

for name in ("hi_train.json", "hi_val.json", "hi_test.json"):
    path = next(p for p in Path("data/raw/hi").rglob(name) if not p.name.startswith("._"))
    print(f"\n===== {path} =====")
    with open(path, encoding="utf-8") as f:
        first_chars = f.read(200)
        print("first 200 characters of the file:")
        print(repr(first_chars))
        f.seek(0)
        for i in range(2):
            line = f.readline()
            row = json.loads(line)
            print(f"\n-- row {i} --")
            print("top-level type:", type(row).__name__)
            if isinstance(row, dict):
                for k, v in row.items():
                    if isinstance(v, list):
                        print(f"key {k!r}: list of {len(v)}; first items = {v[:6]!r}; "
                              f"item type = {type(v[0]).__name__ if v else 'n/a'}")
                    else:
                        print(f"key {k!r}: {type(v).__name__} = {v!r}")