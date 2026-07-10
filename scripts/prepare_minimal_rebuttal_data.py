#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


OPENRS_COMMIT = "4c7f22b570753630e91d8450205d33f1580a00df"
FILES = {
    "rewardbench_v2/rewardbench_v2.jsonl": 1865,
    "judgebench/gpt.jsonl": 350,
    "judgebench/claude.jsonl": 270,
    "rmbench/rmbench.jsonl": 1327,
}


def validate_jsonl(path: Path, expected_lines: int) -> None:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL in {path}:{lineno}: {exc}") from exc
            if not isinstance(value, dict):
                raise RuntimeError(f"Expected JSON object in {path}:{lineno}")
            count += 1
    if count != expected_lines:
        raise RuntimeError(f"Unexpected row count for {path}: expected {expected_lines}, got {count}")


def prepare(root: Path) -> None:
    for relative, expected_lines in FILES.items():
        target = root / relative
        if target.is_file() and target.stat().st_size > 0:
            validate_jsonl(target, expected_lines)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/Qwen-Applications/OpenRS/{OPENRS_COMMIT}/data/{relative}"
        temporary = target.with_suffix(target.suffix + ".part")
        print(f"Downloading pinned OpenRS data: {relative}")
        urllib.request.urlretrieve(url, temporary)
        validate_jsonl(temporary, expected_lines)
        temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the four pinned OpenRS files used by minimal rebuttal runs.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output).expanduser().resolve()
    prepare(root)
    print(f"OpenRS data ready: {root}")


if __name__ == "__main__":
    main()
