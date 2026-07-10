#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
from urllib.parse import urlsplit, urlunsplit


def split_raw_urls(raw: str) -> list[str]:
    normalized = raw.replace("，", ",").replace("；", ",").replace(";", ",")
    return [item.strip() for item in re.split(r"[\s,]+", normalized) if item.strip()]


def normalize_vllm_url(value: str) -> str:
    text = value.strip().rstrip("/")
    if not text:
        raise ValueError("empty endpoint")
    if "://" not in text:
        text = "http://" + text
    parsed = urlsplit(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"invalid endpoint: {value}")
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    elif not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def normalize_vllm_urls(raw: str) -> list[str]:
    urls = [normalize_vllm_url(item) for item in split_raw_urls(raw)]
    return list(dict.fromkeys(urls))


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize comma-separated vLLM OpenAI-compatible endpoints.")
    parser.add_argument("raw", nargs="?", default=os.environ.get("SKILLRM_BASE_URLS", ""))
    args = parser.parse_args()
    urls = normalize_vllm_urls(args.raw)
    if not urls:
        raise SystemExit("No endpoints supplied.")
    print(",".join(urls))


if __name__ == "__main__":
    main()
