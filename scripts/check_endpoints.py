#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import requests


def split_urls(raw: str) -> list[str]:
    return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]


def request_json(session: requests.Session, url: str, *, timeout: float) -> tuple[bool, Any]:
    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        return True, response.json()
    except Exception as exc:  # noqa: BLE001
        return False, repr(exc)


def check_chat(session: requests.Session, base_url: str, *, model: str, timeout: float) -> tuple[bool, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Reply with exactly OK."},
            {"role": "user", "content": "Ping"},
        ],
        "temperature": 0,
        "max_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = session.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
            timeout=timeout,
        )
        if response.status_code >= 400:
            payload.pop("chat_template_kwargs", None)
            response = session.post(
                f"{base_url}/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
                timeout=timeout,
            )
        response.raise_for_status()
        data = response.json()
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
        return True, content
    except Exception as exc:  # noqa: BLE001
        return False, repr(exc)


def check_tools(session: requests.Session, base_url: str, *, model: str, timeout: float) -> tuple[bool, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Call final_answer with verdict OK."},
            {"role": "user", "content": "Submit the verdict now."},
        ],
        "temperature": 0,
        "max_tokens": 32,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "final_answer",
                    "description": "Submit the verdict.",
                    "parameters": {
                        "type": "object",
                        "properties": {"verdict": {"type": "string", "enum": ["OK"]}},
                        "required": ["verdict"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "final_answer"}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = session.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
            timeout=timeout,
        )
        if response.status_code >= 400:
            payload.pop("chat_template_kwargs", None)
            response = session.post(
                f"{base_url}/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
                timeout=timeout,
            )
        response.raise_for_status()
        data = response.json()
        message = ((data.get("choices") or [{}])[0].get("message") or {})
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return False, "response did not contain a tool call"
        function = tool_calls[0].get("function") or {}
        return function.get("name") == "final_answer", function.get("name")
    except Exception as exc:  # noqa: BLE001
        return False, repr(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check OpenAI-compatible Skill-RM endpoints.")
    parser.add_argument("--base-urls", default=os.environ.get("SKILLRM_BASE_URLS", ""))
    parser.add_argument("--model", default=os.environ.get("SKILLRM_MODEL", "Qwen3.5-27B"))
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--chat", action="store_true", help="Also send one tiny chat completion request.")
    parser.add_argument("--tools", action="store_true", help="Also require one tiny OpenAI-compatible tool call.")
    parser.add_argument("--redact-urls", action="store_true", help="Print endpoint indices instead of endpoint URLs.")
    parser.add_argument("--trust-env", action="store_true", help="Allow requests to use proxy settings from the environment.")
    args = parser.parse_args()

    urls = split_urls(args.base_urls)
    if not urls:
        print("No endpoints configured. Set SKILLRM_BASE_URLS or pass --base-urls.", file=sys.stderr)
        return 2

    session = requests.Session()
    session.trust_env = bool(args.trust_env)
    failures = 0
    for index, base_url in enumerate(urls, start=1):
        label = f"endpoint[{index}]" if args.redact_urls else base_url
        ok, payload = request_json(session, f"{base_url}/models", timeout=args.timeout)
        status = "ok" if ok else "failed"
        detail = "<redacted error>" if args.redact_urls and not ok else (payload if not ok else "")
        print(f"{label}/models: {status} {detail}")
        if not ok:
            failures += 1
            continue
        if args.chat:
            chat_ok, chat_payload = check_chat(session, base_url, model=args.model, timeout=args.timeout)
            chat_detail = "<redacted error>" if args.redact_urls and not chat_ok else chat_payload
            print(f"{label}/chat/completions: {'ok' if chat_ok else 'failed'} {chat_detail}")
            failures += 0 if chat_ok else 1
        if args.tools:
            tool_ok, tool_payload = check_tools(session, base_url, model=args.model, timeout=args.timeout)
            tool_detail = "<redacted error>" if args.redact_urls and not tool_ok else tool_payload
            print(f"{label}/tool-call: {'ok' if tool_ok else 'failed'} {tool_detail}")
            failures += 0 if tool_ok else 1
    print(f"checked={len(urls)} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

