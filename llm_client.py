"""Resilient chat-completion API client supporting offline mock_llm and optional live endpoint."""
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"


class LLMAPIError(Exception):
    """Raised when the chat-completion API returns a non-retryable HTTP error."""


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
    url: str | None = None,
    api_key: str | None = "mock-key",
    return_meta: bool = False,
    stats: dict | None = None,
) -> str | tuple[str, dict]:
    """Send a chat completion request with exponential backoff on HTTP 429 rate limits.

    When LLM_MODE=live is set in the environment, requests are routed to the live URL
    using OPENROUTER_API_KEY; otherwise mock_llm.post is invoked offline.
    """
    live_mode = os.getenv("LLM_MODE", "").strip().lower() == "live"

    if live_mode:
        target_url = url or os.getenv("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")
        token = os.getenv("OPENROUTER_API_KEY", "")
        post_fn = requests.post
    else:
        target_url = url or mock_llm.URL
        token = api_key if api_key is not None else ""
        post_fn = mock_llm.post

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if stats is not None:
        stats.setdefault("total_calls", 0)
        stats.setdefault("rate_limit_retries", 0)

    for attempt in range(MAX_RETRIES + 1):
        if stats is not None:
            stats["total_calls"] += 1

        resp = post_fn(target_url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            if finish_reason == "length":
                print(f"[WARN] Response truncated (finish_reason='length', max_tokens={max_tokens}).")
            if return_meta:
                return content, {"status_code": 200, "finish_reason": finish_reason, "usage": data.get("usage", {})}
            return content

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                if stats is not None:
                    stats["rate_limit_retries"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise LLMAPIError("HTTP 429: Rate limit exceeded after maximum retries.")

        if resp.status_code in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", "Client error")
            raise LLMAPIError(f"HTTP {resp.status_code}: {err_msg}")

        raise LLMAPIError(f"HTTP {resp.status_code}: Unexpected API response.")

    raise LLMAPIError("Unexpected retry termination.")


def demo_client_behavior() -> None:
    """Demonstrate 401/404 handling, max_tokens truncation, statelessness, and 429 retry recovery."""
    print("=== PART D: TASK 1 - LLM CLIENT DEMONSTRATIONS ===")

    # (a) 401 missing Authorization header and 404 wrong URL
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], api_key="")
    except LLMAPIError as e:
        print(f"  (a1) Missing auth check -> {e}")

    try:
        call_llm([{"role": "user", "content": "Hello"}], url="https://openrouter.ai/api/v1/wrong")
    except LLMAPIError as e:
        print(f"  (a2) Wrong URL check    -> {e}")

    # (b) Truncation finish_reason == "length"
    mock_llm.reset()
    txt, meta = call_llm([{"role": "user", "content": "Tell me about your services."}], max_tokens=3, return_meta=True)
    print(f"  (b) max_tokens=3        -> finish_reason={meta['finish_reason']!r}, text={txt!r}")

    # (c) Statelessness across turns
    mock_llm.reset()
    ans1 = call_llm([{"role": "user", "content": "What is my name?"}])
    ans2 = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"  (c1) Without history    -> {ans1}")
    print(f"  (c2) With history       -> {ans2}")

    # (d) 30 calls triggering 3 rate limits (every 9th call: 9, 18, 27) -> 33 total post calls
    mock_llm.reset()
    run_stats = {"total_calls": 0, "rate_limit_retries": 0}
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}], stats=run_stats)
    print(
        f"  (d) 30-call loop        -> total post() calls={run_stats['total_calls']}, "
        f"recovered 429s={run_stats['rate_limit_retries']}"
    )


if __name__ == "__main__":
    demo_client_behavior()
