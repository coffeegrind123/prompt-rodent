"""DeepSeek for the pipeline's LLM stages, with the requesting user's key.

The key comes with each request (the X-DeepSeek-Key header, or
RODENT_DEEPSEEK_KEY as a server-side default). It lives only in a per-request
context here and never reaches a log line.

Connection: direct to DeepSeek, unless RODENT_DEEPSEEK_PROXY names a proxy URL.
In that URL, {session} becomes a fresh random id for every call and {country}
one of RODENT_DEEPSEEK_PROXY_COUNTRIES, which is how rotating residential
proxies pick a session from the username, e.g.
  http://user-country-{country}-session-{session}:password@proxy.example:10000
The URL is used as given otherwise, so URL-quote a password with special
characters. RODENT_DEEPSEEK_REQUIRE_PROXY=1 refuses to call without a proxy,
for deployments where nothing may leave directly.
"""
from __future__ import annotations

import contextvars
import os
import re
import secrets
from dataclasses import dataclass, field
from typing import List, Optional

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = os.environ.get("RODENT_DEEPSEEK_MODEL", "deepseek-chat")
CALL_TIMEOUT_S = 60.0

HTTP_UNAUTHORIZED = 401
HTTP_PAYMENT_REQUIRED = 402


class LlmUnavailable(RuntimeError):
    """No key or no proxy: the LLM stages cannot run at all."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class RequestLlm:
    api_key: str
    # HTTP statuses DeepSeek answered with during this request, so the caller
    # can tell "bad key" or "no balance" from "the model picked nothing":
    # psq_rag catches every LLM error and carries on with empty output.
    statuses: List[int] = field(default_factory=list)
    calls: int = 0
    # Token usage DeepSeek reported, summed over the request's calls.
    usage: dict = field(default_factory=dict)


_current: contextvars.ContextVar[Optional[RequestLlm]] = contextvars.ContextVar("rodent_llm", default=None)


def begin_request(api_key: str) -> RequestLlm:
    state = RequestLlm(api_key=api_key)
    _current.set(state)
    return state


def default_key() -> str:
    return (os.environ.get("RODENT_DEEPSEEK_KEY", "") or "").strip()


def proxy_template() -> str:
    return (os.environ.get("RODENT_DEEPSEEK_PROXY", "") or "").strip()


def proxy_required() -> bool:
    return os.environ.get("RODENT_DEEPSEEK_REQUIRE_PROXY", "") == "1"


def can_call() -> bool:
    """False when a proxy is required and none is configured."""
    return bool(proxy_template()) or not proxy_required()


def proxy_url() -> Optional[str]:
    """This call's proxy URL with {session} and {country} filled in, or None
    for a direct connection."""
    template = proxy_template()
    if not template:
        return None
    raw = os.environ.get("RODENT_DEEPSEEK_PROXY_COUNTRIES", "")
    countries = [c.strip().upper() for c in raw.split(",") if c.strip()] or ["US"]
    country = countries[secrets.randbelow(len(countries))]
    return template.replace("{session}", secrets.token_hex(6)).replace("{country}", country)


# A reasoning model sometimes writes a <think> block into the answer, often
# empty; before a JSON reply it made the stage's parser reject the whole
# answer. An unclosed block is reasoning cut off by the token limit.
_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)


def strip_think(text: str) -> str:
    return _THINK_TAG.sub("", _THINK_BLOCK.sub("", text)).strip()


def _without_think(message):
    if isinstance(message, AIMessage) and isinstance(message.content, str):
        return message.model_copy(update={"content": strip_think(message.content)})
    return message


def chat_model(*, temperature: float, max_tokens: int, model: Optional[str] = None) -> Runnable:
    """DeepSeek for this request, as a runnable: the chat model (`.first`),
    then <think> blocks taken out of its answer."""
    state = _current.get()
    if state is None or not state.api_key:
        raise LlmUnavailable("DEEPSEEK_NO_KEY", "No DeepSeek API key for this request")
    if not can_call():
        raise LlmUnavailable(
            "DEEPSEEK_PROXY_UNCONFIGURED",
            "RODENT_DEEPSEEK_REQUIRE_PROXY is set but RODENT_DEEPSEEK_PROXY is not",
        )

    def _record(response: httpx.Response) -> None:
        state.statuses.append(response.status_code)
        if response.status_code != 200:
            return
        try:
            response.read()
            usage = response.json().get("usage") or {}
        except Exception:
            return
        for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
            if isinstance(usage.get(key), int):
                state.usage[key] = state.usage.get(key, 0) + usage[key]

    state.calls += 1
    client = httpx.Client(
        proxy=proxy_url(),
        timeout=CALL_TIMEOUT_S,
        event_hooks={"response": [_record]},
    )
    chat = ChatOpenAI(
        model=DEEPSEEK_MODEL,
        base_url=DEEPSEEK_BASE_URL,
        api_key=SecretStr(state.api_key),
        temperature=temperature,
        max_completion_tokens=max_tokens,
        http_client=client,
        max_retries=1,
        extra_body={"response_format": {"type": "json_object"}},
    )
    return chat | RunnableLambda(_without_think)
