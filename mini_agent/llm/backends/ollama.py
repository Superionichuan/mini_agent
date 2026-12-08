"""Ollama backend (v2.0.0 base + local streaming, num_ctx, trust_env=False, JSON schema format)."""
from __future__ import annotations

import json
from typing import Optional

import httpx

from .. import retry
from ..base import BaseLLM, LLMError, LLMResponse


class OllamaLLM(BaseLLM):
    """Local Ollama LLM"""

    def __init__(
        self,
        model: str = "qwen3:8b",
        host: str = "http://localhost:11434",
        timeout: int = 60,
        context_limit: int = 32_000,  # locally configurable, default 32K
        temperature: Optional[float] = None,
        response_format: Optional[dict] = None,
        trust_env: Optional[bool] = None,
        stream: bool = False,
    ):
        self.model = model
        self.base_url = host.rstrip("/")
        self.timeout = timeout
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_prompt_tokens = 0
        self.last_tps = 0.0
        self.context_limit = context_limit
        self.temperature = temperature
        self.response_format = response_format
        self.trust_env = trust_env
        self.stream = stream

    def reset_usage(self):
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _payload(self, prompt: str, stream: bool = False) -> dict:
        options = {"num_ctx": self.context_limit}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": options,
        }
        if self.response_format is not None:
            body["format"] = self.response_format
        return body

    def _record_usage(self, data: dict) -> tuple[int, int]:
        pe = int(data.get("prompt_eval_count") or 0)
        ec = int(data.get("eval_count") or 0)
        ed_ns = int(data.get("eval_duration") or 0)
        if pe:
            self.last_prompt_tokens = pe
            self.total_prompt_tokens += pe
        if ec:
            self.total_completion_tokens += ec
        if ec and ed_ns > 0:
            self.last_tps = round(ec / (ed_ns / 1e9), 1)
        return pe, ec

    def _request(self, prompt: str) -> dict:
        """The response data, or {"error": LLMError} when the call failed"""
        payload = self._payload(prompt, stream=False)
        try:
            if self.trust_env is None:
                resp = retry.send(
                    lambda: httpx.post(
                        f"{self.base_url}/api/generate",
                        json=payload,
                        timeout=self.timeout,
                    ),
                    self.retry_waits,
                    self._sleep,
                )
            else:
                with httpx.Client(trust_env=self.trust_env, timeout=self.timeout) as client:
                    resp = retry.send(
                        lambda: client.post(f"{self.base_url}/api/generate", json=payload),
                        self.retry_waits,
                        self._sleep,
                    )
        except httpx.HTTPError as e:
            return {"error": LLMError(f"Error: {type(e).__name__}: {e} (is an Ollama server running at {self.base_url}?)")}
        try:
            data = resp.json()
        except ValueError:
            return {"error": LLMError(f"Error: HTTP {resp.status_code}: {resp.text[:200]}")}
        if isinstance(data, dict) and data.get("error"):
            status = f"HTTP {resp.status_code}: " if resp.status_code >= 400 else ""
            return {"error": LLMError(f"Error: {status}{data['error']}")}
        if resp.status_code >= 400:
            return {"error": LLMError(f"Error: HTTP {resp.status_code}: {resp.text[:200]}")}
        return data

    def call(self, prompt: str) -> str:
        data = self._request(prompt)
        if "error" in data:
            return data["error"]
        self._record_usage(data)
        return data.get("response", "")

    def call_stream(self, prompt: str, on_chunk=None) -> str:
        """Stream tokens from local Ollama /api/generate, calling on_chunk(text[, kind=])."""
        if not self.stream:
            reply = self.call(prompt)
            if not isinstance(reply, LLMError) and reply and on_chunk is not None:
                on_chunk(reply)
            return reply
        payload = self._payload(prompt, stream=True)
        parts: list[str] = []
        final_meta: dict = {}
        valid_chunks = 0
        first_bad_line = ""
        client_kwargs = {"timeout": self.timeout}
        if self.trust_env is not None:
            client_kwargs["trust_env"] = self.trust_env
        try:
            with httpx.Client(**client_kwargs) as client:
                def _open():
                    req = client.build_request("POST", f"{self.base_url}/api/generate", json=payload)
                    resp = client.send(req, stream=True)
                    if resp.status_code >= 400:
                        return retry.complete(resp)
                    return resp

                resp = retry.send(_open, self.retry_waits, self._sleep)
                try:
                    if resp.status_code >= 400:
                        try:
                            err_data = resp.json()
                            err_msg = err_data.get("error") if isinstance(err_data, dict) else None
                        except ValueError:
                            err_msg = None
                        detail = err_msg or resp.text[:200]
                        return LLMError(f"Error: HTTP {resp.status_code}: {detail}")
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except ValueError:
                            if not first_bad_line:
                                first_bad_line = line
                            continue
                        if not isinstance(chunk, dict):
                            if not first_bad_line:
                                first_bad_line = line
                            continue
                        valid_chunks += 1
                        if chunk.get("error"):
                            return LLMError(f"Error: {chunk['error']}")
                        thinking = chunk.get("thinking") or ""
                        if thinking and on_chunk is not None:
                            try:
                                on_chunk(thinking, kind="reasoning")
                            except TypeError:
                                on_chunk(thinking)
                        piece = chunk.get("response") or ""
                        if piece:
                            parts.append(piece)
                            if on_chunk is not None:
                                on_chunk(piece)
                        if chunk.get("done"):
                            final_meta = chunk
                            break
                    if valid_chunks == 0 and first_bad_line:
                        return LLMError(f"Error: HTTP {resp.status_code}: {first_bad_line[:200]}")
                finally:
                    resp.close()
        except httpx.HTTPError as e:
            return LLMError(f"Error: {type(e).__name__}: {e} (is an Ollama server running at {self.base_url}?)")
        self._record_usage(final_meta)
        return "".join(parts)

    def call_with_usage(self, prompt: str) -> LLMResponse:
        data = self._request(prompt)
        if "error" in data:
            return LLMResponse(content=data["error"])
        prompt_tokens, completion_tokens = self._record_usage(data)
        return LLMResponse(
            content=data.get("response", ""),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=data.get("model", self.model),
        )
