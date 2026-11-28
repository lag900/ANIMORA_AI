"""Local-only LLM backends (Ollama, llama.cpp server) + schema-validated structured output.
Remote/commercial endpoints are refused unless explicitly allowed (spec: no commercial inference APIs)."""
from __future__ import annotations
import ipaddress, json, urllib.request, urllib.error
from abc import ABC, abstractmethod
from urllib.parse import urlparse
from pydantic import BaseModel, ValidationError

class NonLocalEndpoint(Exception): pass
class BackendUnavailable(Exception): pass
class StructuredOutputFailed(Exception): pass

def assert_local(url: str, allow_remote: bool = False) -> None:
    host = urlparse(url).hostname or ""
    if allow_remote or host == "localhost":
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise NonLocalEndpoint(f"{host!r} is a hostname, not loopback/private; refusing (local-first)")
    if not (ip.is_loopback or ip.is_private):
        raise NonLocalEndpoint(f"{host} is a public address; refusing (local-first)")

def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise BackendUnavailable(str(e)) from e

class LLMBackend(ABC):
    name: str
    @abstractmethod
    def chat(self, messages: list[dict], json_mode: bool = False) -> str: ...

class OllamaBackend(LLMBackend):
    name = "ollama"
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", timeout: float = 300, allow_remote=False):
        assert_local(base_url, allow_remote)
        self.model, self.base, self.timeout = model, base_url.rstrip("/"), timeout
    def chat(self, messages, json_mode=False):
        p = {"model": self.model, "messages": messages, "stream": False}
        if json_mode: p["format"] = "json"
        return _post(self.base + "/api/chat", p, self.timeout)["message"]["content"]

class LlamaCppBackend(LLMBackend):
    """llama.cpp `llama-server` OpenAI-compatible endpoint (local)."""
    name = "llama.cpp"
    def __init__(self, model: str = "local", base_url: str = "http://127.0.0.1:8080", timeout: float = 300, allow_remote=False):
        assert_local(base_url, allow_remote)
        self.model, self.base, self.timeout = model, base_url.rstrip("/"), timeout
    def chat(self, messages, json_mode=False):
        p = {"model": self.model, "messages": messages, "temperature": 0.4}
        if json_mode: p["response_format"] = {"type": "json_object"}
        return _post(self.base + "/v1/chat/completions", p, self.timeout)["choices"][0]["message"]["content"]

def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if text.lower().startswith("json") else text
    s, e = text.find("{"), text.rfind("}")
    return text[s:e + 1] if s != -1 and e > s else text

def generate_structured(backend: LLMBackend, system: str, prompt: str, model_cls: type[BaseModel],
                        max_repairs: int = 2) -> BaseModel:
    """Ask for JSON matching model_cls; feed validation errors back, bounded (no infinite loops)."""
    schema = json.dumps(model_cls.model_json_schema())
    msgs = [{"role": "system", "content": f"{system}\nReply with ONE JSON object matching this JSON Schema, nothing else:\n{schema}"},
            {"role": "user", "content": prompt}]
    last = ""
    for attempt in range(max_repairs + 1):
        raw = backend.chat(msgs, json_mode=True)
        try:
            return model_cls.model_validate_json(_extract_json(raw))
        except (ValidationError, ValueError) as e:
            last = str(e)
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Invalid: {last[:1500]}\nFix it and reply with the corrected JSON only."}]
    raise StructuredOutputFailed(f"failed after {max_repairs + 1} attempts: {last[:300]}")
