"""Ollama wrapper: local chat + embeddings over Ollama's REST API, retries, JSON parsing.

Talks to the Ollama server directly with `requests` (no extra SDK, no API key).
"""
import json
import re
import time
from urllib.parse import urlparse

import requests

import config

_last_call = 0.0
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class OllamaError(RuntimeError):
    """Raised for problems with the local Ollama server or models (message is user-readable)."""


# ---------- HTTP plumbing ----------
def _url(path: str) -> str:
    return f"{config.OLLAMA_HOST}{path}"


def _proxies() -> dict | None:
    """Bypass HTTP(S)_PROXY env vars when talking to a local Ollama daemon."""
    host = (urlparse(config.OLLAMA_HOST).hostname or "").lower()
    return {"http": "", "https": ""} if host in _LOCAL_HOSTS else None


def _error_text(resp) -> str:
    try:
        return str(resp.json().get("error") or resp.text)
    except Exception:
        return resp.text


def _post(path: str, payload: dict, timeout: float | None = None, retries: int = 3) -> dict:
    """POST JSON to Ollama. Retries transient failures; fails fast on 'server down' / 'model missing'."""
    for attempt in range(retries):
        try:
            resp = requests.post(_url(path), json=payload, timeout=timeout or config.LLM_TIMEOUT,
                                 proxies=_proxies())
        except requests.exceptions.ConnectionError as e:
            raise OllamaError(
                f"Cannot reach Ollama at {config.OLLAMA_HOST}. Start it with `ollama serve` "
                "(or open the Ollama app), then retry.") from e
        except requests.exceptions.Timeout as e:
            if attempt == retries - 1:
                raise OllamaError(
                    f"Ollama did not answer within {config.LLM_TIMEOUT:.0f}s. Try a smaller model "
                    "(LLM_MODEL=qwen2.5:3b-instruct) or raise LLM_TIMEOUT in .env.") from e
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 200:
            return resp.json()
        err = _error_text(resp)
        if resp.status_code == 404 and "not found" in err.lower():
            model = payload.get("model", "")
            raise OllamaError(f"Ollama model '{model}' is not installed. Run: ollama pull {model}")
        if resp.status_code >= 500 and attempt < retries - 1:
            time.sleep(2 ** attempt)
            continue
        raise OllamaError(f"Ollama error {resp.status_code} on {path}: {err}")
    raise OllamaError(f"Ollama request to {path} failed")


# ---------- health ----------
def _canon(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def list_models() -> list[str]:
    try:
        resp = requests.get(_url("/api/tags"), timeout=10, proxies=_proxies())
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(f"Cannot reach Ollama at {config.OLLAMA_HOST}.") from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Ollama /api/tags failed: {e}") from e
    return [m.get("name", "") for m in resp.json().get("models", [])]


def health() -> dict:
    """{'ok': bool, 'server': bool, 'missing': [model,...], 'message': str} - used by the UI at start-up."""
    try:
        installed = {_canon(n) for n in list_models()}
    except OllamaError:
        return {"ok": False, "server": False, "missing": [],
                "message": f"Ollama is not running at {config.OLLAMA_HOST}. Start it with `ollama serve` "
                           "(or open the Ollama app) and reload this page."}
    missing = [m for m in (config.LLM_MODEL, config.EMBED_MODEL) if _canon(m) not in installed]
    if missing:
        cmds = " && ".join(f"ollama pull {m}" for m in missing)
        return {"ok": False, "server": True, "missing": missing,
                "message": f"Missing Ollama model(s): {', '.join(missing)}. Run: {cmds}"}
    return {"ok": True, "server": True, "missing": [], "message": "ok"}


# ---------- chat ----------
def generate(prompt: str, system: str | None = None, json_mode: bool = False,
             temperature: float = 0.0) -> str:
    global _last_call
    wait = config.LLM_MIN_INTERVAL - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    payload = {"model": config.LLM_MODEL, "messages": messages, "stream": False,
               "keep_alive": config.LLM_KEEP_ALIVE,
               "options": {"temperature": temperature, "seed": 0,
                           "num_ctx": config.LLM_NUM_CTX, "num_predict": config.LLM_NUM_PREDICT}}
    if json_mode:
        payload["format"] = "json"
    _last_call = time.time()
    data = _post("/api/chat", payload)
    return (data.get("message") or {}).get("content", "") or ""


# ---------- embeddings ----------
def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Embed a batch of texts with the local embedding model. Returns one vector per text."""
    if not texts:
        return []
    model = model or config.EMBED_MODEL
    data = _post("/api/embed", {"model": model, "input": list(texts), "keep_alive": config.LLM_KEEP_ALIVE})
    vectors = data.get("embeddings") or []
    if len(vectors) != len(texts):
        raise OllamaError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} inputs (model {model}).")
    return vectors


# ---------- JSON helpers ----------
def parse_json(text: str, default=None):
    """Tolerant JSON parser: strips ```json fences and finds the first array/object."""
    if not text:
        return default
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"(\[.*\]|\{.*\})", t, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    return default


def _as_list(out):
    """Ollama's JSON mode always yields an object, so small models often wrap arrays as
    {"items": [...]} or return a single object. Callers here all expect a list."""
    if isinstance(out, dict):
        lists = [v for v in out.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
        return [out] if out else []
    return out


def generate_json(prompt: str, system: str | None = None, default=None):
    out = parse_json(generate(prompt, system, json_mode=True), None)
    if out is None:   # one retry
        out = parse_json(generate(prompt + "\n\nReturn ONLY valid JSON.", system, json_mode=True), default)
    return _as_list(out) if out is not None else default
