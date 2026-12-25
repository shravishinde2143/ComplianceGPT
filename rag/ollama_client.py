"""
ComplianceGPT — Ollama client (local LLM option)
==================================================

Lets the pipeline answer with a model running locally in Ollama instead of
Claude: free, and the question and source excerpts never leave the machine.
Expect slower and less faithful answers from a small local model, especially
on a CPU-only laptop — fine for trying the app end to end, not for judging
answer quality.

Talks to Ollama's own REST API (POST /api/chat, streamed NDJSON) with
`requests`, so there's no extra dependency.

CONTEXT WINDOW:
Ollama's default context is only a few thousand tokens, and a longer prompt
is silently truncated — which would cut source excerpts out of the prompt.
stream_chat() always sends num_ctx explicitly (OLLAMA_NUM_CTX in .env).
"""

import json
from collections.abc import Iterator

import requests


class OllamaError(Exception):
    """A failure worth showing to the user as-is (not running, model missing, ...)."""


def stream_chat(
    system: str,
    user: str,
    model: str,
    base_url: str,
    num_ctx: int,
    temperature: float = 0.2,
    timeout: float = 600,
) -> Iterator[tuple[str, object]]:
    """
    Yield ("text", delta) as the answer streams, then one ("done", stats)
    with the model name, stop reason and token counts. Raises OllamaError.
    """
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
        # Low temperature: stick to the sources rather than improvise.
        "options": {"num_ctx": num_ctx, "temperature": temperature},
    }

    try:
        resp = requests.post(url, json=payload, stream=True, timeout=(5, timeout))
    except requests.ConnectionError:
        raise OllamaError(
            f"Ollama isn't running at {base_url} — start the Ollama app (or run `ollama serve`)."
        ) from None
    except requests.Timeout:
        raise OllamaError("Ollama didn't respond in time — it may still be loading the model; try again.") from None

    with resp:
        if resp.status_code != 200:
            try:
                detail = resp.json().get("error", resp.text)
            except ValueError:
                detail = resp.text
            if resp.status_code == 404 and "not found" in detail.lower():
                raise OllamaError(f"Model '{model}' isn't installed in Ollama — run `ollama pull {model}`.")
            raise OllamaError(f"Ollama error ({resp.status_code}): {detail[:300]}")

        try:
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise OllamaError(f"Ollama error: {event['error']}")
                text = event.get("message", {}).get("content", "")
                if text:
                    yield "text", text
                if event.get("done"):
                    yield "done", {
                        "model": event.get("model", model),
                        "stop_reason": event.get("done_reason", "stop"),
                        "input_tokens": event.get("prompt_eval_count", 0),
                        "output_tokens": event.get("eval_count", 0),
                    }
                    return
        except requests.Timeout:
            raise OllamaError("Ollama stopped responding mid-answer — try again or use a smaller model.") from None
        except requests.ConnectionError:
            raise OllamaError("Lost the connection to Ollama mid-answer — is it still running?") from None

    raise OllamaError("Ollama ended the answer unexpectedly.")
