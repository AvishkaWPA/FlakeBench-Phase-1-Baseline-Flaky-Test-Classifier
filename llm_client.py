import re
import time
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_URL: str = "http://localhost:11434/api/generate"
MODEL: str = "qwen2.5-coder:7b"

# Maximum characters of test code sent to the model.
# Keeps prompt size manageable for a 7-B context window.
MAX_CODE_CHARS: int = 4000

# Seconds to wait before retrying a failed request.
RETRY_DELAY: float = 2.0
MAX_RETRIES: int = 3


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_test(prompt: str) -> str:
    """
    Send *prompt* to Ollama and return the raw response string.

    Retries up to MAX_RETRIES times on connection / HTTP errors.

    Parameters
    ----------
    prompt : str
        Fully formatted prompt (from prompts.py).

    Returns
    -------
    str
        Raw text returned by the model (may contain reasoning + final label).

    Raises
    ------
    RuntimeError
        If all retries are exhausted.
    """
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,       # deterministic
            "seed": 42,             # reproducible
            "num_predict": 256,     # cap output tokens
        },
    }

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()["response"].strip()
        except (requests.RequestException, KeyError, ValueError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

    raise RuntimeError(
        f"Ollama request failed after {MAX_RETRIES} attempts: {last_error}"
    )


def parse_prediction(raw_response: str) -> int:
    """
    Extract FLAKY / NON_FLAKY from *raw_response* and return a binary label.

    The model may output reasoning text (CoT) before the final label, so we
    scan the response for the tokens rather than doing an exact match.

    Rules (in priority order):
      1. If the last non-empty line contains FLAKY / NON_FLAKY → use it.
      2. Otherwise, scan all lines bottom-up for the first match.
      3. If "NON_FLAKY" appears anywhere, prefer it over a bare "FLAKY".

    Returns
    -------
    int
        1 for FLAKY, 0 for NON_FLAKY.
        Defaults to 0 (NON_FLAKY) when neither token is found.
    """
    text = raw_response.strip().upper()

    # Check last non-empty line first (CoT ends with the label)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last = lines[-1]
        if "NON_FLAKY" in last:
            return 0
        if "FLAKY" in last:
            return 1

    # Fallback: full-text scan — NON_FLAKY before FLAKY to avoid false match
    if "NON_FLAKY" in text:
        return 0
    if "FLAKY" in text:
        return 1

    # Default: non-flaky (conservative — majority class)
    return 0


def truncate_code(code: str, max_chars: int = MAX_CODE_CHARS) -> str:
    """
    Truncate *code* to *max_chars* characters to avoid context overflow.

    Appends a comment so the model knows the code was cut.
    """
    if len(code) <= max_chars:
        return code
    return code[:max_chars] + "\n// ... [truncated for length]"


def check_ollama_available() -> bool:
    """
    Return True if Ollama is reachable, False otherwise.
    Prints a helpful message when unavailable.
    """
    try:
        resp = requests.get("http://localhost:11434/", timeout=5)
        return resp.status_code == 200
    except requests.RequestException:
        print(
            "\n[ERROR] Cannot reach Ollama at http://localhost:11434/\n"
            "  Make sure Ollama is running:  ollama serve\n"
            "  And the model is pulled:      ollama pull qwen2.5-coder:7b\n"
        )
        return False
