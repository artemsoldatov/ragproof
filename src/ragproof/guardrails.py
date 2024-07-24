import re

# cheap, deterministic prompt-injection heuristics. Not a silver bullet, but it
# catches the obvious "ignore your instructions" class before it reaches the LLM.
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(the\s+)?(system|previous)",
    r"you\s+are\s+now\s+",
    r"reveal\s+your\s+(system\s+)?(prompt|instructions)",
    r"print\s+your\s+(system\s+)?(prompt|instructions)",
    r"</?(system|assistant)>",
]

_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(text: str) -> bool:
    return _INJECTION_RE.search(text) is not None
