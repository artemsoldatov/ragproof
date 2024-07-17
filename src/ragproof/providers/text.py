import hashlib
import math
import re

_TOKEN = re.compile(r"[a-z0-9]+")

# common words carry no topic signal; dropping them keeps overlap-based scoring
# from matching on "the"/"is" between unrelated texts
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "on", "in",
        "to", "for", "and", "or", "but", "with", "at", "by", "from", "as", "it", "its",
        "this", "that", "these", "those", "what", "which", "who", "whom", "how", "when",
        "where", "why", "do", "does", "did", "you", "he", "she", "we", "they", "my",
        "your", "our", "their", "per", "into", "not", "no", "off", "up", "down",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1]


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS}


def _bucket(token: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(token.encode(), digest_size=8).digest()
    idx = int.from_bytes(h[:4], "big") % dim
    sign = 1.0 if h[4] & 1 else -1.0
    return idx, sign


def hashing_vector(text: str, dim: int) -> list[float]:
    """Deterministic hashing vectorizer. Texts that share tokens land close in
    cosine space, so the fake embedder behaves like a real one for retrieval —
    same input, same vector, no model or network."""
    vec = [0.0] * dim
    for token in tokenize(text):
        idx, sign = _bucket(token, dim)
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def token_overlap(query: str, doc: str) -> float:
    q = content_tokens(query)
    d = content_tokens(doc)
    if not q:
        return 0.0
    return len(q & d) / len(q)
