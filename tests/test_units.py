import uuid

from ragproof.providers.text import cosine, hashing_vector
from ragproof.retrieval import chunk_text, reciprocal_rank_fusion


def test_hashing_vector_is_deterministic_and_semantic() -> None:
    a = hashing_vector("aurora cloud billing invoice", 256)
    assert a == hashing_vector("aurora cloud billing invoice", 256)
    # sharing words -> higher cosine than unrelated text
    near = hashing_vector("aurora cloud billing monthly", 256)
    far = hashing_vector("penguins swim in cold water", 256)
    assert cosine(a, near) > cosine(a, far)


def test_rrf_rewards_agreement() -> None:
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    # b is ranked highly by both lists, a and c by only one
    scores = reciprocal_rank_fusion([[a, b], [b, c]], k=60)
    assert scores[b] > scores[a]
    assert scores[b] > scores[c]


def test_chunking_keeps_sentences_whole() -> None:
    text = "First sentence here. Second sentence here. Third one is longer than the rest again."
    chunks = chunk_text(text, target_chars=40)
    assert len(chunks) >= 2
    assert all(not c.startswith(" ") for c in chunks)
    assert " ".join(chunks).replace("  ", " ").count("sentence") == 2
