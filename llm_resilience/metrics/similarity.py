from __future__ import annotations

import threading

_lock = threading.Lock()
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer
                _embedder = SentenceTransformer("all-mpnet-base-v2")
    return _embedder


def similarity_S(a_prime: str, a_0: str, question_type: str = "factual") -> float:
    """
    Compute soft similarity S(a', a_0) in [0, 1].

    For ``boolq`` questions: exact match on the leading yes/no token.
    For all other types: cosine similarity of sentence embeddings,
    linearly mapped from [-1, 1] to [0, 1].

    Parameters
    ----------
    a_prime : str
        Model response to a perturbed prompt.
    a_0 : str
        Model response to the original reference prompt.
    question_type : str
        Question category; ``"boolq"`` enables binary scoring.

    Returns
    -------
    float
        Similarity score in [0, 1].
    """
    if question_type == "boolq":
        return float(_leading_yn(a_prime) == _leading_yn(a_0))

    from sentence_transformers import util

    embedder = _get_embedder()
    emb_prime = embedder.encode(a_prime, convert_to_tensor=True)
    emb_0 = embedder.encode(a_0, convert_to_tensor=True)
    raw = float(util.cos_sim(emb_prime, emb_0))
    return max(0.0, min(1.0, (raw + 1.0) / 2.0))


def _leading_yn(text: str) -> str:
    t = text.lower().strip()
    if t.startswith("yes") or " yes" in t[:30]:
        return "yes"
    if t.startswith("no") or " no" in t[:30]:
        return "no"
    return t[:10]
