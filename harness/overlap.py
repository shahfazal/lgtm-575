"""Metric #3: issue-overlap (relevance).

How close is a haiku to its source review in meaning, measured against a shuffle
floor so that shared code vocabulary cannot fake a high score. Embeddings come
from all-MiniLM-L6-v2; the heavy import is lazy so the pure logic
(`discrimination`) can be tested without the model installed.
"""
_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def similarity_matrix(haikus, reviews):
    """Pairwise cosine similarity. Returns an NxN list where M[i][j] is the
    similarity between haikus[i] and reviews[j]. The diagonal (i == j) is the
    real pairs; everything off the diagonal is a mismatched pair (the shuffle
    floor).
    """
    from sentence_transformers import util

    model = _get_model()
    h = model.encode(haikus, normalize_embeddings=True)
    r = model.encode(reviews, normalize_embeddings=True)
    return util.cos_sim(h, r).tolist()


def similarity(text_a, text_b):
    """Cosine similarity between two texts (a single pair)."""
    from sentence_transformers import util

    model = _get_model()
    embs = model.encode([text_a, text_b], normalize_embeddings=True)
    return float(util.cos_sim(embs[0], embs[1])[0][0])


def discrimination(matrix):
    """Given the NxN similarity matrix, measure how well the metric separates
    real pairs from the shared-vocabulary floor. Return a dict with:
      - real_mean:    mean of the diagonal (haiku vs its own review)
      - shuffle_mean: mean of the off-diagonal entries (mismatched pairs)
      - gap:          real_mean - shuffle_mean (the real discriminating signal)

    A big gap means the metric is measuring issue-overlap; a small gap means it
    is mostly measuring shared vocabulary.
    """
    real_total = 0
    shuffle_total = 0
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            if i == j:
                real_total += val
            else:
                shuffle_total += val
    n = len(matrix)
    real_mean = real_total / n
    shuffle_mean = shuffle_total / (n * n - n)

    return {"real_mean": real_mean, "shuffle_mean": shuffle_mean, "gap": real_mean - shuffle_mean}

