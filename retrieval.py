"""Frozen CLIP retrieval. Rows must be in the same order as their IDs."""
import numpy as np


def rank(queries, gallery, k):
    """Return stable top-k indices and cosine scores. Break ties by row ID."""
    if k < 1:
        raise ValueError("k must be positive")
    unit = []
    for matrix in (queries, gallery):
        x = np.asarray(matrix, dtype=np.float32)
        if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite feature matrix")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Cannot normalize a zero vector")
        unit.append(x / norms)
    scores = unit[0] @ unit[1].T
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return ids, np.take_along_axis(scores, ids, axis=1)


def evaluate(images, texts, owners, ks=(1, 5, 10)):
    """A hit in either direction means at least one paired item in top k."""
    owners = np.asarray(owners)
    if (owners.shape != (len(texts),) or not np.issubdtype(owners.dtype, np.integer)
            or not np.array_equal(np.unique(owners), np.arange(len(images)))):
        raise ValueError("Provide one image ID per caption and cover all images")
    if not ks or min(ks) < 1:
        raise ValueError("Invalid cutoff")
    ti, _ = rank(texts, images, max(ks))
    it, _ = rank(images, texts, max(ks))
    matches = {"T2I": ti == owners[:, None],
               "I2T": owners[it] == np.arange(len(images))[:, None]}
    return {f"{side}_R@{k}": float(hit[:, :k].any(axis=1).mean())
            for side, hit in matches.items() for k in ks}
