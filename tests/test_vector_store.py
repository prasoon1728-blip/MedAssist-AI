import numpy as np
import pytest

from app.rag.vector_store import FaissVectorStore, load_store_if_exists


def _one_hot(dim: int, hot: int) -> list[float]:
    vec = np.zeros(dim, dtype="float32")
    vec[hot] = 1.0
    return vec.tolist()


def test_add_and_search_returns_nearest():
    store = FaissVectorStore(dimension=4, index_dir="unused")
    store.add(
        [_one_hot(4, 0), _one_hot(4, 1)],
        [
            {"text": "alpha", "document": "a.pdf", "page": 1},
            {"text": "beta", "document": "b.pdf", "page": 2},
        ],
    )
    assert len(store) == 2

    hits = store.search(_one_hot(4, 1), top_k=1)
    assert hits[0]["text"] == "beta"
    assert hits[0]["page"] == 2
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_search_empty_store_returns_empty():
    store = FaissVectorStore(dimension=4, index_dir="unused")
    assert store.search(_one_hot(4, 0)) == []


def test_top_k_is_capped_at_store_size():
    store = FaissVectorStore(dimension=4, index_dir="unused")
    store.add([_one_hot(4, 0)], [{"text": "only", "document": "a.pdf", "page": 1}])
    assert len(store.search(_one_hot(4, 0), top_k=10)) == 1


def test_dimension_mismatch_raises():
    store = FaissVectorStore(dimension=4, index_dir="unused")
    with pytest.raises(ValueError):
        store.add([_one_hot(3, 0)], [{"text": "bad"}])


def test_save_and_load_roundtrip(tmp_path):
    index_dir = str(tmp_path / "index")
    store = FaissVectorStore(dimension=4, index_dir=index_dir)
    store.add([_one_hot(4, 2)], [{"text": "gamma", "document": "g.pdf", "page": 7}])
    store.save()

    loaded = load_store_if_exists(index_dir)
    assert loaded is not None
    assert len(loaded) == 1
    hits = loaded.search(_one_hot(4, 2), top_k=1)
    assert hits[0]["text"] == "gamma"
    assert hits[0]["page"] == 7


def test_load_store_if_exists_missing_dir(tmp_path):
    assert load_store_if_exists(str(tmp_path / "nope")) is None
