"""Hybrid search runs against in-memory Qdrant with fake local models."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from lab import vacancy_mcp, vacancy_retrieval as retrieval


@pytest.fixture
def hybrid(monkeypatch):
    db = QdrantClient(":memory:")
    real_close = db.close
    monkeypatch.setattr(db, "close", Mock())
    monkeypatch.setattr(retrieval, "client", lambda: db)

    def dense_vector(text):
        return np.array([1.0, float("Kafka" in text)] + [0.0] * 382)

    def sparse_vector(text):
        return SimpleNamespace(indices=np.array([1 if "Kafka" in text else 2]), values=np.array([1.0]))

    dense = SimpleNamespace(
        embed=Mock(side_effect=lambda texts: map(dense_vector, texts)),
        query_embed=Mock(side_effect=lambda texts: map(dense_vector, texts)),
    )
    sparse = SimpleNamespace(
        embed=Mock(side_effect=lambda texts: map(sparse_vector, texts)),
        query_embed=Mock(side_effect=lambda texts: map(sparse_vector, texts)),
    )
    reranker = SimpleNamespace(rerank=Mock(side_effect=lambda query, documents: iter(range(len(documents)))))
    monkeypatch.setattr(retrieval, "_fastembed_models", lambda _: (dense, sparse, reranker))
    try:
        yield db, dense, sparse, reranker
    finally:
        real_close()


def test_hybrid_index_and_rrf_reranking(hybrid, monkeypatch):
    db, dense, sparse, reranker = hybrid
    facts = {f"F{i}": f"Настроил сервис {i} с Kafka" for i in range(1, 21)}
    query = "Работа с Kafka"
    settings = retrieval.SearchSettings(mode="hybrid")
    ask_qdrant = Mock(wraps=db.query_points)
    monkeypatch.setattr(db, "query_points", ask_qdrant)

    paths = retrieval.rank_evidence(facts, [query], snapshot="resume", settings=settings)
    info = db.get_collection(retrieval.HYBRID_COLLECTION)
    assert info.config.params.vectors["dense"].size == 384
    assert info.config.params.sparse_vectors["sparse"].modifier == models.Modifier.IDF
    assert db.count(retrieval.HYBRID_COLLECTION).count == 20
    request = ask_qdrant.call_args.kwargs
    assert request["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert [prefetch.using for prefetch in request["prefetch"]] == ["dense", "sparse"]
    assert all(prefetch.filter == request["query_filter"] for prefetch in request["prefetch"])
    assert request["limit"] == 15

    path = paths[0]
    assert len(path.vector) == 15
    reranker.rerank.assert_called_once_with(query, [facts[key] for key in path.vector])
    assert path.fused == list(reversed(path.vector))[:5]
    assert path.mode == "hybrid"

    retrieval.rank_evidence(facts, [query], snapshot="resume", settings=settings)
    assert dense.embed.call_count == sparse.embed.call_count == 1


def test_bilingual_evidence_survives_reranking_and_respects_scope(hybrid):
    facts = {f"F{i}": "Разработал сервис" for i in range(22)}
    facts["F16"] = "Проведение код-ревью"
    facts["F19"] = "Ревью кода в учебном проекте"
    contexts = {key: "production" for key in facts}
    contexts["F19"] = "learning"
    paths = retrieval.rank_evidence(
        facts, ["Do code reviews"], settings=retrieval.SearchSettings(mode="hybrid"),
        experience="production", experience_by_fact=contexts,
    )
    assert "F16" in paths[0].fused
    assert "F19" not in paths[0].fused
    assert len(paths[0].fused) <= retrieval.EVIDENCE_LIMIT


def test_mcp_hybrid_filters_snapshot_and_experience(hybrid, monkeypatch):
    monkeypatch.setenv("VACANCY_SEARCH_MODE", "hybrid")
    query = "Kafka"
    scoped = {
        "F1": {"text": "Kafka в рабочем сервисе", "experience": "production"},
        "F2": {"text": "Kafka в учебном проекте", "experience": "learning"},
    }
    retrieval.rank_evidence({"F9": "Kafka из другого снимка"}, [query], snapshot="other")
    monkeypatch.setattr(vacancy_mcp, "load", lambda _: scoped)
    result = vacancy_mcp.search_facts("ours", [query], "production")
    assert isinstance(result, vacancy_mcp.SearchResult)
    assert result.paths[0].vector == result.paths[0].fused == ["F1"]


def test_hash_mode_preserves_existing_graph_ranking(monkeypatch):
    monkeypatch.setenv("VACANCY_SEARCH_MODE", "hash")
    monkeypatch.setattr(retrieval, "retrieve", Mock(return_value=[["F1"]]))
    fail_if_loaded = Mock(side_effect=AssertionError("Hash must not load FastEmbed"))
    monkeypatch.setattr(retrieval, "_fastembed_models", fail_if_loaded)
    result = retrieval.rank_evidence({"F1": "Использовал Postgres"}, ["PostgreSQL"])
    assert result[0].vector == result[0].fused == ["F1"]
    assert result[0].graph == {"F1": ["PostgreSQL"]}
    fail_if_loaded.assert_not_called()
    with pytest.raises(ValidationError):
        retrieval.SearchSettings(mode="invalid")
