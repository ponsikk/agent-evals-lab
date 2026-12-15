"""Search facts within a single résumé snapshot."""

import hashlib
import json
import os
import re
from contextlib import closing, nullcontext
from functools import lru_cache
from itertools import batched
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from .knowledge import client, vector
from .vacancy_graph import PRACTICES, SEARCH_ONLY, evidence_paths, fuse_rankings, technology_paths

COLLECTION = "vacancy_facts_v1"
HYBRID_COLLECTION = "vacancy_facts_hybrid_v1"
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
DENSE_SIZE = 384
PREFETCH_LIMIT = 30
CANDIDATE_LIMIT = 15
EVIDENCE_LIMIT = 5
MCP_QUERY_LIMIT = 20
SearchMode = Literal["hash", "hybrid"]

SEARCH_STOPWORDS = {
    "and", "the", "with", "for", "from", "you", "your", "our", "have", "are",
    "must", "required", "experience", "работа", "работы", "опыт", "нужен", "нужно",
}


class SearchSettings(BaseModel):
    mode: SearchMode = "hash"
    cache_dir: str | None = None

    @classmethod
    def from_env(cls):
        return cls.model_validate({
            "mode": os.getenv("VACANCY_SEARCH_MODE", "hash"),
            "cache_dir": os.getenv("FASTEMBED_CACHE_PATH") or None,
        })

    @property
    def collection(self):
        return HYBRID_COLLECTION if self.mode == "hybrid" else COLLECTION


class EvidencePath(BaseModel):
    vector: list[str]
    graph: dict[str, list[str]]
    fused: list[str]
    mode: SearchMode = "hash"


def search_terms(text):
    return set(re.findall(r"\w{2,}", text.casefold())) - SEARCH_STOPWORDS


def snapshot_filter(snapshot, experience):
    fields = [models.FieldCondition(key="snapshot", match=models.MatchValue(value=snapshot))]
    if experience is not None:
        fields.append(models.FieldCondition(key="experience", match=models.MatchValue(value=experience)))
    return models.Filter(must=fields)


def create_collection(db, collection, **config):
    if not db.collection_exists(collection):
        try:
            db.create_collection(collection, **config)
        except UnexpectedResponse as exc:
            if exc.status_code not in (400, 409) or not db.collection_exists(collection):
                raise


def qdrant_session(qdrant):
    return closing(client()) if qdrant is None else nullcontext(qdrant)


def retrieve(facts, criteria, *, snapshot=None, experience_by_fact=None, experience=None, qdrant=None):
    if snapshot is None:
        snapshot = hashlib.sha256(
            json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
    fact_terms = {key: search_terms(text) for key, text in facts.items()}
    with qdrant_session(qdrant) as db:
        create_collection(db, COLLECTION, vectors_config=models.VectorParams(
            size=256, distance=models.Distance.COSINE,
        ))
        db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, f"vacancy/{snapshot}/{key}")),
                    vector=vector(value),
                    payload={
                        "snapshot": snapshot, "fact_id": key,
                        "experience": (experience_by_fact or {}).get(key, "unknown"),
                    },
                )
                for key, value in facts.items()
            ],
            wait=True,
        )
        scope = snapshot_filter(snapshot, experience)
        candidates = []
        for query in criteria:
            terms = search_terms(query)
            points = db.query_points(
                COLLECTION, query=vector(query), query_filter=scope, limit=8
            ).points
            candidates.append([
                point.payload["fact_id"]
                for point in points
                if terms & fact_terms[point.payload["fact_id"]]
            ][:3])
        return candidates



@lru_cache(maxsize=1)
def _fastembed_models(cache_dir):
    from fastembed import SparseTextEmbedding, TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return (
        TextEmbedding(DENSE_MODEL, cache_dir=cache_dir, threads=2),
        SparseTextEmbedding(SPARSE_MODEL, cache_dir=cache_dir, disable_stemmer=True),
        TextCrossEncoder(RERANK_MODEL, cache_dir=cache_dir, threads=2),
    )


def sparse_vector(embedding):
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def index_hybrid(db, snapshot, facts, contexts, dense, sparse):
    create_collection(
        db, HYBRID_COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    ids = {key: str(uuid5(NAMESPACE_URL, f"vacancy/{snapshot}/{key}")) for key in facts}
    indexed = {
        point.id for point in db.retrieve(
            HYBRID_COLLECTION, ids=list(ids.values()), with_payload=False, with_vectors=False,
        )
    }
    pending = [key for key, point_id in ids.items() if point_id not in indexed]
    for batch in batched(pending, 64):
        texts = [facts[key] for key in batch]
        db.upsert(
            HYBRID_COLLECTION,
            points=[
                models.PointStruct(
                    id=ids[key],
                    vector={"dense": dense_embedding.tolist(), "sparse": sparse_vector(sparse_embedding)},
                    payload={"snapshot": snapshot, "fact_id": key, "experience": contexts.get(key, "unknown")},
                )
                for key, dense_embedding, sparse_embedding in zip(
                    batch, dense.embed(texts), sparse.embed(texts), strict=True,
                )
            ],
            wait=True,
        )


def hybrid_paths(facts, scoped, criteria, snapshot, contexts, experience, cache_dir, qdrant):
    if not scoped or not criteria:
        return [EvidencePath(vector=[], graph={}, fused=[], mode="hybrid") for _ in criteria]

    dense, sparse, reranker = _fastembed_models(cache_dir)
    scope = snapshot_filter(snapshot, experience)
    candidate_lists = []
    with qdrant_session(qdrant) as db:
        index_hybrid(db, snapshot, facts, contexts, dense, sparse)
        query_vectors = zip(dense.query_embed(criteria), sparse.query_embed(criteria), strict=True)
        for _, (dense_query, sparse_query) in zip(criteria, query_vectors, strict=True):
            points = db.query_points(
                HYBRID_COLLECTION,
                prefetch=[
                    models.Prefetch(query=dense_query.tolist(), using="dense", filter=scope, limit=PREFETCH_LIMIT),
                    models.Prefetch(query=sparse_vector(sparse_query), using="sparse", filter=scope, limit=PREFETCH_LIMIT),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=scope, limit=CANDIDATE_LIMIT, with_payload=["fact_id"],
            ).points
            candidate_lists.append([
                key for point in points if (key := (point.payload or {}).get("fact_id")) in scoped
            ])

    paths = []
    for query, graph, candidates in zip(criteria, technology_paths(scoped, criteria), candidate_lists, strict=True):
        ids = []
        if candidates:
            scores = reranker.rerank(query, [scoped[key] for key in candidates])
            ranked = sorted(zip(scores, candidates, strict=True), key=lambda item: item[0], reverse=True)
            ids = [key for _, key in ranked[:EVIDENCE_LIMIT]]
        practices = {key: links for key, links in graph.items() if (PRACTICES.keys() | SEARCH_ONLY.keys()) & set(links)}
        ids = fuse_rankings(ids, practices, EVIDENCE_LIMIT)
        paths.append(EvidencePath(vector=candidates, graph=graph, fused=ids, mode="hybrid"))
    return paths


def rank_evidence(
    facts, criteria, *, snapshot=None, experience_by_fact=None, experience=None, settings=None,
    qdrant: QdrantClient | None = None,
) -> list[EvidencePath]:
    settings = settings if settings is not None else SearchSettings.from_env()
    contexts = experience_by_fact or {}
    scoped = facts if experience is None else {
        key: text for key, text in facts.items() if contexts.get(key, "unknown") == experience
    }
    if settings.mode == "hybrid":
        if snapshot is None:
            payload = json.dumps([facts, contexts], ensure_ascii=False, sort_keys=True)
            snapshot = hashlib.sha256(payload.encode()).hexdigest()
        return hybrid_paths(facts, scoped, criteria, snapshot, contexts, experience, settings.cache_dir, qdrant)

    vectors = retrieve(
        facts, criteria, snapshot=snapshot, experience_by_fact=contexts, experience=experience, qdrant=qdrant,
    )
    return [EvidencePath.model_validate(path) for path in evidence_paths(scoped, criteria, vectors)]


if __name__ == "__main__":
    _fastembed_models(SearchSettings.from_env().cache_dir)
    print("Модели гибридного поиска готовы.")
