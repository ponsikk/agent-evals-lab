"""Search facts within a single résumé snapshot."""

import hashlib
import json
import re
from contextlib import closing
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from .knowledge import client, vector

COLLECTION = "vacancy_facts_v1"
SEARCH_STOPWORDS = {
    "and", "the", "with", "for", "from", "you", "your", "our", "have", "are",
    "must", "required", "experience", "работа", "работы", "опыт", "нужен", "нужно",
}


def search_terms(text):
    return set(re.findall(r"\w{2,}", text.casefold())) - SEARCH_STOPWORDS


def retrieve(facts, criteria, *, snapshot=None, experience_by_fact=None, experience=None):
    if snapshot is None:
        snapshot = hashlib.sha256(
            json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
    fact_terms = {key: search_terms(text) for key, text in facts.items()}
    with closing(client()) as db:
        if not db.collection_exists(COLLECTION):
            try:
                db.create_collection(
                    COLLECTION,
                    vectors_config=models.VectorParams(
                        size=256, distance=models.Distance.COSINE
                    ),
                )
            except UnexpectedResponse as exc:
                if exc.status_code != 409 or not db.collection_exists(COLLECTION):
                    raise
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
        scope = models.Filter(
            must=[
                models.FieldCondition(
                    key="snapshot", match=models.MatchValue(value=snapshot)
                )
            ]
        )
        if experience is not None:
            scope.must.append(
                models.FieldCondition(key="experience", match=models.MatchValue(value=experience))
            )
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

