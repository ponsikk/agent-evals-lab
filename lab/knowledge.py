import hashlib
import json
import os
import re
from contextlib import closing
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from .domain import CATALOG

COLLECTION = "work_examples_v1"


def vector(text: str) -> list[float]:
    """Deterministic token hashing for a small offline corpus."""
    values = [0.0] * 256
    for word in re.findall(r"\w+", text.casefold()):
        slot = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % len(
            values
        )
        values[slot] += 1.0
    return values


def client():
    return QdrantClient(
        url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        timeout=5,
        check_compatibility=False,
    )


def seed():
    with closing(client()) as db:
        if not db.collection_exists(COLLECTION):
            db.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(
                    size=256, distance=models.Distance.COSINE
                ),
            )
        points = []
        for index, (key, (title, manual, assisted, acceptance)) in enumerate(
            CATALOG.items()
        ):
            points.append(
                models.PointStruct(
                    id=index,
                    vector=vector(title + " " + acceptance),
                    payload={
                        "id": key,
                        "domain": "booking",
                        "scope": acceptance,
                        "title": title,
                        "manual": manual,
                        "assisted": assisted,
                        "synthetic": True,
                    },
                )
            )
        examples = json.loads(
            Path(__file__).with_name("work_examples.json").read_text(encoding="utf-8")
        )
        for record in examples:
            points.append(
                models.PointStruct(
                    id=str(
                        uuid5(NAMESPACE_URL, "agent-evals-lab/work/" + record["id"])
                    ),
                    vector=vector(record["title"] + " " + record["scope"]),
                    payload={**record, "synthetic": True},
                )
            )
        db.upsert(COLLECTION, points, wait=True)


def search(text: str, domain: str | None = None) -> list[dict]:
    with closing(client()) as db:
        hits = db.query_points(
            COLLECTION,
            query=vector(text),
            limit=3,
            with_payload=True,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="domain", match=models.MatchValue(value=domain)
                    )
                ]
            )
            if domain
            else None,
        ).points
    return [dict(hit.payload, score=round(hit.score, 4)) for hit in hits]
