import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

from lab import review


class DualReview(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(
            os.environ,
            {"REVIEWER_MODEL": "test/first", "SECOND_REVIEWER_MODEL": "test/peer"},
        )
        env.start()
        self.addCleanup(env.stop)
        log = patch.object(review.activity, "emit")
        log.start()
        self.addCleanup(log.stop)
        self.data = {
            "mode": "live",
            "run_id": "test",
            "stage": "Проверка сметы и ТЗ",
            "artifact": {
                "brief": "Бот",
                "spec": {"requirements": []},
                "estimate": {"rows": []},
            },
        }

    async def test_independent_clean_reviews(self):
        started = set()
        both = asyncio.Event()

        async def clean(role, schema, instruction, payload):
            self.assertEqual(payload, self.data["artifact"])
            started.add(role)
            if len(started) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), timeout=3)
            return review.Assessment(
                summary="Проверены представленные данные", issues=[]
            )

        with patch.object(review, "structured", side_effect=clean) as call:
            result = await review.panel.ainvoke(self.data)
        self.assertEqual(call.await_count, 2)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["decision"], "Оба ревьюера не указали дефектов")

    async def test_peer_validation(self):
        async def answer(role, schema, instruction, payload):
            if schema is review.Assessment:
                return schema(
                    summary="Проверены аналоги",
                    issues=["Нет аналога бота"]
                    if role == "SECOND_REVIEWER"
                    else ["Часы без основания"],
                )
            idx = payload["findings"][0]
            self.assertEqual(
                idx["finding"],
                "Нет аналога бота" if role == "REVIEWER" else "Часы без основания",
            )
            return schema(
                votes=[
                    review.Vote(
                        number=1,
                        verdict="confirm" if role == "REVIEWER" else "dispute",
                        reason="Проверена строка сметы",
                    )
                ]
            )

        with patch.object(review, "structured", side_effect=answer) as call:
            result = await review.panel.ainvoke(self.data)
        self.assertEqual(call.await_count, 4)
        self.assertEqual(result["decision"], "Есть разногласия")
        self.assertEqual(
            [x["verdict"] for x in result["findings"]], ["dispute", "confirm"]
        )
        self.assertEqual(len(result["issues"]), 2)

    async def test_incomplete_checks_fail(self):
        async def incomplete(role, schema, instruction, payload):
            if schema is review.Assessment:
                return schema(summary="Проверен источник", issues=["Нет источника"])
            return schema(votes=[])

        with (
            patch.object(review, "structured", side_effect=incomplete),
            self.assertRaises(ValueError),
        ):
            await review.panel.ainvoke(self.data)
        with (
            patch.object(review, "structured", side_effect=RuntimeError("provider")),
            self.assertRaises(RuntimeError),
        ):
            await review.panel.ainvoke(self.data)

    async def test_optional_single_reviewer(self):
        one = AsyncMock(
            return_value=review.Assessment(
                summary="Проверена смета", issues=["Не указан объём"]
            )
        )
        with (
            patch.dict(os.environ, {"SECOND_REVIEWER_MODEL": ""}),
            patch.object(review, "structured", one),
        ):
            result = await review.panel.ainvoke(self.data)
        self.assertEqual(one.await_count, 1)
        self.assertEqual(result["findings"][0]["verdict"], "single")
        self.assertEqual(result["issues"], ["Не указан объём"])
