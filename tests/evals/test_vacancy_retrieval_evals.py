"""Use the real DeepEval metrics with a fake judge and synthetic retrieval."""

from unittest.mock import Mock

import pytest
from deepeval.models import DeepEvalBaseLLM

from lab import vacancy_deepeval
from lab import vacancy_retrieval_evals as ev
from lab.vacancy_retrieval import EvidencePath


CASE = {
    "key": "api",
    "query": "FastAPI и PostgreSQL",
    "facts": {
        "F1": "Разработал API на FastAPI.",
        "F2": "Хранил историю поставок в PostgreSQL.",
        "F3": "Настраивал сборку Android.",
    },
    "gold_fact_ids": ("F1", "F2"),
}


class FixedJudge(DeepEvalBaseLLM):
    def __init__(self, verdicts):
        self.verdicts = iter(verdicts)
        self.prompts = []
        super().__init__("evaluation-mock")

    def load_model(self):
        return self

    def get_model_name(self):
        return self.name

    def generate(self, prompt, schema):
        self.prompts.append(prompt)
        return schema.model_validate({
            "verdicts": [{"verdict": verdict, "reason": "Фикстура"} for verdict in next(self.verdicts)],
        })

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


def mock_rank(monkeypatch, *, empty=False, failure=False):
    def rank(facts, queries, *, settings, qdrant):
        assert facts == CASE["facts"]
        assert queries == [CASE["query"]]
        if settings.mode == "hybrid" and failure:
            raise RuntimeError("Изолированный сбой индекса")
        if settings.mode == "hash":
            ids = [] if empty else ["F3", "F1"]
        else:
            ids = ["F2", "F1"]
        return [EvidencePath(vector=ids, graph={}, fused=ids, mode=settings.mode)]

    stub = Mock(side_effect=rank)
    monkeypatch.setattr(ev, "rank_evidence", stub)
    return stub


def test_compare_uses_real_metrics_and_one_control_profile(monkeypatch):
    rank = mock_rank(monkeypatch)
    case = ev.RetrievalCase.model_validate(CASE)
    judge = FixedJudge([["no", "yes"], ["yes", "no"], ["yes", "yes"], ["yes", "yes"]])

    rows = ev.compare(judge, [case])
    baseline, hybrid = rows
    assert baseline.fact_ids == ["F3", "F1"]
    assert hybrid.fact_ids == ["F2", "F1"]
    assert rank.call_args_list[0].kwargs["qdrant"] is rank.call_args_list[1].kwargs["qdrant"]
    assert baseline.precision.score == baseline.recall.score == pytest.approx(0.5)
    assert hybrid.precision.score == hybrid.recall.score == pytest.approx(1.0)
    assert len(judge.prompts) == 4
    assert "Android" in judge.prompts[0] and "Android" not in judge.prompts[2]
    assert "PostgreSQL" in judge.prompts[0] and "PostgreSQL" in judge.prompts[2]
    assert "0.500" in ev.render_table(rows)
    assert "+0.500" in ev.render_table(rows)


def test_empty_and_failed_searches_have_distinct_results(monkeypatch):
    mock_rank(monkeypatch, empty=True, failure=True)
    rows = ev.compare(FixedJudge([]), [ev.RetrievalCase.model_validate(CASE)])
    assert rows[0].precision.score == rows[0].recall.score == 0
    assert rows[1].retrieval_error == "RuntimeError"
    assert rows[1].precision.score is None
    assert "RuntimeError" in ev.render_table(rows)


def test_cli_reports_comparison_without_writer_or_reviewer(monkeypatch, capsys):
    mock_rank(monkeypatch)
    monkeypatch.setattr(ev, "RETRIEVAL_CASES", (ev.RetrievalCase.model_validate(CASE),))
    monkeypatch.delenv("WRITER_MODEL", raising=False)
    monkeypatch.delenv("REVIEWER_MODEL", raising=False)
    monkeypatch.setenv("MODEL_API_KEY", "mock-key")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "evaluation-mock")
    monkeypatch.setattr(vacancy_deepeval, "StructuredJudge", lambda **_: FixedJudge([
        ["no", "yes"], ["yes", "no"], ["yes", "yes"], ["yes", "yes"],
    ]))

    assert vacancy_deepeval.main(["--compare-retrieval"]) == 0
    summary = capsys.readouterr().out
    assert "Contextual Precision" in summary and "Contextual Recall" in summary
    assert "| hash | 0.500 | 0.500 |" in summary
    assert "| hybrid + rerank | 1.000 | 1.000 |" in summary



def test_cli_returns_failure_when_judge_measurement_is_missing(monkeypatch, capsys):
    mock_rank(monkeypatch, empty=True)
    monkeypatch.setattr(ev, "RETRIEVAL_CASES", (ev.RetrievalCase.model_validate(CASE),))
    monkeypatch.setenv("MODEL_API_KEY", "mock-key")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "evaluation-mock")

    class UnavailableJudge(FixedJudge):
        def generate(self, prompt, schema):
            raise ValueError("Mock judge failure")

    monkeypatch.setattr(vacancy_deepeval, "StructuredJudge", lambda **_: UnavailableJudge([]))
    assert vacancy_deepeval.main(["--compare-retrieval"]) == 1
    summary = capsys.readouterr().out
    assert "Precision ValueError" in summary and "Recall ValueError" in summary
    assert "| Дельта hybrid − hash | — | — |" in summary
