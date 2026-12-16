"""Offline cases for inherited verbs, evidence comparisons and parent costs."""

import unittest
from unittest.mock import patch

from lab import vacancy_experiment as experiment, vacancy_flow as flow
from lab.vacancy_atoms import AtomicDraft, missing_action_source
from lab.vacancy_improvement import accepted_costs, diagnose, evidence_losses


class ActionContext(unittest.IsolatedAsyncioTestCase):
    def test_inherited_verb_requires_direct_evidence_in_both_languages(self):
        for criterion, check, direct in (
            ("Document procedures and technical observations.", "technical observations",
             "Зафиксировал результаты экспериментов в отчёте."),
            ("Фиксировать ошибки и наблюдения.", "наблюдения", "Recorded observations during testing."),
            ("Explain the process and technical reasoning.", "technical reasoning",
             "Объяснил, почему выбрал подход."),
            ("Объяснять ход мыслей и выбор решения", "ход мыслей", "Presented the rationale for a change."),
        ):
            with self.subTest(check=check):
                self.assertTrue(missing_action_source(check, "Implemented a scheduling service.", criterion))
                self.assertFalse(missing_action_source(check, direct, criterion))
        self.assertFalse(missing_action_source("Document findings", "Reported findings without disclosing names."))
        self.assertFalse(missing_action_source("Explain technical reasoning", "Обосновал решение перед командой."))
        self.assertTrue(missing_action_source("Document findings", "Did not document findings."))
        self.assertTrue(missing_action_source("Document findings", "Wrote code. Analyzed findings."))
        self.assertFalse(missing_action_source("technical reasoning", "Built a model.", "Technical reasoning"))
        self.assertFalse(missing_action_source("Python", "Used Python.", "Document findings and use Python."))

    async def test_revision_keeps_supported_atoms_and_letter(self):
        question = "Document procedures and observations"
        data = dict(criteria=[question], criterion_sub_checks=[["Document procedures", "observations"]],
                    facts={"F1": "Documented procedures.", "F2": "Implemented a scheduler."},
                    language="en", ranked=[["F1", "F2"]], mode="live")
        draft = AtomicDraft(
            matches=[dict(index=1, explanation="All supported", proposal="Recorded observations",
                          proposal_fact="F2", sub_checks=[
                              dict(check=check, fact_id=f"F{i}", status="confirmed")
                              for i, check in enumerate(data["criterion_sub_checks"][0], 1)])],
            resume="Documented procedures.", letter="I documented procedures for the team.")
        with patch.object(flow, "ask", return_value=draft):
            result = await flow.draft(data)
            revised = await flow.revise({**data, **result, "issues": ["Check evidence"]})
        self.assertTrue(revised["revision_stopped"])
        match, = result["draft"]["matches"]
        self.assertEqual((match["status"], match["facts"]), ("partial", ["F1"]))
        self.assertEqual(match["proposal"], "")
        self.assertEqual([a["check"] for a in match["sub_checks"]], data["criterion_sub_checks"][0])
        self.assertEqual(result["draft"]["letter"], draft.letter)

    async def test_compare_has_governing_verb_even_for_legacy_loss(self):
        question = "Document inspections and findings"
        row = dict(index=1, status="matched", facts=["F1"], explanation="",
                   sub_checks=[dict(check="findings", fact_id="F1", status="confirmed")])
        old = dict(criteria=[question], facts={"F1": "Performed inspections."}, ranked=[["F1"]],
                   issues=[], draft=dict(matches=[row], resume="Inspections", letter="Hello"))
        after = dict(row, facts=[], status="gap", sub_checks=[dict(check="findings", status="missing")])
        new = dict(old, draft=dict(old["draft"], matches=[after]))
        losses = evidence_losses([row], [after], old["criteria"], old["facts"])
        self.assertTrue(any("F1" in str(item.observations) for item in diagnose(old)))
        judgment = experiment.Comparison(
            grounded=True, preserves_evidence=True, usefulness="same", reason="Unclear",
            evidence_reviews=[dict(change_id=1, verdict="uncertain", reason="No quote.")])
        with patch.object(flow, "ask", return_value=judgment) as ask:
            accepted, _ = await experiment.compare(old, new, 90, 85, losses=losses,
                                                   first_before=90, first_after=85)
        self.assertFalse(accepted)
        self.assertEqual(ask.await_args.args[-1]["disputed"][0]["criterion"], question)

    def test_costs_use_parent_and_include_revisions(self):
        summary = dict(baseline_tokens=120, baseline_first_pass=100, trials=[
            dict(number=1, parent=0, choice="focused_resume", accepted=True, tokens=105, first_pass_tokens=95),
            dict(number=2, parent=1, choice="gaps", accepted=False, tokens=200),
            dict(number=3, parent=1, choice="experience", accepted=True, tokens=108, first_pass_tokens=88)])
        report = "\n".join(accepted_costs(summary))
        self.assertIn("анализ -15 токенов (-12.50%), первый проход -5, повторы -10", report)
        self.assertIn("анализ +3 токенов (+2.86%), первый проход -7, повторы +10", report)
        self.assertNotIn("gaps", report)
        summary["trials"][0]["tokens"] = None
        self.assertEqual(accepted_costs(summary), [])
