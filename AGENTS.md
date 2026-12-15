# Vacancy agent evaluation

For agent optimization tasks, keep the evaluation harness, thresholds and gold labels fixed. Never change the evaluator or gold set to make a candidate pass. Work on train cases, validate on dev and reserve test for the release gate. Exclude test examples, raw résumés, credentials and private model responses from Codex tasks.

Changes explicitly requested for the evaluation system itself must be tested independently of any candidate improvement. Rerun comparisons under the new evaluator before publishing.
