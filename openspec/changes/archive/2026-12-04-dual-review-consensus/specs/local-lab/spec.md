## ADDED Requirements

### Requirement: Independent review with evidence
The lab SHALL report the configured identities, assessments, and peer decisions in each enabled review stage.

#### Scenario: Reviewer disagreement
- **WHEN** one reviewer flags a defect and the other disputes it
- **THEN** the history retains both positions and the author receives a request to verify the disputed item within the existing repair budget.

#### Scenario: No defects
- **WHEN** both reviewers return no findings
- **THEN** each reviewer's assessment is recorded and the graph proceeds without a forced finding or extra peer model call.

#### Scenario: Unavailable reviewer
- **WHEN** a configured reviewer fails
- **THEN** the run records a failure rather than treating the missing review as an approval.
