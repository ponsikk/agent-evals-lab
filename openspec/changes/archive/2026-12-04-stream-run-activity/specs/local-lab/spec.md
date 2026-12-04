## ADDED Requirements

### Requirement: Estimation analogs
The estimator SHALL seed seven booking fixtures and 24 labelled synthetic work examples across six additional domains using stable IDs.

#### Scenario: Search and reseed
- **WHEN** the estimator restarts
- **THEN** the same analogs remain available for retrieval without duplication and the booking demo keeps its expected totals.

### Requirement: Live activity
The desktop SHALL show real run events during execution and allow reopening a run after closing its window.

#### Scenario: Estimator working
- **WHEN** the estimator calls its tools
- **THEN** the activity view receives tool activity before or as the estimate completes, with run-scoped ordered timestamps.

#### Scenario: Reconnect or finish
- **WHEN** the viewer reconnects
- **THEN** the stream resumes from its cursor and reports completion with a report link or a terminal failure.
