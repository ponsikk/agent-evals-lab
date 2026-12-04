## ADDED Requirements

### Requirement: Customer request
A configured lab SHALL accept a short business request as its only required user input for a new estimate. The service SHALL supply both effort scenarios and its internal rate card.

#### Scenario: Plain brief
- **WHEN** a customer describes a desired product without mentioning estimation policy
- **THEN** the lab prepares requirements and estimates manual and AI-assisted human effort, showing assumptions and open questions.

#### Scenario: Inspect an estimate
- **WHEN** a completed run contains estimator tool events
- **THEN** the result exposes the tools called for the estimate.
