# local-lab Specification

## Purpose
Run reproducible local experiments that turn project briefs into specifications and estimates, compare review strategies, and retain evidence for each result.

## Requirements

### Requirement: Local startup
The system SHALL start a local browser application and its dependencies through Docker Compose without model credentials.

#### Scenario: Fresh checkout
- **WHEN** a user runs Docker Compose with a working Docker Engine
- **THEN** the application offers a runnable labeled demo and persists completed results across restarts.

### Requirement: Locked Python dependencies
The Docker build SHALL install Python dependencies from pyproject.toml and uv.lock using uv sync --locked.

#### Scenario: Consistent lock
- **WHEN** the image is built with the committed project manifest and lock
- **THEN** uv installs the locked environment without re-resolving versions.

### Requirement: Specification and estimate
The system SHALL produce a technical specification with an estimate and a verification report for each completed run.

#### Scenario: Changed scope
- **WHEN** recurring bookings are added to the demo brief
- **THEN** the estimate includes additional work and its calculation uses a synthetic hourly rate of 1500 RUB.

### Requirement: Review experiment
The system SHALL offer baseline, final review and staged review under explicit demo and live execution modes.

#### Scenario: Independent checks
- **WHEN** a demo has finished
- **THEN** the report identifies missing expected scope, arithmetic errors and review events independently of the reviewer verdict.

#### Scenario: Live mode
- **WHEN** a configured user submits a custom brief in live mode
- **THEN** the writer receives the brief and reviewer calls follow the chosen strategy; provider failures are surfaced.

### Requirement: Return from API documentation
The /docs page SHALL offer a visible return link outside the Swagger scroll area.

#### Scenario: Opened from a report
- **WHEN** a user opens API documentation from a report and clicks the return link
- **THEN** the same report opens.

#### Scenario: Direct entry
- **WHEN** documentation is opened directly
- **THEN** the return link leads to the lab home page.

### Requirement: Customer request
A configured lab SHALL accept a short business request as its only required user input for a new estimate. The service SHALL supply both effort scenarios and its internal rate card.

#### Scenario: Plain brief
- **WHEN** a customer describes a desired product without mentioning estimation policy
- **THEN** the lab prepares requirements and estimates manual and AI-assisted human effort, showing assumptions and open questions.

#### Scenario: Inspect an estimate
- **WHEN** a completed run contains estimator tool events
- **THEN** the result exposes the tools called for the estimate.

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
