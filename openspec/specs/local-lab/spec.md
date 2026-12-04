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
