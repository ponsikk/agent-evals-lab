# desktop-client Specification

## Purpose
Launch the local lab from a Windows desktop and inspect evidence for its tools.

## Requirements

### Requirement: Windows desktop
The project SHALL provide a Windows desktop window and a source launcher using locked dependencies.

#### Scenario: User opens the lab
- **WHEN** the user starts the desktop from a checkout with Docker Desktop installed
- **THEN** the desktop starts the local stack, waits for readiness and opens its actual published loopback endpoint in an application window.

#### Scenario: Demo and evidence
- **WHEN** a desktop user runs the staged demo
- **THEN** the window displays the estimate, checks and both report downloads; a local diagnostic can show A2A, MCP and Qdrant evidence without an LLM key.
