## Why
Provide a Windows desktop entry point for the existing local evaluation stack.

## What Changes
A Python desktop window starts the stack and displays the same application. Add a source launcher, Windows executable build, local diagnostics and instructions for a live provider.

## Capabilities
### New Capabilities
- `desktop-client`: Windows startup and verification.

## Impact
New Windows host dependencies in optional uv groups. Compose continues to own backend data.
