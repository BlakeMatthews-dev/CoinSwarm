---
paths:
  - "**"
---

# Test Failure Ownership

## Rule

ANY test failure you discover is YOUR problem to fix -- not "pre-existing", not "out of scope".

This system handles real money. A failing test is a production risk regardless of when it was introduced.

## What this means in practice

- NEVER write "this failure is pre-existing" and move on
- NEVER say a failure is not your problem because you didn't cause it
- If a fix is large, explicitly defer it: "I am deferring this to task #N" and create the task -- do not dismiss
- Step 7 of the 12-step rhythm (run the suite) is meant to catch ALL failures, not just regressions from the current change

## Applies to

- Unit tests
- Integration tests
- Soundness / EDD tests
- Lint / ruff / mypy / bandit checks
- Any CI signal
