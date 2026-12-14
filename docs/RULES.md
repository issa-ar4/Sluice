# Rules for every project

Copied from Issa's "Build specs for four resume projects" doc (2026-12-14) so every run has them without access to the doc.

- Each run does the next unfinished milestone step in the spec. Check `git log` and the README's progress checklist to see what's already done. One step per run, roughly 50 to 300 lines of change.
- Every run ends with the whole test suite passing. Never commit failing or skipped tests.
- Write tests alongside the code: unit tests for each module, plus at least one integration test per phase.
- Keep `README.md` accurate at all times: what works today, how to run it, how to run the tests, and a progress checklist that mirrors the milestones.
- Keep `docs/design.md` explaining each major decision in plain language (why this data structure, why this policy). Update it in the same commit as the change it explains.
- Put benchmark scripts in `bench/` and record results in `bench/RESULTS.md` with the date, machine specs and exact command. Only record numbers a script actually printed. Never estimate or invent one.
- The first run adds a GitHub Actions workflow that runs the linter and tests on every push.
- Don't use a library that does the thing the project is about. Each spec lists these under "Build from scratch". Libraries for plumbing like HTTP, CLI parsing, logging and test helpers are fine.
- Assume a CPU-only Linux machine with limited disk. Steps marked **[Run locally]** need more hardware: write the scripts and instructions, test them on a small sample, and stop there.
- Commit messages are short and imperative, like "add log compaction" or "fix election timeout reset".

## How the daily schedule works

`docs/ROADMAP.md` splits the milestones into dated daily steps from 2026-12-14 to 2027-01-08. Each run:

1. Reads `docs/ROADMAP.md`, `git log` and the README checklist.
2. Does the earliest unticked step whose date is today or earlier (catching up if behind).
3. Keeps the whole test suite green, ticks the step in `docs/ROADMAP.md` (and the README checklist when a milestone finishes), and pushes to `main`.

The cloud build machine has limited disk and can't download every dataset (GroupLens refused the connection on 2026-12-14), so steps that need full-size data are written as scripts and tested on small samples or synthetic fixtures; the full runs are for a local machine.
