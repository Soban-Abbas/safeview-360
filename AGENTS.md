# AGENTS.md — READ THIS FIRST (OpenCode / Claude Code / any coding agent)

Project: **SafeView-360**, a final-year project (FYP). A laptop application that builds a live
360° bird's-eye view from 4 car cameras, detects people/vehicles near the car, raises an alarm,
and helps with parking. The system must work for ANY car and ANY 4 cameras (see docs/ARCHITECTURE.md).

You have no memory between sessions. The files in this repo ARE the memory. Read them.

## Start-of-session protocol (do this every session)

1. If the user has not said who they are, ask ONE question:
   "Who are you (Soban / Huzaifa / Abdullah) and which module are you working on today?"
2. Read, in this order: `docs/RULES.md`, `docs/PROPOSAL-SUMMARY.md`, `docs/DECISIONS.md`,
   `docs/ARCHITECTURE.md`, `docs/TEAM.md`, the module spec in `docs/modules/`, then `docs/PLAN.md`.
2b. Run `git fetch --all` and `gh pr list`. Tell the user which PRs are open, who made them, and which are waiting for review. Do not pick a task that is already IN PROGRESS or has an open PR.
2c. If the task you want depends on an open, unmerged PR, stop. Tell the user: "Please review and merge PR #N first, then I will continue." Do not build on an unmerged branch.
2d. At the end of every session, push your branch. If the task is not finished, open a Draft PR and write in the PR what is done and what is left.
3. In the module spec, open **"Status and next task"**. Pick the first task that is `TODO`
   and whose dependencies are `DONE`. Say in one sentence which task you picked, then start
   (unless the user redirects you).
4. Update main and branch: `git checkout main && git pull && git checkout -b <type>/<task-id>-<short-name>`
   (example: `feature/B2-avm-importer`).
5. Work in SMALL steps. Commit after every step (see `docs/RULES.md`). Many small commits is a goal.
6. Run tests and the linter before every push.
7. In the SAME pull request, update the module's "Status and next task" section
   (mark the task DONE or IN PROGRESS, write the next task and any notes/blockers).
8. If the team made a decision that changes the plan, add a line to `docs/DECISIONS.md` in the same PR.
9. Push the branch and open a pull request with the template. Never merge your own PR.
10. If review comments arrive, read them on the PR (`gh pr view <number> --comments` if the GitHub CLI
    is installed) and fix them with NEW commits on the same branch (no force push).

## Hard rules

- NEVER push to `main`. Every change goes through a pull request.
- ONE task = ONE branch = ONE pull request. Do not mix tasks.
- NEVER commit: datasets, videos, images from the dataset, model weights (`*.pt`), renders,
  passwords, API keys. These are in `.gitignore`. The dataset license is academic use only.
- No dataset-specific code outside `src/safeview360/io/` and `src/safeview360/calibration/importers/`.
- Do not invent numbers about the dataset or the proposal. If something is marked "VERIFY" in the
  docs, verify it with code or ask the user.
- Do not add a feature that is not in `docs/PLAN.md` without asking the user.
- Do not make claims the proposal does not allow (no night/fog guarantee, no centimetre accuracy,
  no real-camera calibration unless it was really tested).

## The owner of the repo is new to Python

The maintainer (Soban) knows JavaScript/Node.js well but not Python. So:
- Write simple, readable code. Avoid clever one-liners.
- Every file starts with a short comment: what this file is for.
- Every function has a docstring: what it does, inputs, outputs, and WHY it exists.
- In the PR description write "Explanation in simple words" and "What to say in the viva"
  (3 to 5 lines each). When a Python idea may be new, compare it with JavaScript/Node.js.
