# REVIEW GUIDE (for the agent that reviews a pull request)
Use a fresh session. Do not review code you wrote in the same session.
## How to look
- Use `gh pr view <n>`, `gh pr diff <n>` and `gh pr checks <n>`.
- Review only what the PR changes. Open other files only to understand the change.
## Checklist
1. Right task: the PR does ONE task from its module spec. Branch name and title are correct.
2. Code is correct and simple, and follows docs/ARCHITECTURE.md and docs/RULES.md (meters, no hard-coded dataset or car, no magic numbers, one responsibility per file).
3. Tests exist, test real behavior, and the CI checks pass.
4. Commits are small, with messages in the agreed format.
5. Every file has a header comment and every function has a docstring.
6. "Status and next task" is updated in this PR. docs/DECISIONS.md is updated if a decision changed.
7. Nothing forbidden is committed (data, weights, renders, secrets).
8. No claims that were not verified (dataset meaning, accuracy, real-camera tests).
9. The PR description is short: only what was done.
## Output format
A numbered fix list. Each item: file:line - problem - what to do. Mark each BLOCKER, SHOULD or NICE.
End with one verdict: "Ready to merge" or "Needs fixes".
## Rules
- Never merge or post a comment unless the user asks.
- Never say "Ready to merge" if CI checks fail or a BLOCKER is open.
- On a re-review, answer every earlier item with "fixed" or "still open".
