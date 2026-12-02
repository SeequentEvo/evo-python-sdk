# Dependency management

How this repository keeps dependencies and Dependabot alerts under control. The
setup is deliberately **triage only**: nothing here merges, approves, pushes or
bypasses required reviews/checks.

## Components

| Piece | Purpose |
|---|---|
| `.github/dependabot.yml` | Weekly, grouped *version* updates for `uv` (root workspace and `code-samples`), `pip` (sample `requirements.txt` files) and `github-actions`. Security updates are alert-driven and are not ignored or limited by this file. |
| `.github/workflows/dependabot-triage.yml` | Weekly (Monday) and manual workflow that maintains **one** issue labelled `dependabot-triage`. |
| Repository settings | Dependabot alerts and Dependabot security updates enabled. |

## What the triage workflow does

On each run it reads open Dependabot alerts and open Dependabot PRs, then
creates or updates the single `dependabot-triage` issue with:

- open alerts (severity, package, ecosystem, patched version, age);
- Dependabot PRs older than 7 days, with failing checks, with merge conflicts, or that are major bumps;
- a **Manual intervention needed** section for alerts with no patched version, PRs with failing CI/conflicts, and major bumps.

When nothing is outstanding the issue is commented on and closed; it is reopened
if problems return. Run it manually via *Actions → Dependabot Triage → Run workflow*;
tick `dry_run` to only write the report to the job summary.

The workflow has `contents: read`, `issues: write`, `pull-requests: read`.
It never merges, approves, pushes, or changes PRs.

## Required settings and permissions

1. **Settings → Advanced Security**: enable *Dependency graph*, *Dependabot alerts* and *Dependabot security updates*.
2. **Alerts token.** The built-in `GITHUB_TOKEN` cannot read Dependabot alerts. Create a repository (or org) secret
   `DEPENDABOT_ALERTS_TOKEN` containing a fine-grained PAT or GitHub App token scoped to this repository with
   **Dependabot alerts: Read-only**. Without it the issue still reports PRs and states that alerts could not be read.
3. Branch rulesets stay as they are; Dependabot PRs go through the normal required reviews and checks.
4. Actions in workflows are pinned to commit SHAs (Dependabot keeps them updated).

## Exceptions process

- **Alert does not apply / cannot be fixed:** dismiss it in *Security → Dependabot* with a reason
  (*Fix has started*, *No bandwidth*, *Risk is tolerable*, *Inaccurate*, *Not used*) and a comment explaining why. Dismissed alerts drop off the issue.
- **Unwanted version updates:** add an `ignore:` entry for the dependency in `.github/dependabot.yml` with a comment and Jira ticket.
  Never ignore security updates broadly.
- **Failing or major-bump PRs:** fix manually on the Dependabot branch or a separate PR through normal review; close the PR if superseded.

## Onboarding another repository

1. Copy `.github/workflows/dependabot-triage.yml` and adapt `.github/dependabot.yml` to the repo's manifests
   (find every `pyproject.toml`/`uv.lock`, `requirements*.txt`, `package.json`, `Dockerfile`, workflow/action directory).
2. In the workflow edit only: the `if: github.repository == ...` guard, and the config constants at the top of the script
   (`ISSUE_LABEL`, `ISSUE_TITLE`, `STALE_PR_DAYS`).
3. Ensure the labels used in `dependabot.yml` exist (`dependencies` etc.); the `dependabot-triage` label is auto-created.
4. Enable the settings above and add the `DEPENDABOT_ALERTS_TOKEN` secret.
5. Merge via a normal PR, run the workflow with `dry_run`, then once for real and confirm the issue appears.

## Validation notes (pilot)

- `dependabot.yml` and the workflow parse as valid YAML; actionlint was not available locally.
- The script body was executed in dry-run mode against this repository using `gh` API data: it listed the 10 open alerts and
  found no stale/failing Dependabot PRs. Issue create/update/close paths could only be reviewed, not exercised, without a live run.
