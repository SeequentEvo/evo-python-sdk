# Dependency management

How this repository keeps dependencies and Dependabot alerts under control. Nothing here merges,
approves or bypasses required reviews/checks.

## How Dependabot works here

| Feature | Config | Notes |
|---|---|---|
| **Alerts** | Repo settings | GitHub scans `uv.lock`, `pyproject.toml` and requirements files against its advisory database. |
| **Security updates** | Repo settings | Dependabot opens a PR only when it can resolve a compatible patched version. If it cannot (for example an incompatible direct dependency), **no PR is created**. |
| **Version updates** | `.github/dependabot.yml` | Weekly, grouped minor/patch updates for `uv`, `pip` and `github-actions`. |

Alerts notify individual repo admins according to their own notification settings; nothing notifies the team.

## Components

| Piece | Purpose |
|---|---|
| `.github/dependabot.yml` | Weekly, grouped *version* updates. Security updates are driven by alerts and are neither ignored nor limited by this file. |
| `.github/workflows/dependabot-triage.yml` | Weekly (Monday) and manual workflow that runs `.github/scripts/dependabot-triage.js`. |
| `.github/scripts/dependabot-triage.js` | Opens fix PRs for open alerts and maintains the tracking issue. |

## What the triage workflow does

On each run it reads the open Dependabot alerts, then:

1. **Opens a fix PR per uv lockfile** (`uv.lock` and `code-samples/uv.lock`, branches `dependabot-triage/fix-<project>`).
   For each vulnerable package it runs `uv lock --upgrade-package <pkg>==<lowest patched version>`.
   Commits are created through the API so they are verified, and the PR is opened with the App token so CI runs.
2. **Still opens the PR when the fix is not compatible.** If `uv lock` fails, or "succeeds" by dropping or downgrading a
   package, the PR is opened as a **draft** labelled `needs-manual-fix`. It adds the required minimums to
   `[tool.uv] constraint-dependencies` and leaves the lockfile stale, so CI fails and the PR body shows the uv output.
   A person then relaxes or bumps the conflicting dependency.
3. Closes a fix PR and deletes its branch when no alerts remain for that lockfile.
4. Creates or updates **one** issue labelled `dependabot-triage` with: open alerts, fix PRs, Dependabot/fix PRs that are
   older than 7 days, failing, conflicting or major bumps, and a **Manual intervention needed** list.
   When nothing is outstanding the issue is commented on and closed; it reopens if problems return.
5. **Fails the run** (red) when there is anything needing manual intervention, so it is noticed.

Not covered automatically (listed under manual intervention): alerts with no patched version, and alerts in non-uv manifests
such as `requirements.txt` files.

Fix branches are overwritten on each run. Fix a conflict by opening a separate PR and closing the draft.

Run it manually via *Actions → Dependabot Triage → Run workflow*; tick `dry_run` to run `uv` and only write the report to the job summary.

## Required settings and permissions

1. **Settings → Advanced Security**: enable *Dependency graph*, *Dependabot alerts* and *Dependabot security updates*.
2. **GitHub App.** Create an App (or reuse an org App) installed on this repository with
   *Contents: write*, *Pull requests: write*, *Issues: write*, *Dependabot alerts: read* and *Metadata: read*.
   Add the repository secrets `DEPENDABOT_TRIAGE_APP_ID` and `DEPENDABOT_TRIAGE_APP_PRIVATE_KEY`.
   An App token is used instead of `GITHUB_TOKEN` because `GITHUB_TOKEN` cannot read alerts and PRs it opens do not trigger CI.
   If branch rulesets restrict branch creation, allow the App to create `dependabot-triage/*`.
3. Branch rulesets stay as they are; fix PRs go through the normal required reviews and checks.

## Exceptions process

- **Alert does not apply / cannot be fixed:** dismiss it in *Security → Dependabot* with a reason
  (*Fix has started*, *No bandwidth*, *Risk is tolerable*, *Inaccurate*, *Not used*) and a comment explaining why. Dismissed alerts drop off the issue and the fix PR.
- **Unwanted version updates:** add an `ignore:` entry for the dependency in `.github/dependabot.yml` with a comment and Jira ticket.
  Never ignore security updates broadly.
- **Failing or major-bump PRs:** fix manually in a separate PR through normal review; close the original if superseded.

## Onboarding another repository

1. Copy the workflow and script and adapt `.github/dependabot.yml` to the repo's manifests.
2. Edit only the `if: github.repository == ...` guard in the workflow and the config constants (and `PROJECTS`) at the top of the script.
3. Ensure the labels used exist (`dependencies`, `ignore-for-release`); `dependabot-triage` and `needs-manual-fix` are auto-created.
4. Enable the settings above and add the App secrets.
5. Merge via a normal PR, run with `dry_run`, then once for real and confirm the PR/issue appear.

## Validation notes (pilot)

- The script was run in dry-run mode locally with a mocked GitHub API and real `uv`:
  an incompatible patched version produced the `conflict` result (constraint added, lockfile untouched, run marked failed);
  a resolvable version produced `lockfile updated`.
- PR, branch, label and issue API calls could only be reviewed, not exercised, without a live run with the App installed.
- The workflow is not active until merged to the default branch.
