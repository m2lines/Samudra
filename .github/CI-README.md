<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# CI runner authentication

All EC2 launcher jobs use `workflows/ec2-runner.yml`: GPU tests, benchmarks,
and the PhysicsNeMo x86 build, GPU tests, and ARM build/tests. Add future EC2
launchers through this workflow so ECR Public base-image pulls use AWS
credentials instead of the anonymous quota.

The workflow assumes `vars.EC2_LAUNCH_ROLE` through GitHub OIDC and logs Docker
into `public.ecr.aws` before invoking the checked-out `ec2-gha` Docker action.
A remote Docker action would be built during action preparation, before login.
Both the action checkout and its bootstrap scripts use the same pinned revision.
Update both `ref` and `action_ref` together when upgrading `ec2-gha`. The
"Pin ec2-gha's gha_runner dependency" step then needs checking too: it pins
`gha_runner`, which ec2-gha installs from a movable branch, to `GHA_RUNNER_SHA`.
It fails if the new revision changes that dependency line, and can be dropped
once ec2-gha pins `gha_runner` itself.

The launch role needs these permissions in addition to its existing EC2 and
runner permissions:

```json
{
  "Effect": "Allow",
  "Action": [
    "ecr-public:GetAuthorizationToken",
    "sts:GetServiceBearerToken"
  ],
  "Resource": "*"
}
```

The role policy is managed outside this repository. Missing permissions fail the
login step; there is no anonymous fallback. ECR Public authentication always uses
`us-east-1`, independently of the EC2 region. See the AWS documentation for
[registry authentication](https://docs.aws.amazon.com/AmazonECR/latest/public/public-registry-auth.html)
and [token permissions](https://docs.aws.amazon.com/cli/latest/reference/ecr-public/get-login-password.html).

## Environments and secrets

CI secrets live in GitHub environments, not at the repository level. A job can
read an environment's secrets, or get an OIDC token with that environment in its
subject, only if the environment's rules allow the run:

| Environment | Used by | Rules | Secrets |
| --- | --- | --- | --- |
| `ci-main` | `ec2-runner.yml` for pushes to `main`, scheduled or manual runs on `main`, and merge-queue runs | Branches `main` and `gh-readonly-queue/main/*` | `GH_SA_TOKEN` |
| `ci-pr` | `ec2-runner.yml` for everything else, in practice manual runs on other branches | A maintainer must approve; self-approval is allowed | `GH_SA_TOKEN` |
| `wandb-archive` | `wandb-archive.yml` | Branch `main` only | `WANDB_API_KEY`, `OSN_ACCESS_KEY_ID`, `OSN_SECRET_ACCESS_KEY` |
| `pypi-publish` | `release.yml`, through PyPI trusted publishing | Branch `main` and tags `v*` only | None |
| `github-pages` | `pages.yml` | Branch `main` only | None |

`ec2-runner.yml` picks `ci-main` or `ci-pr` itself. Callers still pass
`GH_SA_TOKEN: ${{ secrets.GH_SA_TOKEN }}`: a reusable workflow sees only the
secrets its caller passes, and the launch job's environment supplies the value.
Without the pass, the token is empty.

A job that uses an environment gets an OIDC token whose subject names it:
`repo:m2lines/Samudra:environment:ci-main` or
`repo:m2lines/Samudra:environment:ci-pr`, not `ref:...` or `pull_request`. The
AWS launch role (`EC2_LAUNCH_ROLE`) must trust those subjects.

## Suites that run in the merge queue

GPU tests, the PhysicsNeMo container build and the Python 3.13 CPU tests don't
run on pull requests. There, their required checks (`report-gpu-test-status`,
`report-container-test-status` and `report-python-3-13-status`) pass with a
note, so the pull request can enter the merge queue. They run for real in the
merge queue, and again on `main` after merge. The Python 3.13 tests also run
before each release.

Merge-queue runs use `ci-main` with no approval. Environments trust branches by
name, so this is safe only because nobody but the merge queue can create a
`gh-readonly-queue/...` branch. The `merge-queue-branches` ruleset enforces
that: it restricts creating, updating and deleting those branches, and only the
GitHub Merge Queue app may bypass it. Don't delete that ruleset or add other
bypass actors while `ci-main` trusts `gh-readonly-queue/main/*`; anyone with
write access could then push such a branch and read `ci-main`'s secrets.

A merge-queue run executes the queued pull request's own workflow files, so a
pull request that edits `.github/` runs that code with `ci-main`'s secrets and
AWS access before it merges. Code-owner review is therefore the other half of
the gate (see [Review](#review)). Review changes under `.github/` with that in
mind.

The ruleset needs two patterns, `refs/heads/gh-readonly-queue/**` and
`refs/heads/gh-readonly-queue/**/*`. In rulesets, a trailing `/**` matches only
one level, and queue branches are two levels deep
(`gh-readonly-queue/main/pr-...`). To check coverage, ask the rules API about a
queue-shaped name; it should list `creation`, `update` and `deletion`:

```bash
gh api repos/m2lines/Samudra/rules/branches/gh-readonly-queue/main/pr-1-abc -q '.[].type'
```

To run them on a branch before queueing, dispatch **Test GPU** or **Container
PhysicsNeMo 26.05** on it from the Actions tab. The run waits under **Review
deployments** on `ci-pr`. A container run asks twice: once at the start for
the build runners, and again about 20 minutes later for the GPU test runner,
which waits for the build. A manual container run also publishes the branch's
images to GHCR (`26.05-<sha>` and `26.05-manual-<branch>` tags, plus arm64).
Before approving, read the branch's diff, especially
any change under `.github/`: approval runs that branch's code with the runner
token and AWS access.

AWS credentials authenticate ECR pulls only. Published Samudra images on GHCR
continue to use the existing GitHub-token login; the NVIDIA PhysicsNeMo base
image is pulled from NGC. Jobs that do not pull ECR images do not need AWS access.

## Review

Every pull request needs one approval from a code owner: the `main-permit-prs`
ruleset requires an approval of the last push and code-owner review. Who
counts depends on the files a pull request changes:
- **Ordinary files:** a maintainer (@alxmrs, @jder, @LaureZanna) or fomo-bot.
  `workflows/approve-maintainer-prs.yml` approves, as fomo-bot, any pull
  request that a maintainer opened and last pushed, so maintainers can queue
  their own work. Anyone else's pull request needs a maintainer's review.
- **Sensitive files:** a maintainer other than the author, always. fomo-bot
  doesn't count. These files guard what reverting a commit can't undo: the
  AWS GPU account, cloud accounts, and our HPC accounts. They fall into three
  groups:
  - **CI credentials:** `.github/` (workflows, the W&B archive config, and
    `CODEOWNERS` itself), the container build files, `.dockerignore`, and
    `scripts/package.py`, which builds what Release publishes.
  - **Launchers:** SkyPilot task files and `.sky.yaml`, Slurm batch scripts,
    the Apptainer code-layer build, and the search package's Slurm executor
    and configs. These decide what runs on Torch, Empire AI and cloud
    machines, with the credentials of whoever launches them.
  - **Agent instructions:** `AGENTS.md` (and `CLAUDE.md`, which links to it),
    `data/AGENTS.md`, `.agents/` and `.claude/`. Coding agents follow these
    while working with their user's SSH connections to HPC systems.

The approver workflow runs on `pull_request_target`, so it always uses the
copy on `main`, and it runs no pull request code. It approves only when both
the pull request's author and the account that made the latest push are
maintainers. A push by anyone else dismisses the approval, and the next
approval waits for a maintainer's own push; pushing on top of someone else's
commits counts as accepting them. Its token, a fine-grained token for fomo-bot
with only **Pull requests: Read and write** on this repository, is
`FOMO_BOT_APPROVAL_TOKEN` in the `pr-approver` Environment, which admits only
`main`. Any other fomo-bot credential can approve ordinary files too, so keep
fomo-bot's credentials where only maintainers can use them.

Ordinary code can't reach CI credentials:
- The jobs that hold `GH_SA_TOKEN` and assume the AWS role run only workflow
  steps and ec2-gha at a pinned commit, never Samudra code.
- The W&B archive job checks out only `.github/wandb-archive.yaml`.
- Benchmarks run with a read-only token. A separate job, which runs no
  repository code, pushes their results to `gh-pages`.
- Tests run on EC2 runners whose instance role can only write CloudWatch logs.

Library code under `src/` does run inside every Slurm and SkyPilot job, so
run HPC jobs from commits you have read. Merged changes go out in the weekly
`.devN` pre-release to PyPI, which `pip install samudra` skips unless asked
for pre-releases. Stable releases need a `v*` tag, which the `release-tags`
ruleset lets only its bypass actors create, so review the commits since the
last tag before cutting one.

If you add a step that runs repository code while holding a secret, add that
code to a `CODEOWNERS` line without fomo-bot.

# Fresh-install smoke test

Every other job installs from `uv.lock`. `workflows/fresh-install.yml` instead
installs samudra from PyPI with normal dependency resolution every Monday, after
the nightly publish, and runs `scripts/fresh_install_smoke.py`. That script
imports the package, validates the Colab quickstart config, opens the public 2°
OM4 store and round-trips a Parquet file. A failure means a new upstream release
breaks `pip install samudra` for users. Run it by hand with a version spec from
**Actions → Fresh install → Run workflow**.
