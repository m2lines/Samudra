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
Update both `ref` and `action_ref` together when upgrading `ec2-gha`.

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
| `ci-main` | `ec2-runner.yml` for pushes to `main`, scheduled or manual runs on `main`, and the merge-queue relay (`merge-queue-ec2.yml`) | Branch `main` only | `GH_SA_TOKEN` |
| `ci-pr` | `ec2-runner.yml` for everything else, in practice manual runs on other branches | A maintainer must approve; self-approval is allowed | `GH_SA_TOKEN` |
| `wandb-archive` | `wandb-archive.yml` | Branch `main` only | `WANDB_API_KEY`, `OSN_ACCESS_KEY_ID`, `OSN_SECRET_ACCESS_KEY` |
| `pypi-publish` | `release.yml`, through PyPI trusted publishing | Branch `main` and tags `v*` only | None |
| `github-pages` | `pages.yml` | Branch `main` only | None |

`ec2-runner.yml` picks `ci-main` or `ci-pr` itself. Callers still pass
`GH_SA_TOKEN: ${{ secrets.GH_SA_TOKEN }}`: a reusable workflow sees only the
secrets its caller passes, and the launch job's environment supplies the value.
Without the pass, the token is empty.

## GPU tests and the container build in the merge queue

GPU tests and the PhysicsNeMo container build don't run on pull requests. There,
their required checks (`report-gpu-test-status` and
`report-container-test-status`) pass with a note, so the pull request can enter
the merge queue. They run for real in the merge queue, and again on `main`
after merge.

The merge queue runs them through a relay, because its runs can't use `ci-main`
directly. Environments trust branches by name, and anyone with write access can
push a branch named like the queue's (`gh-readonly-queue/main/...`), so `ci-main`
trusts only `main`. Don't add the queue's branches to it. Instead:

1. `merge-queue.yml` runs on each merge-queue commit. It holds no secrets and
   does nothing.
2. Its start triggers `merge-queue-ec2.yml` through `workflow_run`. GitHub
   always runs that workflow from `main`'s code, on `main`, so it can use
   `ci-main`. It proceeds only when GitHub reports the trigger as a
   `merge_group` event, which a pushed branch can't fake.
3. The relay launches EC2 runners, runs `gpu-tests.yml` and
   `physicsnemo-build.yml` on the queued commit, and reports both required
   checks on that commit through the Checks API. A failure removes the pull
   request from the queue.

GitHub reads `merge-queue-ec2.yml` only from `main`, so changes to it take effect
after merge, and a broken relay stalls the queue: nothing reports the two
checks, and entries time out after 60 minutes. To recover, temporarily remove
the two checks from the `main-merging` ruleset, merge the fix, and restore them.

To run them on a branch before queueing, dispatch **Test GPU** or **Container
PhysicsNeMo 26.05** on it from the Actions tab. The run waits under **Review
deployments** on `ci-pr`. Before approving, read the branch's diff, especially
any change under `.github/`: approval runs that branch's code with the runner
token and AWS access. Self-approval is allowed because Samudra has few
maintainers, and an admin's stolen token could lift a self-review block anyway;
the gate exists to stop other collaborators' tokens.

AWS credentials authenticate ECR pulls only. Published Samudra images on GHCR
continue to use the existing GitHub-token login; the NVIDIA PhysicsNeMo base
image is pulled from NGC. Jobs that do not pull ECR images do not need AWS access.

# Fresh-install smoke test

Every other job installs from `uv.lock`. `workflows/fresh-install.yml` instead
installs samudra from PyPI with normal dependency resolution every Monday, after
the nightly publish, and runs `scripts/fresh_install_smoke.py`. That script
imports the package, validates the Colab quickstart config, opens the public 2°
OM4 store and round-trips a Parquet file. A failure means a new upstream release
breaks `pip install samudra` for users. Run it by hand with a version spec from
**Actions → Fresh install → Run workflow**.
