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
| `ci-main` | `ec2-runner.yml` for pushes to `main`, the merge queue, and scheduled or manual runs on `main` | Branches `main` and `gh-readonly-queue/main/*` only | `GH_SA_TOKEN` |
| `ci-pr` | `ec2-runner.yml` for everything else: pull requests and manual runs on other branches | A maintainer other than the person who started the run must approve | `GH_SA_TOKEN` |
| `wandb-archive` | `wandb-archive.yml` | Branch `main` only | `WANDB_API_KEY`, `OSN_ACCESS_KEY_ID`, `OSN_SECRET_ACCESS_KEY` |
| `pypi-publish` | `release.yml`, through PyPI trusted publishing | Branch `main` and tags `v*` only | None |
| `github-pages` | `pages.yml` | Branch `main` only | None |

`ec2-runner.yml` picks `ci-main` or `ci-pr` itself, so callers don't pass a
token. On a pull request, the GPU and container jobs wait under **Review
deployments** until a maintainer approves. Before approving, read the pull
request's diff, especially any change under `.github/`: approval runs that
branch's code with the runner token and AWS access.

`GH_SA_TOKEN` is a fine-grained personal access token for `m2lines/Samudra` only,
with the **Administration: read and write** repository permission. `ec2-gha`
uses it to create runner registration tokens, and to list and remove runners.
The launch role's trust policy, managed in `Open-Athena/ops`, should accept only
the `repo:m2lines/Samudra:environment:ci-main` and `...:environment:ci-pr`
subjects. Naming an environment that doesn't exist in a workflow creates it
with no rules and no secrets, so a misspelled name fails at the launch step's
credential check.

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
