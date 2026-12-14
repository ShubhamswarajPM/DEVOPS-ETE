# DEVOPS-ETE

A practical DevOps project workspace for containerized applications, Kubernetes deployment, Helm packaging, monitoring, and CI workflows.

## Directory layout

- `cats-vs-dogs/` — Cats vs Dogs application source and related project assets.
- `kubernetes/` — Kubernetes manifests and deployment configuration.
- `helm/` — Helm charts for packaging and configuring deployments.
- `monitoring/` — Monitoring configuration, dashboards, and related resources.
- `.github/workflows/` — GitHub Actions workflow definitions for CI/CD.
- `node-mongodb/` — Node.js and MongoDB application project files.
- `screenshots/` — Screenshots and visual evidence for the practical project.

## Kubernetes and Helm

The `kubernetes/` manifests configure the four-replica Cats vs Dogs Deployment,
its ClusterIP Service, application settings, sample credential Secret, one-time
health-validation Job, and daily model-integrity CronJob. `secret.yaml` contains
sample-only credentials and is excluded from Git; never put real credentials
in manifests.

The `helm/cats-vs-dogs/` chart manages the separate `devops-helm` release.
Application environment settings live in `values.yaml`; the Deployment uses a
ConfigMap checksum annotation so a configuration change rolls out to pods.
Captured command outputs for the practical are stored under
`screenshots/Q1a/` and `screenshots/Q1b/`.

## Cats vs Dogs CI/CD

The GitHub Actions workflow at `.github/workflows/ci-cd.yml` runs Python
application tests and builds and health-checks the Docker image on GitHub-hosted
Ubuntu runners, and verifies that the image also builds for ARM64. The deployment
job then builds the ARM64 image natively on the self-hosted Mac and loads it into
kind. That job uses an isolated Docker configuration, because the runner service
cannot unlock the macOS Keychain. Deployment is restricted to pushes to `main` or a confirmed
manual run from `main`; pull requests never execute on the self-hosted runner.

The deployment job expects a registered self-hosted macOS ARM64 runner with
Docker/Buildx, `kind`, and `kubectl`, plus the existing `kind-devops` cluster
and `devops-ete` Deployment. Configure the GitHub `devops-ete` environment and
its required reviewers in repository settings before enabling deployment.

Run the application tests locally from `cats-vs-dogs/` with:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```
