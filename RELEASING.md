# Releasing RL Lens

This repository builds the `rl-lens` distribution with the Python import package
`rl_lens`. Preparing a distribution or creating a GitHub repository does not
publish the package or reserve its name on PyPI.

## Validate a release

Use Python that satisfies `requires-python` in `pyproject.toml` and an isolated
environment:

```bash
python -m pip install -e '.[otel,test,release]' pre-commit
pre-commit run --all-files
pytest
python -m build --outdir dist-release
python -m twine check dist-release/*
```

Use a new output directory for each release. Check that the wheel and source
distribution contain the implementation, license, `py.typed`, and
`rl-semantic-conventions.md`. Check the package metadata and ensure no local
credentials or private publishing instructions are included. Install the wheel
in a clean environment and test from outside the checkout, including file export.

## Configure public publishing

Create a PyPI account and enable two-factor authentication. Check that the
`rl-lens` project name is available or that you control the existing project.
A missing project page does not guarantee that a name can be registered.

The release workflow is `.github/workflows/workflow.yaml` and publishes through
PyPI Trusted Publishing. Configure the publisher using owner `jankjn`, repository
`rl-lens`, workflow filename `workflow.yaml`, and environment `pypi`.

To publish, commit the intended `project.version` on `main`, then push a matching
`v<project.version>` tag. The workflow checks that the tag matches the package
version and its commit belongs to `main`, runs pre-commit and tests, builds and
checks both distributions, and verifies the installed wheel's file exporter.
Only then does the publishing job request an OIDC token and upload to PyPI.

The workflow can also be started manually. Select a version tag to publish, or
select a branch to run build validation without publishing. The `pypi`
environment may require approval if configured in repository settings. No PyPI
API token or password is needed by the workflow.

For a manual release outside GitHub Actions, use a PyPI API token stored outside
the repository and explicitly select the public PyPI upload endpoint. Do not
reuse a private index's credentials or assume the default `.pypirc` profile
points to PyPI.

References:

- [Create a project with a Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
- [Publish with a Trusted Publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
- [Use TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)

## Publish and verify

After the release has been reviewed and publishing is authorized:

1. Confirm `project.version`, the release tag, and the intended artifacts agree.
   Published files cannot be overwritten with different content under the same
   filename; use a new version when necessary.
2. Optionally validate the upload and installation process on TestPyPI using its
   separate account and publisher configuration.
3. Upload exactly the validated wheel and source distribution to PyPI.
4. Download from the public index without a package cache, compare artifact
   hashes, and install `rl-lens[otel]` in a fresh environment.
5. Check the installed version and import path, then run a minimal file-export
   smoke test. A successful upload alone does not establish installation success.

Do not commit tokens or repository credentials.

## Consuming from Relax

The SDK is optional in Relax. Install Relax's `tracing` extra or install a
compatible SDK release separately. Until the SDK is available on the configured
package index, install a locally built wheel or an editable checkout.

Install the same SDK release in the driver and every Ray worker. Distributing
Relax's working directory does not distribute this separate repository. Check
each environment with:

```bash
python -c 'import rl_lens; from importlib.metadata import version; print(version("rl-lens"), rl_lens.__file__)'
```

The package release version and semantic-convention version are separate;
packaging changes do not require changing the instrumentation scope version.
