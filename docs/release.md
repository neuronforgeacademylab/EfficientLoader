# EfficientLoader release runbook

The distribution name and Python import are both `efficientloader`. The current candidate version is `0.4.0`. The wheel contains the Python library. The source archive also contains the tests, documentation, examples, and synthetic benchmark evidence.

## Review the candidate

1. Review [the changelog](../CHANGELOG.md), [the package-index description](pypi.md), and [the environment validation and security review](environments.md).
2. Verify that both distributions carry the [MIT license](../LICENSE) and that package metadata points to [the public GitHub repository](https://github.com/neuronforgeacademylab/EfficientLoader). [PyPA project metadata](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
3. Confirm the name and version on PyPI and TestPyPI. A missing public project page means the name is not currently listed. PyPI still applies name availability and protection rules at registration. [PyPI name rules](https://docs.pypi.org/choosing-your-project-name/)

## Build and verify locally

Use Python 3.11 or newer for these release tools. The library itself supports Python 3.10 or newer. Install the appropriate patched PyTorch CPU or accelerator build for the test environment.

```powershell
python -m pip install build twine
python -m unittest discover -v
python -m build --outdir dist/0.4.0
python tools/check_release.py dist/0.4.0 --tag v0.4.0
python -m twine check --strict dist/0.4.0/efficientloader-0.4.0-py3-none-any.whl dist/0.4.0/efficientloader-0.4.0.tar.gz
```

The default build creates the wheel from the source archive. The release checker verifies the source files and metadata of both artifacts and writes `SHA256SUMS`. Install the wheel into a clean test environment, then use isolated mode to verify the import comes from the installation.

```powershell
python -m pip install ./dist/0.4.0/efficientloader-0.4.0-py3-none-any.whl
python -I -c "from efficientloader import AutoDataLoader; print(list(AutoDataLoader(range(5), batch_size=2, num_workers=0, report=None)))"
```

## Stage and publish using GitHub Actions

1. Commit the reviewed tree to the intended GitHub repository. Create the annotated tag `v0.4.0` on that commit and push it. Protect release tags and limit who can dispatch the release workflow.
2. Create GitHub environments named `testpypi` and `pypi`. Configure a reviewer for the production environment. On each package index, create a pending Trusted Publisher for `efficientloader` using the actual GitHub owner, repository name, workflow filename `release.yml`, and the matching environment name. The configuration is separate on the two services. [Create a pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
3. Dispatch [Package release](../.github/workflows/release.yml) with tag `v0.4.0` and channel `validate`. The workflow builds the tagged revision, checks the archives, and tests the installed wheel on Windows and Linux with Python 3.10 and 3.13. Download the distribution and checksum artifacts for review.
4. Dispatch with channel `testpypi`. After publication, preinstall PyTorch from the correct index and install psutil and setuptools in a clean environment. Then verify the exact version from TestPyPI.

   ```powershell
   python -m pip install "psutil>=5.9" "setuptools>=84.1.0"
   python -m pip install --index-url https://test.pypi.org/simple/ --no-deps efficientloader==0.4.0
   python -I -c "import efficientloader; print(efficientloader.__file__)"
   ```

5. When the source and validation results are approved, dispatch with channel `pypi` and approve the production deployment in GitHub. Each dispatch builds and checks its own artifacts from the tagged source. Only the two publish jobs receive an OIDC token. [PyPA GitHub Actions guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
6. Verify `python -m pip install efficientloader==0.4.0` in a clean environment with the correct PyTorch build already installed. Publish the GitHub release using [the changelog](../CHANGELOG.md) and attach the production workflow's wheel, source archive, and checksum file.

## Manual upload of the exact local archives

Use this route if you want both registries to receive the same previously verified files. Use each index's own API token with Twine or the configured Trusted Publishing mechanism. Keep credentials outside the repository.

```powershell
python -m twine upload --repository testpypi dist/0.4.0/efficientloader-0.4.0-py3-none-any.whl dist/0.4.0/efficientloader-0.4.0.tar.gz
```

After the TestPyPI install check and release approval, repeat with `--repository pypi` and the same two files. PyPI filenames are immutable after upload. If you find a published defect, assess whether to yank that version and publish the correction under a new version. [PyPA upload tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/#uploading-the-distribution-archives) · [PyPI yanking guidance](https://docs.pypi.org/project-management/yanking/)
