# Releasing Standard ASR

Use the [Release workflow](.github/workflows/release.yml) to publish the `standard-asr` core package. If a run stopped, [check what is already public](#when-a-run-fails) before starting another. For a new repository or publisher, complete the [one-time setup](#one-time-setup) first.

## Summary

1. Merge the release pull request last. The commit that sets the version determines the files and notes that ship.
2. Run **Release** from `main`. Review the TestPyPI rehearsal before approving PyPI when the `pypi` environment requires review. Without that protection, the workflow proceeds automatically.
3. Merge the pull request that sets the next development version. Approve its CI runs if GitHub holds them.

Two decisions are hard to undo. Uploading even one file to either index reserves its filename. The first public distribution of a new engine protocol generation freezes its semantics. The repository's TestPyPI rehearsal counts for filenames only.

## Cutting a release

### Step 1 — the release pull request

Choose a [package version](#versioning-policy) and [check the protocol generation](#protocol-generations). This pull request example uses `0.2.0rc1` to illustrate a release candidate. Substitute the version you intend to publish.

1. Set `project.version` in [pyproject.toml](pyproject.toml) to the normalized version, for example `"0.2.0rc1"`.
2. In [CHANGELOG.md](CHANGELOG.md), move the unreleased changes under `## [0.2.0rc1] - YYYY-MM-DD` with the release date. Leave an empty `## [Unreleased]` above it and update the comparison links at the end. Review the text up to the next `## [` heading. These lines become the GitHub Release notes.
3. Run `uv lock` to record the version. Check the version and build in a clean checkout. The last command **clears `dist/`**. Save any files you still need first.

```bash
uv version --short
uv lock --check
uv build --package standard-asr --no-sources --out-dir dist --clear --no-create-gitignore
```

The printed version should match the literal in `pyproject.toml`. Expect one wheel and one source distribution (sdist). To reproduce the workflow's build, use [the uv version at the build requirement's lower bound](#toolchain-choices).

Title the pull request `chore(release): vX.Y.Z`, substituting the full version. Wait for `checks-complete`. Squash the pull request or create a merge commit. That way the version, `uv.lock`, and notes arrive together on the first-parent history of `main`.

CI runs on the last commit of a push. Landing the commits separately can set the version in an earlier commit without a successful check or without the notes. Later changes on `main` go into the next release even while the version still looks the same. See [how to include a late fix](#a-fix-after-the-release-commit).

### Step 2 — run the workflow

In GitHub, open **Actions → Release → Run workflow**. Select `main`. The workflow takes no other input.

Read the `prepare` log when the job starts. Check the release commit and the list of later commits excluded from this build. If the commit is wrong, cancel before upload. Check the state of both indexes if the upload may have started.

When `publish-pypi` waits for review, inspect [the TestPyPI project](https://test.pypi.org/project/standard-asr/). Check the version, README, classifiers, project links, and metadata. Approve the `pypi` deployment only if these match your release. The workflow [checks the files and installs on both indexes](#checks-after-upload).

After PyPI verification, the workflow creates the GitHub tag and release at the release commit. Avoid merging workflow changes until that finishes. Even an action update during the approval wait can require a [manual release command](#github-release).

To repeat the basic CLI check after publication, replace `0.1.1` with the version you released. The refresh option asks uv to revalidate its cached index entry.

```bash
uv run --isolated --no-project --refresh-package standard-asr --with "standard-asr==0.1.1" standard-asr --help
```

### Step 3 — the dev-bump pull request

Open the pull request linked from the run summary. The `dev-bump` job assigns it to the person who started the run. If GitHub holds CI because the workflow token opened the pull request, select **Approve workflows to run** in the merge box. Merge promptly once `checks-complete` passes.

The job checks the current tip of `main`. If the version has already changed, it stops without opening a pull request. Otherwise it uses `release/dev-bump-vX.Y.Z` and commits the next version and `uv.lock` with the subject `chore: bump version to <next>`. It preserves commits already on that branch. A final release such as `0.2.0` leads to `0.2.1.dev0`.

Until the merge, a checkout from `main` can report the released version while including later changes. A dependency constraint cannot distinguish those builds. A new Release run can also resume the same publication. Once `main` declares a development version, the version check blocks publication.

### Pre-releases

Use the same workflow. It marks the GitHub Release as a pre-release. For `0.2.0rc1`, [the version script](scripts/release_version.py) chooses `0.2.0rc2.dev0` next. Alpha and beta numbers advance the same way. The next release pull request can choose another pre-release or the final version.

An exact pin lets someone install a particular pre-release. To include pre-releases in pip's normal selection, use `--pre`. A pre-release on PyPI is public for the [protocol freeze](#protocol-generations).

## When a run fails

Find the last job that succeeded. Check both indexes, the tag, the GitHub Release, and the version on `main`. A failure after the PyPI upload can leave a working public package.

To resume an unchanged build while `main` still declares that version, start **Release** again from `main`. It finds the same release commit. The digest check compares any existing files before the publish jobs skip them. The `pypi` environment can require approval again even if all files are present.

### Prepare

A failure here stops the run before any new upload. Use the log to find the relevant check.

- **Branch or version.** Start from the default branch. For a development version, merge the release pull request first. If the written version fails a check, use the [policy](#versioning-policy) and the normalized spelling printed by uv in a new pull request. Write `0.2.0rc1` instead of `0.2.0-rc1`.
- **No release commit.** Restore `fetch-depth: 0` for a shallow checkout. Otherwise inspect `git log --first-parent -p -- pyproject.toml` and find where the literal version first changed to this value.
- **No successful `checks-complete`.** Wait for CI on the selected commit. A later push may have canceled that run. In that case, rerun the canceled CI workflow from **Actions** first.
- **Missing or empty notes, unexpected wheel contents, or failed local smoke test.** [Correct the release commit](#a-fix-after-the-release-commit). Changing only the tip leaves the build unchanged.
- **Extra files in `dist/`.** Check that the build step still clears the directory and uses `--no-create-gitignore`. Exactly the wheel and sdist belong there.
- **Conflicting state.** Inspect [the index files](#upload-and-verification) or [the tag and release](#github-release) before retrying.

### Upload and verification

A waiting `publish-pypi` job needs the environment review described in [step 2](#step-2--run-the-workflow). For HTTP 403, compare the owner, repository, workflow filename, and environment with the [trusted publisher settings](#one-time-setup) on the failing index.

If an upload stopped partway, a retry can supply the missing file when the existing file matches. If the index still lacks a file or a dependency download failed, check for an outage and retry. The verification jobs already allow time for the index to catch up.

An unexpected filename, a different digest, or a file uploaded without an attestation requires a new version. The workflow cannot attach an attestation by uploading the same file again. If the package itself fails to install or import, ship corrected files under a new version. Yank a broken release on PyPI.

### GitHub Release

If this job fails, the package has passed verification on both indexes. Check `gh release view vX.Y.Z` before retrying a failed create command. A timeout can hide a successful release.

- A conflicting tag, missing tag for an existing release, mismatched notes, or wrong pre-release flag needs investigation. Check the tag against the release commit and compare the notes with the changelog section at that commit. Resolve the discrepancy before retrying. Deleting a published release can permanently lose the tag name.
- A draft can become visible only in the write-enabled job. Inspect it and either publish the correct draft or remove the unwanted draft before retrying.
- If a ruleset blocks tag creation, review [the first-run checks](#7-checks-for-the-first-run-on-this-pipeline).
- If workflow files differ from the default branch and the tag is missing, the workflow token cannot create the tag at that commit. The run may have warned about this in `prepare`. Download `standard-asr-release` and run the printed `gh release create` command as a maintainer from the directory containing `release-notes.md`. Check the target commit first. Then resume the workflow to open the dev-bump pull request.

### Dev-bump

The release is complete at this point. Recover the version change separately.

- If branch or commit creation failed, resume the workflow. If necessary, open the change by hand. Use `uv version <next> --no-sync` with the next version from the log, then `uv lock`.
- A branch with its own commits survives a retry. If it declares the wrong version, correct the version and `uv.lock` on that branch. Recreate the branch only after confirming no work would be lost.
- If GitHub refuses to open the pull request, check [the Actions setting](#6-let-github-actions-open-pull-requests) and retry, or open the comparison link printed in the log.
- If the pull request was closed without merging, reopen it or open another from the same branch. Change an incorrect base to `main`. If GitHub reports a merge while `main` still declares the release version, check the merge target and look for a later version change before retrying.
- If GitHub omitted the assignee, assign yourself and follow [step 3](#step-3--the-dev-bump-pull-request).

### After the dev-bump pull request merges

A new run from the development version cannot resume an older release. If the GitHub Release is missing, get the release commit from the earlier `prepare` log. The workflow retains `standard-asr-release` for 90 days. Extract `release-notes.md` and confirm its contents against the release commit.

The following is a command template. Replace the tag and commit, and append `--prerelease` for an alpha, beta, or release candidate.

```text
gh release create vX.Y.Z --repo standard-voice/standard_asr --target RELEASE_COMMIT_SHA --title vX.Y.Z --notes-file release-notes.md
```

### A fix after the release commit

If any file of this version reached TestPyPI or PyPI, use a new version for the fix. Both indexes retain filenames.

If neither index received a file, you can still choose a new version. To keep the number, merge a pull request that includes the fix, restores the previous development version, and updates `uv.lock`. Then merge the release change again. That creates a new first-parent commit setting the release version, this time with the fix.

## Versioning policy

The package version lives in `project.version` in [pyproject.toml](pyproject.toml). The Git tag adds a leading `v`. Use three numbers, optionally followed by a PEP 440 alpha, beta, or release candidate suffix. Examples include `0.2.0a1`, `0.2.0b1`, and `0.2.0rc1`. The workflow rejects development, post, local, and nonzero epoch versions.

Before 1.0, a minor release may break compatibility. Call out breaking changes in the changelog. Keep patch releases backward compatible. From 1.0 onward, follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Yank a broken release on PyPI and ship a new patch. Never reuse a number for different files after an upload to either index.

### Protocol generations

An engine reports its contract in `properties.protocol_version`. Review [AR.1](docs/content/specification/protocol-version.md) and the [protocol constants](src/standard_asr/contract/protocol_version.py) independently of the package version.

**Before the first public distribution of each `0.MINOR` generation**, check `CURRENT_PROTOCOL_VERSION`. Any distribution that outside consumers can rely on freezes the generation, including a wheel, sdist, or container image. Public alphas, betas, and release candidates count. The project's TestPyPI rehearsal is exempt. A breaking change after that point requires a new minor.

At the first freeze, create the protocol ledger in the AR.1 specification. At each freeze, record the token, date, specification snapshot commit, compatibility classification, new feature minimums, superseded generations, and any temporary aliases with their limits. The package changelog records implementation releases.

**Before 1.0**, rehearse the promotion on a branch. A `1.0.0rcN` package still declares and freezes the newest `0.N` generation. If a change breaks that contract, open another `0.MINOR` for the next candidate. Promote the last frozen contract unchanged for the final release. Keep the stable token out of public distributions until then.

1. Set the current protocol to `1.0.0` and `SUPPORTED_PROTOCOL_MAJOR` to `1`. Keep the features promoted into the baseline in `PROTOCOL_FEATURE_MINIMUMS` and set their minimums to `1.0.0`.
2. Decide how to treat plugins declaring the last frozen `0.N.P`. Follow AR.1 for coordinated upgrades, a temporary alias, or dual support during the candidate period. Normalize an alias before all comparisons. Record the alias decision, the policy for supporting more than one major, and the promotion in the ledger. Revisit support for multiple majors before introducing major 2.
3. Update the [wire declaration](docs/content/specification/server-api.md) in the same release. Add `1.0.x` to `/v1` if the representation stays the same. Otherwise open a new wire version.
4. Point the first-party plugins at the promoted core and run their compliance suites before publishing.

Before protocol 1.1, decide how an older core should represent a newer minor over `/v1`. Options include exposing the common subset, filtering unfamiliar requestable capabilities, or setting a minimum core version. Update the wire declaration with that decision.

## One-time setup

Check the actual account and repository settings. They live outside the workflow file.

### 1. Prerequisites

Use PyPI and TestPyPI accounts with two-factor authentication and administrator access to `standard-voice/standard_asr`. Commit [release.yml](.github/workflows/release.yml) before setting up the publishers.

### 2. Configure the PyPI trusted publisher

Use the project's publishing settings if `standard-asr` exists. For a new project, [add a pending publisher](https://pypi.org/manage/account/publishing/). The first successful upload creates the project. A pending entry alone does not reserve its name.

| Field | Value |
| --- | --- |
| PyPI project name | `standard-asr` |
| Owner | `standard-voice` |
| Repository name | `standard_asr` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

### 3. Configure the TestPyPI trusted publisher

TestPyPI requires its own registration. Use the same fields in the project settings or [TestPyPI pending publishers](https://test.pypi.org/manage/account/publishing/), with `testpypi` as the environment.

### 4. Create the GitHub environments

In **Settings → Environments**, create both environments. Trusted Publishing uses the environment names. Do not store PyPI secrets.

- `testpypi` runs the rehearsal without approval.
- `pypi` requires a reviewer for the first one or two releases on the new pipeline. Enable **Prevent self-review** when a second maintainer can approve. The [release design](docs/internal/feat_plan/release-pipeline-redesign.md) calls for removing the initial review requirement after that trial. Keep the environment itself.

### 5. Protect `main`

Require the aggregate `checks-complete` status on `main`. This is the single required check. The workflow looks for a successful GitHub Actions run with that name on the release commit.

### 6. Let GitHub Actions open pull requests

In **Settings → Actions → General → Workflow permissions**, leave the default at read access. Enable **Allow GitHub Actions to create and approve pull requests** and save. If unavailable, ask an organization owner to enable the same setting for the organization first.

This lets `dev-bump` open its pull request. It also lets workflows with `pull-requests: write` approve pull requests. Review this setting again if `main` starts requiring an approving review, including the permissions of [dependency review](.github/workflows/dependency-review.yml).

### 7. Checks for the first run on this pipeline

Confirm that both publishers name `release.yml` and their respective environments. Check that the `release-tags` ruleset lets the workflow token create a tag, with a bypass if needed. Tag creation happens after PyPI publication.

The [release plan](docs/internal/feat_plan/release-pipeline-redesign.md) leaves immutable releases and the `release-tags` deletion rule off until several clean releases. Maintainers decide when that condition is met.

Inspect the first dev-bump commit for GitHub's **Verified** badge. The workflow uses `createCommitOnBranch`, which GitHub signs when supported. A rule requiring signed commits can block an unsigned one.

## Release architecture

### What publishes

This repository publishes one distribution, `standard-asr`. Each index receives the wheel and sdist with PEP 740 attestations. The GitHub Release carries the notes and GitHub's source archives. The workflow uploads no distribution files there.

### Trust boundaries

Jobs run in the order below. The two publish jobs can request OpenID Connect tokens. They download the checked artifact and pass the distributions to the PyPA publish action using Trusted Publishing. No long-lived PyPI token is required.

| Job | GitHub permissions | Result |
| --- | --- | --- |
| `prepare` | `contents: read`, `checks: read` | Uploads `standard-asr-release` with the wheel, sdist, and notes. |
| `publish-testpypi` | `contents: read`, `id-token: write` | Uploads through `testpypi`. |
| `verify-testpypi` | `contents: read` | Checks the files and installs the rehearsal build. |
| `publish-pypi` | `contents: read`, `id-token: write` | Uploads through `pypi`. |
| `verify-pypi` | `contents: read` | Checks the files and installs the public build. |
| `github-release` | `contents: write` | Creates or confirms the tag and GitHub Release. |
| `dev-bump` | `contents: write`, `pull-requests: write` | Opens or finds the next development version pull request and assigns it. |

### Toolchain choices

The release commit pins the build recipe. The workflow checks it out detached and uses the uv version at the lower bound of `uv-build` in `[build-system].requires`. The upper bound keeps the backend in the chosen minor series. This uv can use its [bundled backend](https://docs.astral.sh/uv/concepts/build-backend/#bundled-build-backend) and also runs the local smoke tests. The workflow's separate `UV_VERSION` supplies uv for reading the version, checking index installs, and updating the development version.

The [build command](#step-1--the-release-pull-request) disables local source overrides with `--no-sources` to exercise publishable metadata. `--no-create-gitignore` keeps `dist/` free of files the digest check would reject.

### Guards

The `prepare` job makes these checks before upload.

1. Compare the full ref with the repository's default branch, normally `refs/heads/main`. A tag called `main` fails.
2. Compare the written version with `uv version --short` and [classify it](scripts/release_version.py).
3. [Find the newest first-parent commit](scripts/release_commit.py) that set this version. Require `checks-complete` on that commit and a nonempty changelog section there.
4. [Compare any tag and release](scripts/release_github.py) with the expected commit, notes, and pre-release flag.
5. Build the two distributions. Within `standard_asr/`, the wheel may contain only Python source, `.pyi` stubs, and `py.typed`. Import both distributions in isolated environments, check their versions and exports, and run `standard-asr --help` from the wheel.
6. [Check the distribution files](scripts/release_index.py). Require exactly the two expected filenames locally. Each index must either lack this version or hold only matching filenames and SHA-256 digests. A matching subset permits resuming an interrupted upload.

### Checks after upload

On each index, verification waits for both digests to match. It also checks that the integrity API returns a nonempty list of attestation bundles for each file. This check establishes the presence of a bundle. It does not verify its signature or publisher identity.

The TestPyPI check gets only `standard-asr` from TestPyPI, using `--no-deps` and `--default-index`. Adding TestPyPI with `--index` would still allow fallback to PyPI. The job reads the installed metadata, installs the core dependencies from PyPI alone, and runs `uv pip check`. That keeps unrelated packages with the same dependency names on TestPyPI out of the environment.

The PyPI check installs the package with its dependencies in isolation. Both jobs import the package, check the installed version, and run `standard-asr --help`.

## Future plugin releases

Give each plugin its own repository, publishing workflow, trusted publishers, PyPI project, changelog, and version history. Run [plugin compliance checks](docs/content/engine-authors/compliance.md) before publishing. Depend on a compatible release of `standard-asr` from PyPI once it provides the required API. Check [the available versions](docs/content/installation.md) before setting a minimum.

## References

- [uv packaging guide](https://docs.astral.sh/uv/guides/package/)
- [uv build backend](https://docs.astral.sh/uv/concepts/build-backend/)
- [uv GitHub Actions guide](https://docs.astral.sh/uv/guides/integration/github/)
- [Python Packaging User Guide, GitHub Actions publishing](https://packaging.python.org/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
- [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
- [PyPA publish action](https://github.com/pypa/gh-action-pypi-publish)
- [PEP 740 attestations](https://peps.python.org/pep-0740/)
- [PyPI JSON API, which gives the digests](https://docs.pypi.org/api/json/)
- [PyPI integrity API, which gives the attestations](https://docs.pypi.org/api/integrity/)
- [GitHub, when the workflow token triggers workflow runs](https://docs.github.com/en/actions/concepts/security/github_token#when-github_token-triggers-workflow-runs)
- [GitHub, listing releases, drafts included](https://docs.github.com/en/rest/releases/releases#list-releases)
- [GitHub, the `createCommitOnBranch` mutation and its commit signing](https://docs.github.com/en/graphql/reference/commits#mutation-createcommitonbranch)
