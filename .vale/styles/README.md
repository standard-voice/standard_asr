# Vale styles

To check prose, run `scripts/vale.sh --gate` from the repository root. This directory already contains the rules. The wrapper downloads and verifies the [pinned Vale executable](../../scripts/fetch_vale.py) on first use. To use an existing copy offline, set `VALE` to its path. See [which text Vale can check](../../STYLE.md#enforcement).

## Where to make a change

- [`Google/`](Google/) contains the unmodified [Google v0.7.1 rules](https://github.com/vale-cli/Google/tree/v0.7.1/Google). The repository moved from `errata-ai/Google` to `vale-cli/Google`. Adjust the scope in [`.vale.ini`](../../.vale.ini). Keep [the exceptions in STYLE.md](../../STYLE.md#deltas-from-the-google-guide) in sync.
- [`StandardASR/`](StandardASR/) checks selected [terms](../../TERMINOLOGY.md), spelling, and the ban on emoji and pictographs. [`Spelling.yml`](StandardASR/Spelling.yml) replaces `Vale.Spelling`. Its filters skip identifiers such as `engine_id`, `AudioUrl`, `OSError`, and dotted paths one token at a time. Avoid `TokenIgnores` for this job. Rewriting the text before parsing can expose words inside code spans and move the reported positions.
- [`accept.txt`](config/vocabularies/StandardASR/accept.txt) lists accepted words as case-insensitive regular expressions such as `(?i)diarization`. Keep them sorted. Before adding a word, check which other rules might stop reporting it.

## Update the bundled rules

Keep the upgrade in its own commit. To try `vale sync`, use a temporary directory with its own `.vale.ini`, a separate `StylesPath`, and `Packages = Google`. Confirm which release you received against the upstream tag. Review the diff, including the license, before replacing the vendored copy.

Record the version here, in [NOTICE](../../NOTICE), and in the [baseline appendix](../../STYLE.md#appendix-the-pinned-baseline-rule-by-rule). Update the summaries and check the status of each rule against `.vale.ini`. Run these checks from the repository root.

```bash
uv run pytest --no-cov tests/test_style_baseline.py
scripts/vale.sh --selfcheck
scripts/vale.sh --gate
```

The tests compare rule names and status. Review the wording of each changed rule yourself. The self-check verifies that the wrapper still catches violations in the intended files.

The [MIT license](Google/LICENSE) for the Google rules includes the notice `Copyright (c) 2018 - 2019 Joseph Kato`. The messages and descriptions draw on the [Google developer documentation style guide](https://developers.google.com/style/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
