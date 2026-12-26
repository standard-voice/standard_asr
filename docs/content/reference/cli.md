---
title: CLI and dependency checks
description: Parse command arguments in Python, handle exit codes, and interpret a NumPy compatibility report.
api_module:
  - standard_asr.toolchain.cli
  - standard_asr.toolchain.doctor
---

# CLI and dependency checks

For shell commands, see [use the command line](../tools/command-line.md). For a script that runs several transcriptions, create an [engine](./interface.md) once and reuse it. The functions below let Python programs work with the CLI itself.

## Parse a command without running it

Pass the arguments in order, leaving out the program name. [`build_parser`](#build_parser) gives you the same parser as the command line. [`main`](#main) also runs the command and writes to the process streams.

```python
from standard_asr.toolchain.cli import build_parser

args = build_parser().parse_args(["list", "--json"])
assert args.command == "list"
assert args.json is True
```

If your program must stay alive after invalid arguments, run the command in a subprocess. Both `parse_args` and `main` can raise `SystemExit`. For example, `main(["--help"])` prints help and raises `SystemExit(0)`. Calling `main([])` prints help and returns `0`. See the [command-specific exit codes](../specification/cli.md#exit-codes).

## Read a dependency report

[`diagnose`](#diagnose) checks whether the declared NumPy requirements can hold together. Use `is_clean` for the verdict. If you only check `has_conflict`, a missing `packaging` installation can look like a successful analysis.

```python
from standard_asr.toolchain.doctor import diagnose, format_report

report = diagnose()
if not report.is_clean:
    print(format_report(report))
elif not report.plugins:
    print("No plugins to compare.")
else:
    print("No conflict found in the NumPy requirements.")
```

Read the [scope of the check](../specification/dependencies.md#dep-5) before changing an environment. Two packages can declare compatible version ranges even if no matching wheel exists for this interpreter. To check the packages actually installed, run `python -m pip check` with pip or `uv pip check` with uv.
