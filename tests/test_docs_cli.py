# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the CLI command table in sync with the parser."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import cast

from standard_asr.toolchain.cli import build_parser

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "content" / "specification" / "cli.md"


def _commands(parser: argparse.ArgumentParser, prefix: str = "") -> dict[str, set[str]]:
    # Read the parser's actions directly. The help text varies with locale
    # and terminal width. Subcommands map names to child parsers.
    commands: dict[str, set[str]] = {}
    flags: set[str] = set()
    for action in parser._actions:
        raw_choices: object = action.choices
        if isinstance(raw_choices, dict):
            choices = cast("dict[str, argparse.ArgumentParser]", raw_choices)
            for name, child in choices.items():
                commands.update(_commands(child, f"{prefix} {name}".strip()))
        flags.update(action.option_strings)
    if not commands:
        commands[prefix] = flags - {"-h", "--help"}
    return commands


def test_command_table_lists_all_local_flags() -> None:
    page = _PAGE.read_text(encoding="utf-8")
    documented: dict[str, set[str]] = {}
    for line in page.splitlines():
        if not line.startswith("| [`"):
            continue
        label = line.split("`", 2)[1]
        command = re.split(r" [A-Z\[]", label)[0]
        assert command not in documented
        documented[command] = set(re.findall(r"`(--[\w-]+)`", line))
    assert documented == _commands(build_parser())
