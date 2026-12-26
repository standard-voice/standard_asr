# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the Python examples from every reference page in an empty working directory."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

_REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "content" / "reference"
_PAGES = sorted(path for path in _REFERENCE.glob("*.md") if "```python" in path.read_text("utf-8"))


@pytest.mark.parametrize("page", _PAGES, ids=lambda path: path.stem)
def test_reference_examples(page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run blocks in reading order with a fresh namespace for each page."""
    monkeypatch.chdir(tmp_path)
    code = re.findall(r"```python\n(.*?)```", page.read_text("utf-8"), re.DOTALL)
    assert code
    namespace: dict[str, Any] = {}
    for block in code:
        exec(compile(block, str(page), "exec", dont_inherit=True), namespace)
