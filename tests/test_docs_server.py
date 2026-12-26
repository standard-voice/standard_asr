# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the JSON examples in the server specification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from standard_asr import Diagnostic, TranscriptionEvent
from standard_asr.toolchain import server

_SPEC = Path(__file__).resolve().parents[1] / "docs" / "content" / "specification"


def _examples(page: str) -> list[dict[str, Any]]:
    source = (_SPEC / page).read_text(encoding="utf-8")
    return [json.loads(code) for code in re.findall(r"```json\n(.*?)```", source, re.DOTALL)]


def test_websocket_config_diagnostics_and_error_frames() -> None:
    config, initial, failure, event = _examples("websocket.md")
    assert server.StreamConfigRequest.model_validate(config).model_dump(mode="json") == config
    assert initial["type"] == "diagnostics"
    (diagnostic,) = initial["diagnostics"]
    assert Diagnostic.model_validate(diagnostic).model_dump(mode="json") == diagnostic
    assert failure == {
        "type": "error",
        "code": "stream_input_error",
        "message": "Audio input failed. See server logs for details.",
    }
    assert event == TranscriptionEvent.make_error("session_timeout").model_dump(mode="json")
