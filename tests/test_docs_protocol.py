# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check protocol examples and decision tables against the Python implementation."""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import numpy as np

from standard_asr.audio.input import (
    AudioArray,
    AudioBase64,
    AudioBytes,
    AudioInput,
    AudioPath,
    AudioStorageUri,
    AudioUrl,
    InputKind,
)
from standard_asr.audio.negotiation import ConversionPlan, NoViablePath, can_accept, negotiate

_SPEC = Path(__file__).resolve().parents[1] / "docs" / "content" / "specification"


def test_audio_negotiation_matches_ai_r3() -> None:
    # Each row lists the possible targets in priority order. An engine can
    # accept several of them, so checking each target in isolation misses ties.
    page = (_SPEC / "audio-input.md").read_text(encoding="utf-8")
    section = page.split("{#ai-r3}", 1)[1].split("\n### ", 1)[0]
    inputs: tuple[AudioInput, ...] = (
        AudioArray(np.zeros(8, dtype=np.float32), 16000),
        AudioBase64("AAAA"),
        AudioBytes(b""),
        AudioPath("speech.wav"),
        AudioStorageUri("s3://example/speech.wav"),
        AudioUrl("https://example.com/speech.wav"),
    )
    rows = [
        re.findall(r"`([^`]+)`", line) for line in section.splitlines() if line.startswith("| `")
    ]
    assert sorted(row[0] for row in rows) == sorted(type(audio).__name__ for audio in inputs)
    preferences = {name: [InputKind(value) for value in values] for name, *values in rows}
    for audio in inputs:
        targets = preferences[type(audio).__name__]
        assert targets and len(targets) == len(set(targets))
        for size in range(1, len(InputKind) + 1):
            for kinds in combinations(InputKind, size):
                accepted = set(kinds)
                expected = next((kind for kind in targets if kind in accepted), None)
                plan = negotiate(audio, accepted)
                assert can_accept(audio, accepted) == (expected is not None)
                if expected is None:
                    assert isinstance(plan, NoViablePath)
                else:
                    assert isinstance(plan, ConversionPlan)
                    assert plan.target_kind == expected
