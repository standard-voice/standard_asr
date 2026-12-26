# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check protocol examples and decision tables against the Python implementation."""

from __future__ import annotations

import re
from inspect import signature
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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
from standard_asr.engine import BatchCapabilities, Capabilities, StreamingCapabilities

_SPEC = Path(__file__).resolve().parents[1] / "docs" / "content" / "specification"


def _snippets(page: str) -> list[str]:
    text = (_SPEC / page).read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, re.DOTALL)


def test_config_and_request_examples(capsys: pytest.CaptureFixture[str]) -> None:
    from standard_asr import RuntimeParams

    # Compile the examples as standalone programs so Pydantic can resolve the
    # types in the snippet without this module's future annotations import.
    (code,) = _snippets("init-config.md")
    env: dict[str, Any] = {}
    exec(compile(code, "init-config.md", "exec", dont_inherit=True), env)
    schema = env["Config"].model_json_schema()
    assert "key" in schema["required"]
    assert schema["properties"]["key"]["secret"] is True

    for code in _snippets("runtime-parameters.md"):
        env = {}
        exec(compile(code, "runtime-parameters.md", "exec", dont_inherit=True), env)
        assert isinstance(env["request"], RuntimeParams)
    assert capsys.readouterr().out == "Pass BasicParams to this engine.\n"


def test_capability_and_event_examples() -> None:
    for page in ("capabilities.md", "streaming-events.md", "streaming-segments.md"):
        (code,) = _snippets(page)
        exec(compile(code, page, "exec", dont_inherit=True), {})


def test_start_transcription_signature() -> None:
    from standard_asr import StandardASR
    from standard_asr.engine import EngineBase

    env: dict[str, Any] = {}
    exec(_snippets("streaming.md")[0], env)
    documented = signature(env["start_transcription"])
    assert documented == signature(StandardASR.start_transcription)
    assert documented == signature(EngineBase.start_transcription)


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


def test_standard_requestable_paths_match_the_capability_table() -> None:
    page = (_SPEC / "capabilities.md").read_text(encoding="utf-8")
    section = page.split("{#requestable-paths}", 1)[1].split("\n#### ", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \|", section, re.MULTILINE)
    assert len(rows) == len(set(rows))
    tree = Capabilities(batch=BatchCapabilities(), streaming=StreamingCapabilities())
    requestable = {
        path for path in tree.iter_queryable_paths() if tree.role_at(path) == "requestable"
    }
    assert {f"{mode}.{row}" for row in rows for mode in ("batch", "streaming")} == requestable


def test_portable_parameter_table_matches_the_wire_fields_and_gates() -> None:
    from standard_asr.contract.params import WireRuntimeParams
    from standard_asr.runtime.gating import (
        _GATED_PARAMS,  # pyright: ignore[reportPrivateUsage]
        _SEPARATELY_GATED_REQUESTABLE_SUFFIXES,  # pyright: ignore[reportPrivateUsage]
    )

    page = (_SPEC / "runtime-parameters.md").read_text(encoding="utf-8")
    section = page.split("{#rt-3-1}", 1)[1].split("\n### ", 1)[0]
    option_row = re.compile(r"^\| `([^`]+)` \| [^|]+ \| ([^|]+) \|$", re.MULTILINE)
    rows = option_row.findall(section)
    paths = {name: path.strip("`") for name, path in rows}
    assert len(rows) == len(paths)
    assert paths.keys() == WireRuntimeParams.model_fields.keys()
    for name, suffix in _GATED_PARAMS:
        assert paths[name] == suffix
    assert {paths["candidate_languages"]} == _SEPARATELY_GATED_REQUESTABLE_SUFFIXES
    assert "`" not in paths["on_unsupported"]

    wire = (_SPEC / "server-api.md").read_text(encoding="utf-8")
    table = wire.split("{#portable-options}", 1)[1].split("\n### ", 1)[0]
    wire_paths = dict(option_row.findall(table))
    assert "`" not in wire_paths.pop("on_unsupported")
    assert wire_paths == {name: path for name, path in rows if name != "on_unsupported"}


def test_result_fields_and_examples_match_tr() -> None:
    from standard_asr import TranscriptionResult, finalize_result

    page = (_SPEC / "transcription-result.md").read_text(encoding="utf-8")
    fields = page.split("{#result-fields}", 1)[1].split("\n### ", 1)[0]
    names = re.findall(r"^\| `([a-z_]+)` \|", fields, re.MULTILINE)
    assert len(names) == len(set(names))
    assert set(names) == set(TranscriptionResult.model_fields)
    join_rule = _snippets("transcription-result.md")[0]
    for anchor in ("channel-views", "cue-escaping"):
        section = page.split("{#" + anchor + "}", 1)[1].split("\n##", 1)[0]
        code = re.search(r"```python\n(.*?)```", section, re.DOTALL)
        assert code
        namespace: dict[str, object] = {}
        exec(code.group(1), namespace)
        result = namespace["result"]
        assert isinstance(result, TranscriptionResult)
        assert not finalize_result(result).diagnostics
        assert bool(result.channels) == (anchor == "channel-views")
        for view in [result, *(result.channels or [])]:
            assert eval(join_rule, {"result": view})
            assert not eval(join_rule, {"result": view.model_copy(update={"text": "wrong"})})


def test_streaming_capability_checks_cover_every_diagnostic_code() -> None:
    from standard_asr.runtime.streaming import CAPABILITY_DIAGNOSTIC_CODES

    page = (_SPEC / "streaming.md").read_text(encoding="utf-8")
    section = page.split("{#streaming-violations}", 1)[1].split("\n### ", 1)[0]
    codes = re.findall(r"\| `([a-z_]+)` \|$", section, re.MULTILINE)
    assert len(codes) == len(set(codes))
    assert set(codes) == CAPABILITY_DIAGNOSTIC_CODES


def test_streaming_event_tables_cover_all_types_and_fields() -> None:
    from typing import get_args

    from standard_asr.runtime.streaming import EventType, TranscriptionEvent

    page = (_SPEC / "streaming-events.md").read_text(encoding="utf-8")
    event_types = page.split("{#st-4-1}", 1)[1].split("\n#### ", 1)[0]
    rows = re.findall(r"^\| `([a-z_]+)` \|", event_types, re.MULTILINE)
    assert rows[0] == "type"
    assert set(rows[1:]) == set(get_args(EventType))
    fields = page.split("{#event-fields}", 1)[1].split("\n#### ", 1)[0]
    names = [rows[0]]
    for line in fields.splitlines():
        if line.startswith("| `"):
            names.extend(re.findall(r"`([^`]+)`", line.split("|")[1]))
    assert len(names) == len(set(names))
    assert set(names) == set(TranscriptionEvent.model_fields)


def test_stream_deadlines_match_the_default_session() -> None:
    from standard_asr import StreamDeadlines, TranscriptionSession

    exec(_snippets("streaming-sessions.md")[0], {})
    page = (_SPEC / "streaming-sessions.md").read_text(encoding="utf-8")
    section = page.split("{#stream-deadlines}", 1)[1].split("\n#### ", 1)[0]
    rows = re.findall(r"^\| `([a-z_]+)` \| ([^|]+) \|", section, re.MULTILINE)
    defaults = StreamDeadlines().model_dump()
    assert {name for name, _ in rows} == defaults.keys()
    for name, cell in rows:
        value = defaults[name]
        assert value == signature(TranscriptionSession).parameters[name].default
        if value is None:
            assert cell == "禁用"
        else:
            assert cell == f"{value:g} 秒"
