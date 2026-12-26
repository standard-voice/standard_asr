# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the JSON examples in the server specification."""

from __future__ import annotations

import io
import json
import re
import wave
from pathlib import Path
from typing import Any

import pytest

from standard_asr import ChannelResult, Diagnostic, TranscriptionEvent, Word
from standard_asr.audio.loader import decode_base64_audio
from standard_asr.compliance import check_transcription_result
from standard_asr.contract.capabilities import (
    BatchCapabilities,
    Capabilities,
    DiarizationCapability,
)
from standard_asr.contract.metadata import DeclaredEngineMetadata
from standard_asr.contract.params import WireRuntimeParams
from standard_asr.plugins.discovery import ModelInfo, ModelRegistry, parse_entrypoint_name
from standard_asr.toolchain import server

_SPEC = Path(__file__).resolve().parents[1] / "docs" / "content" / "specification"


def _examples(page: str) -> list[Any]:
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


def test_http_examples_describe_valid_models_audio_and_results() -> None:
    models, metadata, request, response, invalid, unsupported = _examples("server-api.md")
    records = [ModelInfo.model_validate(row) for row in models]
    for record in records:
        assert parse_entrypoint_name(record.key) == (record.engine_id, record.model_name)
    assert request["model"] in {record.key for record in records}
    assert DeclaredEngineMetadata.model_validate(metadata).to_protocol_dict() == metadata
    payload = server.TranscribeJsonRequest.model_validate(request)
    with wave.open(io.BytesIO(decode_base64_audio(payload.audio))) as audio:
        assert (audio.getnchannels(), audio.getsampwidth()) == (1, 2)
        assert audio.getframerate() == 16000
        assert audio.getnframes() == 16
        assert audio.readframes(16) == bytes(32)
    assert server.TranscribeResponse.model_validate(response).model_dump(mode="json") == response
    assert isinstance(invalid["detail"], list)
    assert isinstance(unsupported["detail"], str)


def test_wire_examples_show_every_field_the_server_sends() -> None:
    body, word, channel, partial = _examples("wire-values.md")
    response = server.TranscribeResponse.model_validate(body)
    assert response.model_dump(mode="json") == body
    capabilities = Capabilities(
        batch=BatchCapabilities(diarization=DiarizationCapability(supported=True))
    )
    report = check_transcription_result(response.result, capabilities=capabilities)
    assert report.passed, report.issues
    assert Word.model_validate(word).model_dump(mode="json") == word
    assert ChannelResult.model_validate(channel).model_dump(mode="json") == channel

    # A client that checks finality before type would display this guess as settled.
    steps = _SPEC.parents[1] / "site" / "components" / "caption-steps.json"
    first = json.loads(steps.read_text(encoding="utf-8"))[0]["event"]
    assert TranscriptionEvent.model_validate(first).model_dump(mode="json") == partial
    assert partial["type"] == "partial" and partial["finality"] == "final"


def _documented_endpoints() -> list[tuple[str, str]]:
    page = (_SPEC / "server-api.md").read_text(encoding="utf-8")
    return sorted(re.findall(r"^### [\d.]+ `(GET|POST) (/v1/[^`]+)`", page, re.MULTILINE))


def test_http_endpoint_list_and_validation_response() -> None:
    pytest.importorskip("fastapi")
    from fastapi.routing import APIRoute
    from fastapi.testclient import TestClient

    app = server.create_app(registry=ModelRegistry({}))
    registered: list[tuple[str, str]] = []
    for route in app.routes:
        if isinstance(route, APIRoute):
            assert route.methods
            registered.extend((verb, route.path_format) for verb in route.methods)
    assert _documented_endpoints() == sorted(registered)
    _, _, request, _, invalid, _ = _examples("server-api.md")
    request["options"] = {"provider_params": {}}
    # The request body can pass the first check and still fail the portable options check.
    assert server.TranscribeJsonRequest.model_validate(request).options == request["options"]
    response = TestClient(app).post("/v1/transcribe:json", json=request)
    assert response.status_code == 422
    assert response.json() == invalid


def test_openapi_for_file_uploads() -> None:
    """Check both outcomes described in the HTTP client's OpenAPI notes."""
    pytest.importorskip("fastapi")
    from fastapi import FastAPI, File
    from fastapi.testclient import TestClient
    from pydantic import ConfigDict

    app = server.create_app(registry=ModelRegistry({}))
    try:
        schema = app.openapi()
    except AttributeError as exc:
        # FastAPI 0.133 reads a setting introduced in Pydantic 2.9. Require the
        # same failure on an independent upload route in the minimum-version job.
        assert "val_json_bytes" not in ConfigDict.__annotations__
        assert str(exc) == "Config has no attribute 'val_json_bytes'"
        probe = FastAPI()

        @probe.post("/upload")
        def upload(file: bytes = File(...)) -> int:
            return len(file)

        with pytest.raises(AttributeError, match=f"^{exc}$"):
            probe.openapi()
        client = TestClient(app, raise_server_exceptions=False)
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 500
        assert client.get("/v1/health").status_code == 200
    else:
        assert _documented_endpoints() == sorted(
            (verb.upper(), path) for path, methods in schema["paths"].items() for verb in methods
        )
        assert TestClient(app).get("/openapi.json").json() == schema


def test_portable_options_and_server_limits() -> None:
    page = (_SPEC / "server-api.md").read_text(encoding="utf-8")
    options = page.split("{#portable-options}", 1)[1].split("\n## ", 1)[0]
    names = re.findall(r"^\| `([a-z_]+)` \|", options, re.MULTILINE)
    assert sorted(names) == sorted(WireRuntimeParams.model_fields)

    limits = (_SPEC / "server-safety.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(max_\w+)` \| (\d+) MiB \|", limits, re.MULTILINE)
    assert {name: int(mib) * 1024 * 1024 for name, mib in rows} == {
        "max_body_bytes": server.DEFAULT_MAX_BODY_BYTES,
        "max_ws_frame_bytes": server.DEFAULT_MAX_WS_FRAME_BYTES,
        "max_ws_session_bytes": server.DEFAULT_MAX_WS_SESSION_BYTES,
    }


def test_reference_server_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The example serves the selected registry and limits the whole HTTP request."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import standard_asr

    def discover_models(*, strict: bool) -> ModelRegistry:
        assert strict
        return ModelRegistry({})

    monkeypatch.setattr(standard_asr, "discover_models", discover_models)
    page = _SPEC.parent / "reference" / "server.md"
    source = page.read_text("utf-8")
    code = re.findall(r"```python\n(.*?)```", source, re.DOTALL)[0]
    namespace: dict[str, Any] = {}
    exec(compile(code, str(page), "exec", dont_inherit=True), namespace)
    app = namespace["make_app"]()
    limit = re.search(r"(\d+) MiB", source)
    assert limit
    body_bytes = int(limit[1]) * 1024 * 1024
    with TestClient(app) as client:
        assert client.get("/v1/models").json() == []
        for length, expected in ((body_bytes, 404), (body_bytes + 1, 413)):
            response = client.post(
                "/v1/transcribe:json",
                headers={"Content-Length": str(length)},
                json={"model": "example/english", "audio": "AA=="},
            )
            assert response.status_code == expected
