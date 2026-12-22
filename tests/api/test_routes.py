"""Integration tests for OpenAI-compatible API route handlers.

Tests cover all phase 3 requirements:
- PROXY-01: Chat completion proxying (non-streaming)
- PROXY-02: Text completion proxying (non-streaming)
- PROXY-03: Model listing from registry
- PROXY-04: Health endpoint with node count
- PROXY-05: Proxy error responses (timeout, connection error)
- STRM-01: Chat completion streaming via SSE
- STRM-02: Text completion streaming via SSE
- STRM-03: SSE [DONE] termination signal
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from pytest_httpx import HTTPXMock, IteratorStream

from inference_proxy.api.routes import _record_failure_and_trip
from inference_proxy.config.settings import Settings
from inference_proxy.discovery.registry import NodeRegistry
from inference_proxy.models.node import Node, NodeStatus
from inference_proxy.resilience.circuit_breaker import CircuitBreakerRegistry
from inference_proxy.routing.connection_tracker import ConnectionTracker
from inference_proxy.routing.node_selector import NodeSelector


def _make_node(
    node_id: str = "node-1",
    endpoint: str = "10.0.1.100:8000",
    status: NodeStatus = NodeStatus.HEALTHY,
    model: str = "llama-3",
    owner: str = "",
    **extra: object,
) -> Node:
    """Create a test node with sensible defaults."""
    return Node(
        node_id=node_id,
        endpoint=endpoint,
        status=status,
        model=model,
        owner=owner,
        **extra,
    )


def _assert_sse_frames(
    response_body: bytes,
    expected_payloads: list[dict[str, object]],
) -> None:
    """Assert wire framing separately from decoded SSE payloads."""
    assert response_body.endswith(b"\n\n")
    frames = response_body[:-2].split(b"\n\n")
    assert len(frames) == len(expected_payloads) + 1
    assert all(frame.startswith(b"data: ") for frame in frames)
    assert all(b"\n" not in frame for frame in frames)

    data = [frame.removeprefix(b"data: ") for frame in frames]
    assert [json.loads(item) for item in data[:-1]] == expected_payloads
    assert data[-1] == b"[DONE]"


# ---------------------------------------------------------------------------
# PROXY-01: Chat Completion Non-Streaming
# ---------------------------------------------------------------------------


class TestChatCompletionNonStreaming:
    """POST /v1/chat/completions proxies to vLLM and returns JSON."""

    def test_chat_completion_proxies_to_vllm(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Successful chat completion returns the vLLM response verbatim."""
        test_registry.add(_make_node())

        vllm_response = {
            "id": "chatcmpl-abc123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "llama-3",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            },
        }
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            json=vllm_response,
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "chatcmpl-abc123"
        assert data["choices"][0]["message"]["content"] == "Hello!"

    def test_chat_completion_no_nodes_returns_503(
        self,
        client: TestClient,
    ) -> None:
        """Empty registry returns 503 with no_nodes error code."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "no_nodes"


# ---------------------------------------------------------------------------
# PROXY-02: Text Completion Non-Streaming
# ---------------------------------------------------------------------------


class TestTextCompletionNonStreaming:
    """POST /v1/completions proxies to vLLM and returns JSON."""

    def test_text_completion_proxies_to_vllm(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Successful text completion returns the vLLM response verbatim."""
        test_registry.add(_make_node())

        vllm_response = {
            "id": "cmpl-abc123",
            "object": "text_completion",
            "created": 1700000000,
            "model": "llama-3",
            "choices": [
                {
                    "index": 0,
                    "text": "The answer is 42.",
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 6,
                "total_tokens": 11,
            },
        }
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/completions",
            json=vllm_response,
            status_code=200,
        )

        response = client.post(
            "/v1/completions",
            json={
                "model": "llama-3",
                "prompt": "What is the meaning of life?",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "cmpl-abc123"
        assert data["choices"][0]["text"] == "The answer is 42."

    def test_text_completion_no_nodes_returns_503(
        self,
        client: TestClient,
    ) -> None:
        """Empty registry returns 503 with no_nodes error code."""
        response = client.post(
            "/v1/completions",
            json={
                "model": "llama-3",
                "prompt": "Hello",
            },
        )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "no_nodes"


# ---------------------------------------------------------------------------
# STRM-01, STRM-03: Chat Completion Streaming
# ---------------------------------------------------------------------------


class TestChatCompletionStreaming:
    """POST /v1/chat/completions with stream=true returns SSE events."""

    def test_chat_streaming_returns_sse_events(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Streaming chat completion returns SSE data lines from vLLM."""
        test_registry.add(_make_node())

        payloads = [
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Hello"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": " world"},
                        "finish_reason": "stop",
                    }
                ],
            },
        ]
        sse_chunks = [
            b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"
            for payload in payloads
        ]
        sse_chunks.append(b"data: [DONE]\n\n")
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            headers={"content-type": "text/event-stream"},
            stream=IteratorStream(sse_chunks),
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        _assert_sse_frames(response.content, payloads)

    def test_chat_streaming_done_signal(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Streaming chat completion includes the [DONE] termination signal."""
        test_registry.add(_make_node())

        sse_chunks = [
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1234,"model":"llama-3","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            headers={"content-type": "text/event-stream"},
            stream=IteratorStream(sse_chunks),
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert "[DONE]" in response.text

    def test_chat_streaming_no_nodes_returns_503(
        self,
        client: TestClient,
    ) -> None:
        """Streaming with empty registry returns 503."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "no_nodes"


# ---------------------------------------------------------------------------
# STRM-02: Text Completion Streaming
# ---------------------------------------------------------------------------


class TestTextCompletionStreaming:
    """POST /v1/completions with stream=true returns SSE events."""

    def test_text_streaming_returns_sse_events(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Streaming text completion returns SSE data lines from vLLM."""
        test_registry.add(_make_node())

        payloads = [
            {
                "id": "cmpl-1",
                "object": "text_completion.chunk",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "text": "The answer",
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "cmpl-1",
                "object": "text_completion.chunk",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "text": " is 42",
                        "finish_reason": "stop",
                    }
                ],
            },
        ]
        sse_chunks = [
            b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"
            for payload in payloads
        ]
        sse_chunks.append(b"data: [DONE]\n\n")
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/completions",
            headers={"content-type": "text/event-stream"},
            stream=IteratorStream(sse_chunks),
        )

        response = client.post(
            "/v1/completions",
            json={
                "model": "llama-3",
                "prompt": "What is the meaning of life?",
                "stream": True,
            },
        )

        assert response.status_code == 200
        _assert_sse_frames(response.content, payloads)


# ---------------------------------------------------------------------------
# PROXY-03: List Models
# ---------------------------------------------------------------------------


class TestListModels:
    """GET /v1/models returns aggregated model list from registry."""

    def test_list_models_returns_registered_models(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Two nodes with different models return two model entries."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="mistral-7b")
        )

        response = client.get("/v1/models")

        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 2
        model_ids = {m["id"] for m in data["data"]}
        assert model_ids == {"llama-3", "mistral-7b"}
        for model_entry in data["data"]:
            assert model_entry["object"] == "model"
            assert model_entry["owned_by"] == "vllm"

    def test_list_models_empty_registry(
        self,
        client: TestClient,
    ) -> None:
        """Empty registry returns empty model list."""
        response = client.get("/v1/models")

        assert response.status_code == 200
        data = response.json()
        assert data == {"object": "list", "data": []}

    def test_list_models_derives_context_from_vllm_runtime(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """A vLLM node's launch window, capped by the served value, lands on
        the row; the display name hides artifact suffixes (RFE #307)."""
        from datetime import UTC, datetime

        from inference_proxy.models.node import (
            VllmGPUState,
            VllmMemoryEstimate,
            VllmModelSelection,
            VllmRuntimeEffective,
            VllmRuntimeRequest,
            VllmRuntimeState,
            VllmServingVerification,
        )

        def _runtime(max_model_len: int, served: int | None) -> VllmRuntimeState:
            return VllmRuntimeState(
                requested=VllmRuntimeRequest(),
                effective=VllmRuntimeEffective(
                    model="qwen",
                    model_selection=VllmModelSelection.AUTO,
                    model_reason="test",
                    tensor_parallel_size=1,
                    max_model_len=max_model_len,
                    max_num_batched_tokens=8192,
                    gpu_memory_utilization=0.9,
                ),
                estimate=VllmMemoryEstimate(
                    weights_mib=1,
                    weights_per_gpu_mib=1,
                    kv_cache_mib=1,
                    runtime_overhead_mib=1,
                    reserve_mib=1,
                    usable_budget_mib=1,
                    free_per_gpu_mib=1,
                ),
                reason="test",
                gpus=(VllmGPUState(index=0, total_mib=1, used_mib=0, free_mib=1),),
                serving=VllmServingVerification(
                    served_model="qwen",
                    runtime_version="0.26.0",
                    model_max_model_len=served,
                    process_id=1,
                    process_age_seconds=1,
                    task="serve",
                    endpoint="10.0.1.100:8000",
                    latency_ms=1,
                    verified_at=datetime.now(UTC),
                ),
                observed_at=datetime.now(UTC),
            )

        test_registry.add(
            _make_node(
                node_id="node-vllm",
                model="Qwen3-GGUF",
                vllm_runtime=_runtime(131072, 65536),
            )
        )

        data = client.get("/v1/models").json()["data"]

        row = next(m for m in data if m["id"] == "Qwen3-GGUF")
        # serving reported 65536 < launch 131072: the tighter value wins.
        assert row["max_model_len"] == 65536
        assert row["display_name"] == "Qwen3"
        # Every derived metadata field is mirrored under metadata.
        assert row["metadata"] == {"max_model_len": "65536", "display_name": "Qwen3"}

    def test_list_models_takes_min_context_across_nodes(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Two nodes serving one id with different windows advertise the
        smaller one, the value every node honors (RFE #307)."""
        from datetime import UTC, datetime

        from inference_proxy.models.node import (
            LlamaCppCacheType,
            LlamaCppFlashAttention,
            LlamaCppGPUState,
            LlamaCppRuntimeEffective,
            LlamaCppRuntimeRequest,
            LlamaCppRuntimeState,
            LlamaCppSizingMode,
            VllmGPUState,
            VllmMemoryEstimate,
            VllmModelSelection,
            VllmRuntimeEffective,
            VllmRuntimeRequest,
            VllmRuntimeState,
        )

        def _vllm(max_model_len: int) -> VllmRuntimeState:
            return VllmRuntimeState(
                requested=VllmRuntimeRequest(),
                effective=VllmRuntimeEffective(
                    model="hybrid",
                    model_selection=VllmModelSelection.AUTO,
                    model_reason="t",
                    tensor_parallel_size=1,
                    max_model_len=max_model_len,
                    max_num_batched_tokens=8192,
                    gpu_memory_utilization=0.9,
                ),
                estimate=VllmMemoryEstimate(
                    weights_mib=1,
                    weights_per_gpu_mib=1,
                    kv_cache_mib=1,
                    runtime_overhead_mib=1,
                    reserve_mib=1,
                    usable_budget_mib=1,
                    free_per_gpu_mib=1,
                ),
                reason="t",
                gpus=(VllmGPUState(index=0, total_mib=1, used_mib=0, free_mib=1),),
                observed_at=datetime.now(UTC),
            )

        llama = LlamaCppRuntimeState(
            requested=LlamaCppRuntimeRequest(
                sizing=LlamaCppSizingMode.AUTO, fit_target_mib=512
            ),
            effective=LlamaCppRuntimeEffective(
                train_context=32768,
                context_per_slot=32768,
                slot_context_limit=32768,
                slots=1,
                aggregate_context=32768,
                cache_type_k=LlamaCppCacheType.F16,
                cache_type_v=LlamaCppCacheType.F16,
                flash_attn=LlamaCppFlashAttention.ON,
                kv_unified=True,
                gpu_layers=1,
                total_layers=2,
            ),
            gpus=(LlamaCppGPUState(index=0, total_mib=24576, used_mib=1, free_mib=1),),
            observed_at=datetime.now(UTC),
        )
        test_registry.add(
            _make_node(node_id="n1", model="hybrid", llamacpp_runtime=llama)
        )
        test_registry.add(
            _make_node(
                node_id="n2",
                endpoint="10.0.1.101:8000",
                model="hybrid",
                vllm_runtime=_vllm(8192),
            )
        )

        data = client.get("/v1/models").json()["data"]

        row = next(m for m in data if m["id"] == "hybrid")
        assert row["max_model_len"] == 8192  # min(32768, 8192)
        # llama.cpp managed profiles are text-only; the vLLM node's absence
        # of modality data must not erase that.
        assert row["input_modalities"] == ["text"]

    def test_list_models_accumulates_min_across_three_nodes(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """The minimum must accumulate across every node: a third node with
        a larger window may not raise the advertised value (issue review,
        PR #309)."""
        from datetime import UTC, datetime

        from inference_proxy.models.node import (
            VllmGPUState,
            VllmMemoryEstimate,
            VllmModelSelection,
            VllmRuntimeEffective,
            VllmRuntimeRequest,
            VllmRuntimeState,
        )

        def _vllm(node_id: str, max_model_len: int) -> Node:
            effective = VllmRuntimeEffective(
                model="trio",
                model_selection=VllmModelSelection.AUTO,
                model_reason="t",
                tensor_parallel_size=1,
                max_model_len=max_model_len,
                max_num_batched_tokens=8192,
                gpu_memory_utilization=0.9,
            )
            return _make_node(
                node_id=node_id,
                endpoint=f"10.0.1.{node_id[-1]}:8000",
                model="trio",
                vllm_runtime=VllmRuntimeState(
                    requested=VllmRuntimeRequest(),
                    effective=effective,
                    estimate=VllmMemoryEstimate(
                        weights_mib=1,
                        weights_per_gpu_mib=1,
                        kv_cache_mib=1,
                        runtime_overhead_mib=1,
                        reserve_mib=1,
                        usable_budget_mib=1,
                        free_per_gpu_mib=1,
                    ),
                    reason="t",
                    gpus=(VllmGPUState(index=0, total_mib=1, used_mib=0, free_mib=1),),
                    observed_at=datetime.now(UTC),
                ),
            )

        # The minimum is neither the first nor the last registration, so a
        # first-seen-wins or last-seen-wins regression fails this test.
        test_registry.add(_vllm("m1", 32768))
        test_registry.add(_vllm("m2", 8192))
        test_registry.add(_vllm("m3", 16384))

        data = client.get("/v1/models").json()["data"]

        row = next(m for m in data if m["id"] == "trio")
        assert row["max_model_len"] == 8192  # min across all three

    def test_list_models_config_overrides_derived(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """model_metadata configuration wins field-by-field over the
        derived values and fills the gaps the gateway cannot see
        (RFE #307)."""
        from inference_proxy.config.settings import (
            ModelMetadataEntry,
            ModelMetadataSettings,
        )

        test_registry.add(_make_node(node_id="node-meta", model="glm-flash"))

        overrides = test_settings.model_copy(
            deep=True,
            update={
                "model_metadata": ModelMetadataSettings(
                    models={
                        "glm-flash": ModelMetadataEntry(
                            display_name="GLM Flash (edge)",
                            max_model_len=1_048_576,
                            max_output_tokens=65_536,
                            input_modalities=["text", "image"],
                            reasoning=True,
                            supported_reasoning_levels=["low", "max"],
                            default_reasoning_level="max",
                        )
                    }
                )
            },
        )
        from inference_proxy.config.dependencies import get_settings

        app = cast(Any, client.app)
        app.dependency_overrides[get_settings] = lambda: overrides

        data = client.get("/v1/models").json()["data"]

        row = next(m for m in data if m["id"] == "glm-flash")
        assert row["max_model_len"] == 1_048_576
        assert row["max_output_tokens"] == 65_536
        assert row["input_modalities"] == ["text", "image"]
        assert row["reasoning"] is True
        assert row["supported_reasoning_levels"] == ["low", "max"]
        assert row["default_reasoning_level"] == "max"
        assert row["display_name"] == "GLM Flash (edge)"
        assert row["metadata"]["display_name"] == "GLM Flash (edge)"
        # Non-string mirrors are JSON text, not Python repr (PR #309 review).
        assert row["metadata"]["max_model_len"] == "1048576"
        assert row["metadata"]["max_output_tokens"] == "65536"
        assert row["metadata"]["input_modalities"] == '["text", "image"]'
        assert row["metadata"]["reasoning"] == "true"
        assert row["metadata"]["supported_reasoning_levels"] == '["low", "max"]'
        assert row["metadata"]["default_reasoning_level"] == "max"

    def test_list_models_without_runtime_state_stays_lean(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Adopted nodes without runtime telemetry derive only a display
        name; no context window is invented (RFE #307)."""
        test_registry.add(_make_node(node_id="node-bare", model="adopted-srv"))

        data = client.get("/v1/models").json()["data"]

        row = next(m for m in data if m["id"] == "adopted-srv")
        assert set(row) == {
            "id",
            "object",
            "created",
            "owned_by",
            "display_name",
            "metadata",
        }
        assert row["display_name"] == "adopted-srv"

    def test_list_models_prefers_operator_name_over_generic_label(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """An operator-set Node.name wins over the generic label regardless
        of registration order; the first operator label wins among several
        (PR #309 review)."""
        test_registry.add(_make_node(node_id="unnamed", model="GLM-5.3-Flash-EXL3"))
        test_registry.add(
            _make_node(
                node_id="named",
                endpoint="10.0.1.101:8000",
                model="GLM-5.3-Flash-EXL3",
                name="GLM (DGX)",
            )
        )

        row = client.get("/v1/models").json()["data"][0]
        assert row["display_name"] == "GLM (DGX)"
        assert row["metadata"]["display_name"] == "GLM (DGX)"

        test_registry.add(
            _make_node(
                node_id="named-2",
                endpoint="10.0.1.102:8000",
                model="GLM-5.3-Flash-EXL3",
                name="GLM (other)",
            )
        )
        assert client.get("/v1/models").json()["data"][0]["display_name"] == "GLM (DGX)"

    def test_list_models_clamps_profile_llamacpp_context_like_onboarding(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """A profile-launched llama.cpp node advertises the onboarding
        clamp min(profile.context, slot_context_limit), not the wider
        unified-KV aggregate (PR #309 review)."""
        from inference_proxy.models.node import InferenceEngine
        from inference_proxy.placement.catalog import BUILTIN_PROFILES
        from tests.provisioning.test_llamacpp_relaunch import _runtime

        profile = BUILTIN_PROFILES[0]
        request = profile.runtime_request(
            reserve_mib=256,
            draft_artifact_id="a" * 64 if profile.draft else None,
            gpu_class="l4",
        )
        base = _runtime(request)
        runtime = base.model_copy(
            update={
                "effective": base.effective.model_copy(
                    update={"slot_context_limit": profile.context + 255}
                )
            }
        )
        test_registry.add(
            _make_node(
                node_id="profile-host",
                model=profile.target.repo_id,
                engine=InferenceEngine.LLAMA_CPP,
                llamacpp_runtime=runtime,
            )
        )

        row = next(
            m
            for m in client.get("/v1/models").json()["data"]
            if m["id"] == profile.target.repo_id
        )
        assert row["max_model_len"] == profile.context

    def test_list_models_deduplicates(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Two nodes serving the same model produce one model entry."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="llama-3")
        )

        response = client.get("/v1/models")

        assert response.status_code == 200
        data = response.json()
        assert len(data["data"]) == 1
        assert data["data"][0]["id"] == "llama-3"

    def test_list_models_hides_owned_nodes(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Owner-private node models are not listed publicly (contra review)."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))
        test_registry.add(
            _make_node(
                node_id="node-2",
                endpoint="10.0.1.101:8000",
                model="private-model",
                owner="alice@example.com",
            )
        )

        response = client.get("/v1/models")

        assert response.status_code == 200
        assert [m["id"] for m in response.json()["data"]] == ["llama-3"]


# ---------------------------------------------------------------------------
# PROXY-05: Proxy Errors
# ---------------------------------------------------------------------------


class TestProxyErrors:
    """Proxy failures return OpenAI-compatible error responses."""

    def test_upstream_timeout_returns_504(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """An exhausted backend timeout preserves 504 and marks failover."""
        test_registry.add(_make_node())

        httpx_mock.add_exception(
            httpx.ReadTimeout("read timed out"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 504
        data = response.json()
        assert data["error"]["code"] == "failover_exhausted"
        assert response.headers["X-Inference-Proxy-Failover"] == "exhausted"
        assert response.headers["X-Inference-Proxy-Attempts"] == "1"
        assert data["error"]["type"] == "upstream_error"

    def test_upstream_connect_error_returns_502(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """An exhausted connection failure returns 502 and marks failover."""
        test_registry.add(_make_node())

        httpx_mock.add_exception(
            httpx.ConnectError("connection refused"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 502
        data = response.json()
        assert data["error"]["code"] == "failover_exhausted"
        assert response.headers["X-Inference-Proxy-Failover"] == "exhausted"
        assert response.headers["X-Inference-Proxy-Attempts"] == "1"
        assert data["error"]["type"] == "upstream_error"


# ---------------------------------------------------------------------------
# PROXY-04: Health Endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """GET /health returns status and registered node count."""

    def test_health_returns_status_and_nodes(
        self,
        client: TestClient,
    ) -> None:
        """Health endpoint includes status and nodes_registered keys."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "nodes_registered" in data


# ---------------------------------------------------------------------------
# Phase 4: Model-Aware Routing
# ---------------------------------------------------------------------------


class TestLeastConnectionsRouting:
    """Requests route to the node with fewest active connections."""

    def test_routes_to_least_connections_node(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        httpx_mock: HTTPXMock,
    ) -> None:
        """With 2 nodes serving same model, routes to node with fewer connections."""
        test_registry.add(
            _make_node(node_id="node-1", endpoint="10.0.1.100:8000", model="llama-3")
        )
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="llama-3")
        )

        # Increment connections on node-1 so node-2 has fewer
        node_selector.tracker.increment("node-1")

        httpx_mock.add_response(
            url="http://10.0.1.101:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200
        # Verify the request went to node-2 (least connections)
        requests = httpx_mock.get_requests()
        assert len(requests) == 1
        assert "10.0.1.101:8000" in str(requests[0].url)


class TestModelFiltering:
    """Requests route only to nodes serving the requested model."""

    def test_routes_to_matching_model_node(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """With different models, routes to node serving requested model."""
        test_registry.add(
            _make_node(node_id="node-1", endpoint="10.0.1.100:8000", model="llama-3")
        )
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="mistral-7b")
        )

        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200
        requests = httpx_mock.get_requests()
        assert len(requests) == 1
        assert "10.0.1.100:8000" in str(requests[0].url)


class TestModelNotFound:
    """404 returned when no node serves the requested model."""

    def test_model_not_found_returns_404(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Requesting a model no node serves returns 404."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "nonexistent",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert response.status_code == 404
        data = response.json()
        assert data["error"]["code"] == "model_not_found"
        assert data["error"]["type"] == "invalid_request_error"


class TestModelUnavailable:
    """503 returned when model exists but all nodes are draining."""

    def test_model_unavailable_returns_503(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Requesting a model where all nodes are DRAINING returns 503."""
        test_registry.add(
            _make_node(node_id="node-1", model="llama-3", status=NodeStatus.DRAINING)
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "model_unavailable"


class TestNonServingNodesExcludedFromModels:
    """Lifecycle states do not appear in /v1/models responses."""

    @pytest.mark.parametrize(
        "status",
        [
            NodeStatus.DRAINING,
            NodeStatus.RELAUNCHING,
            NodeStatus.RELAUNCH_FAILED,
        ],
    )
    def test_non_serving_nodes_excluded(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        status: NodeStatus,
    ) -> None:
        """Only healthy nodes appear in model listing."""
        test_registry.add(
            _make_node(node_id="node-1", model="llama-3", status=NodeStatus.HEALTHY)
        )
        test_registry.add(
            _make_node(
                node_id="node-2",
                endpoint="10.0.1.101:8000",
                model="mistral-7b",
                status=status,
            )
        )

        response = client.get("/v1/models")

        assert response.status_code == 200
        data = response.json()
        assert len(data["data"]) == 1
        assert data["data"][0]["id"] == "llama-3"


class TestTextCompletionModelRouting:
    """Text completion also uses model-aware routing."""

    def test_text_completion_model_not_found(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Text completion with nonexistent model returns 404."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        response = client.post(
            "/v1/completions",
            json={"model": "nonexistent", "prompt": "Hello"},
        )

        assert response.status_code == 404
        data = response.json()
        assert data["error"]["code"] == "model_not_found"


class TestStreamingModelFiltering:
    """Streaming requests also use model-aware routing."""

    def test_streaming_model_not_found(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
    ) -> None:
        """Streaming with nonexistent model returns 404."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "nonexistent",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 404
        data = response.json()
        assert data["error"]["code"] == "model_not_found"


# ---------------------------------------------------------------------------
# Phase 4: Connection Tracking and Drain Auto-Removal
# ---------------------------------------------------------------------------


class TestConnectionTracking:
    """Connection count returns to 0 after successful non-streaming proxy call."""

    def test_connection_count_returns_to_zero(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        httpx_mock: HTTPXMock,
    ) -> None:
        """After non-streaming proxy call, connection count is 0."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200
        assert node_selector.tracker.get("node-1") == 0


class TestStreamingConnectionTracking:
    """Connection count returns to 0 after successful streaming proxy call."""

    def test_streaming_connection_count_returns_to_zero(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        httpx_mock: HTTPXMock,
    ) -> None:
        """After streaming proxy call, connection count is 0."""
        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        sse_chunks = [
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1234,"model":"llama-3","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            headers={"content-type": "text/event-stream"},
            stream=IteratorStream(sse_chunks),
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        # Consume the response to trigger the generator completion
        _ = response.text
        assert node_selector.tracker.get("node-1") == 0


class TestDrainAutoRemoval:
    """Draining node with 0 connections is auto-removed from registry (D-11, LBAL-02)."""

    def test_drained_request_finalization_discards_open_breaker(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        circuit_breaker_registry: CircuitBreakerRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Finalization removes a drained node and all of its breaker state."""
        # Add a healthy node and a draining node both serving same model
        test_registry.add(
            _make_node(
                node_id="node-1",
                endpoint="10.0.1.100:8000",
                model="llama-3",
                status=NodeStatus.HEALTHY,
            )
        )
        stale_breaker = circuit_breaker_registry.get_or_create("node-2")
        for _ in range(3):
            stale_breaker.record_failure()
        assert stale_breaker.is_open
        test_registry.add(
            _make_node(
                node_id="node-2",
                endpoint="10.0.1.101:8000",
                model="llama-3",
                status=NodeStatus.DRAINING,
            )
        )

        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200
        assert test_registry.get("node-2") is None
        assert circuit_breaker_registry.get("node-2") is None

        test_registry.add(
            _make_node(
                node_id="node-2",
                endpoint="10.0.1.101:8000",
                model="llama-3",
            )
        )
        replacement_breaker = circuit_breaker_registry.get_or_create("node-2")
        assert replacement_breaker is not stale_breaker
        assert not replacement_breaker.is_open


# ---------------------------------------------------------------------------
# Phase 5: Retry with Failover and Circuit Breaker Recording
# ---------------------------------------------------------------------------


class TestNonStreamingRetry:
    """Non-streaming requests retry on a different node when the first fails."""

    def test_retries_on_connect_error(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        httpx_mock: HTTPXMock,
    ) -> None:
        """First node fails with ConnectError, second node succeeds, client sees success."""
        test_registry.add(
            _make_node(node_id="node-1", endpoint="10.0.1.100:8000", model="llama-3")
        )
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="llama-3")
        )
        # Ensure node-1 is selected first (fewer connections)
        node_selector.tracker.increment("node-2")

        httpx_mock.add_exception(
            httpx.ConnectError("connection refused"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )
        httpx_mock.add_response(
            url="http://10.0.1.101:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "chatcmpl-1"

    def test_retries_on_timeout(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        httpx_mock: HTTPXMock,
    ) -> None:
        """First node times out, second node succeeds."""
        test_registry.add(
            _make_node(node_id="node-1", endpoint="10.0.1.100:8000", model="llama-3")
        )
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="llama-3")
        )
        # Ensure node-1 is selected first
        node_selector.tracker.increment("node-2")

        httpx_mock.add_exception(
            httpx.ReadTimeout("read timed out"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )
        httpx_mock.add_response(
            url="http://10.0.1.101:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200

    def test_retries_exhausted_returns_error(
        self,
        client: TestClient,
        test_registry: NodeRegistry,
        httpx_mock: HTTPXMock,
    ) -> None:
        """When all nodes fail, the last error is returned to the client."""
        test_registry.add(
            _make_node(node_id="node-1", endpoint="10.0.1.100:8000", model="llama-3")
        )
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="llama-3")
        )

        httpx_mock.add_exception(
            httpx.ConnectError("connection refused"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )
        httpx_mock.add_exception(
            httpx.ConnectError("connection refused"),
            url="http://10.0.1.101:8000/v1/chat/completions",
        )

        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 502
        data = response.json()
        assert data["error"]["code"] == "failover_exhausted"
        assert response.headers["X-Inference-Proxy-Failover"] == "exhausted"
        assert response.headers["X-Inference-Proxy-Attempts"] == "2"


class TestCircuitBreakerStatusTransition:
    """A stale request snapshot cannot resurrect or undrain a node."""

    def test_request_failure_does_not_resurrect_removed_node(self) -> None:
        registry = NodeRegistry()
        node = _make_node()
        registry.add(node)
        registry.remove(node.node_id)
        selector = NodeSelector(registry, ConnectionTracker())
        cb_registry = CircuitBreakerRegistry(threshold=1)

        _record_failure_and_trip(node, cb_registry, selector)

        assert registry.get(node.node_id) is None

    def test_request_failure_does_not_clobber_draining_node(self) -> None:
        registry = NodeRegistry()
        node = _make_node()
        registry.add(node)
        selector = NodeSelector(registry, ConnectionTracker())
        cb_registry = CircuitBreakerRegistry(threshold=1)
        reservation = selector.select_and_reserve()
        assert reservation is not None
        registry.drain(node.node_id)

        _record_failure_and_trip(node, cb_registry, selector)

        draining = registry.get(node.node_id)
        assert draining is not None
        assert draining.status == NodeStatus.DRAINING

        reservation.release()
        assert registry.get(node.node_id) is None


class TestCircuitBreakerRecording:
    """Circuit breaker records success and failure for proxy calls."""

    def test_records_success_on_successful_proxy(
        self,
        test_registry: NodeRegistry,
        app: object,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Successful proxy call records success on the circuit breaker.

        Pre-seed the breaker to OPEN (3 failures with threshold=3), then
        verify that after a successful proxy call, the breaker closes.
        This proves record_success is being called during proxy success.
        """
        from fastapi import FastAPI

        from inference_proxy.config.dependencies import get_circuit_breaker_registry

        assert isinstance(app, FastAPI)
        cb_registry = CircuitBreakerRegistry(threshold=3)
        app.dependency_overrides[get_circuit_breaker_registry] = lambda: cb_registry

        test_registry.add(_make_node(node_id="node-1", model="llama-3"))
        # Pre-seed 3 failures to trip the breaker open
        breaker = cb_registry.get_or_create("node-1")
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_open is True

        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234,
                "model": "llama-3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
            status_code=200,
        )

        test_client = TestClient(app)
        response = test_client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert response.status_code == 200
        # After successful proxy, breaker should be closed (record_success called)
        assert breaker.is_open is False

    def test_records_failure_on_failed_proxy(
        self,
        test_registry: NodeRegistry,
        app: object,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Failed proxy call records failure on the circuit breaker."""
        from fastapi import FastAPI

        from inference_proxy.config.dependencies import get_circuit_breaker_registry

        assert isinstance(app, FastAPI)
        cb_registry = CircuitBreakerRegistry(threshold=1)
        app.dependency_overrides[get_circuit_breaker_registry] = lambda: cb_registry

        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        httpx_mock.add_exception(
            httpx.ConnectError("connection refused"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )

        test_client = TestClient(app)
        response = test_client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        # With threshold=1 and only 1 node, retries exhausted
        assert response.status_code == 502
        breaker = cb_registry.get_or_create("node-1")
        assert breaker.is_open is True

    def test_circuit_breaker_trip_marks_node_unhealthy(
        self,
        test_registry: NodeRegistry,
        app: object,
        httpx_mock: HTTPXMock,
    ) -> None:
        """When the circuit breaker trips, the node is marked UNHEALTHY in the registry."""
        from fastapi import FastAPI

        from inference_proxy.config.dependencies import get_circuit_breaker_registry

        assert isinstance(app, FastAPI)
        cb_registry = CircuitBreakerRegistry(threshold=1)
        app.dependency_overrides[get_circuit_breaker_registry] = lambda: cb_registry

        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        httpx_mock.add_exception(
            httpx.ConnectError("connection refused"),
            url="http://10.0.1.100:8000/v1/chat/completions",
        )

        test_client = TestClient(app)
        test_client.post(
            "/v1/chat/completions",
            json={"model": "llama-3", "messages": [{"role": "user", "content": "Hi"}]},
        )

        node = test_registry.get("node-1")
        assert node is not None
        assert node.status == NodeStatus.UNHEALTHY


class TestStreamingCircuitBreaker:
    """Streaming requests record in circuit breaker but do not retry mid-stream."""

    def test_streaming_records_failure_no_retry_after_connection(
        self,
        test_registry: NodeRegistry,
        node_selector: NodeSelector,
        app: object,
        httpx_mock: HTTPXMock,
    ) -> None:
        """A failure after upstream 200 records failure without retrying."""
        from fastapi import FastAPI

        from inference_proxy.config.dependencies import get_circuit_breaker_registry

        assert isinstance(app, FastAPI)
        cb_registry = CircuitBreakerRegistry(threshold=1)
        app.dependency_overrides[get_circuit_breaker_registry] = lambda: cb_registry

        test_registry.add(
            _make_node(node_id="node-1", endpoint="10.0.1.100:8000", model="llama-3")
        )
        test_registry.add(
            _make_node(node_id="node-2", endpoint="10.0.1.101:8000", model="llama-3")
        )
        # Ensure node-1 is selected first (fewer connections)
        node_selector.tracker.increment("node-2")

        def broken_stream() -> Iterator[bytes]:
            yield b'data: {"id":"partial"}\n\n'
            raise httpx.ReadError("stream ended early")

        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            headers={"content-type": "text/event-stream"},
            stream=IteratorStream(broken_stream()),
        )

        test_client = TestClient(app)
        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        # Should NOT have retried on node-2; response contains an error
        assert response.status_code == 200  # SSE response is always 200
        body = response.text
        assert '"id":"partial"' in body
        assert "backend_transport_error" in body
        assert "[DONE]" in body

        # Circuit breaker should have recorded the failure
        breaker = cb_registry.get_or_create("node-1")
        assert breaker.is_open is True

        # No request should have been sent to node-2
        requests = httpx_mock.get_requests()
        assert all("10.0.1.101" not in str(r.url) for r in requests)

    def test_streaming_records_success(
        self,
        test_registry: NodeRegistry,
        app: object,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Successful streaming records success on the circuit breaker."""
        from fastapi import FastAPI

        from inference_proxy.config.dependencies import get_circuit_breaker_registry

        assert isinstance(app, FastAPI)
        cb_registry = CircuitBreakerRegistry(threshold=3)
        app.dependency_overrides[get_circuit_breaker_registry] = lambda: cb_registry

        test_registry.add(_make_node(node_id="node-1", model="llama-3"))

        # Pre-seed breaker to OPEN to verify success closes it
        breaker = cb_registry.get_or_create("node-1")
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_open is True

        sse_chunks = [
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1234,"model":"llama-3","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        httpx_mock.add_response(
            url="http://10.0.1.100:8000/v1/chat/completions",
            headers={"content-type": "text/event-stream"},
            stream=IteratorStream(sse_chunks),
        )

        test_client = TestClient(app)
        response = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        _ = response.text  # Consume the response

        # After successful streaming, breaker should be closed (record_success called)
        assert breaker.is_open is False
