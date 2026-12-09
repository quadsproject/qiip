"""Onboarding flow for normal users: single token, model scope, setup links."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from inference_proxy.auth import store as store_module
from inference_proxy.auth.dependencies import get_auth_plugin
from inference_proxy.auth.store import AuthStore
from inference_proxy.config.dependencies import get_settings
from inference_proxy.config.settings import OAuthSettings, PricingSettings, Settings
from inference_proxy.discovery.registry import NodeRegistry
from inference_proxy.models.node import InferenceEngine, Node, NodeStatus
from inference_proxy.onboarding.harness import HARNESSES, get_harness
from inference_proxy.onboarding.script import render_setup_script
from inference_proxy.placement.catalog import BUILTIN_PROFILES, ModelProfile
from tests.auth.conftest import FakeAuthPlugin
from tests.provisioning.test_llamacpp_relaunch import _runtime

SECRET = "test-session-secret"
MODEL_A = "org/model-a"
MODEL_B = "org/model-b"


def _node(node_id: str, model: str, **extra: object) -> Node:
    return Node(
        node_id=node_id,
        endpoint="10.0.1.100:8000",
        status=NodeStatus.HEALTHY,
        model=model,
        managed=True,
        **extra,
    )


@pytest.fixture
def user_client(
    app: FastAPI,
    auth_store: AuthStore,
    test_registry: NodeRegistry,
    test_settings: Settings,
) -> TestClient:
    """A signed-in normal user with two healthy models on the fleet."""
    test_settings.oauth = OAuthSettings(
        client_id="test-client",
        client_secret=SecretStr("test-secret"),
        redirect_uri="http://testserver/auth/callback",
    )
    test_registry.add(_node("gpu01", MODEL_A))
    test_registry.add(_node("gpu02", MODEL_B))
    app.dependency_overrides[get_auth_plugin] = lambda: FakeAuthPlugin()
    client = TestClient(app)
    response = client.get(
        "/auth/callback?code=code&state=state", follow_redirects=False
    )
    assert response.headers["location"] == "/start"
    return client


@pytest.mark.parametrize("profile", BUILTIN_PROFILES, ids=lambda p: p.profile_id)
def test_model_information_uses_approved_runtime(
    user_client: TestClient, test_registry: NodeRegistry, profile: ModelProfile
) -> None:
    request = profile.runtime_request(
        reserve_mib=256,
        draft_artifact_id="a" * 64 if profile.draft else None,
        gpu_class="l4",
    )
    runtime = _runtime(request)
    test_registry.add(
        _node(
            "profile-host",
            profile.target.repo_id,
            engine=InferenceEngine.LLAMA_CPP,
            llamacpp_runtime=runtime,
        )
    )
    state = user_client.get("/onboarding/state").json()
    assert state["model_details"] == {
        profile.target.repo_id: {
            "context_tokens": profile.context,
            "input_modalities": ["text"],
        }
    }
    assert MODEL_A in state["models"] and MODEL_A not in state["model_details"]

    # A lower observed limit wins over the catalog's configured ceiling.
    lower = runtime.model_copy(
        update={
            "effective": runtime.effective.model_copy(
                update={"slot_context_limit": 8192}
            )
        }
    )
    test_registry.add(
        _node(
            "smaller-host",
            profile.target.repo_id,
            engine=InferenceEngine.LLAMA_CPP,
            llamacpp_runtime=lower,
        )
    )
    assert (
        user_client.get("/onboarding/state").json()["model_details"][
            profile.target.repo_id
        ]["context_tokens"]
        == 8192
    )

    # A custom route sharing the model ID prevents unsupported promises.
    test_registry.add(_node("custom-host", profile.target.repo_id))
    assert (
        profile.target.repo_id
        not in user_client.get("/onboarding/state").json()["model_details"]
    )


def test_model_information_does_not_expose_private_profiles(
    user_client: TestClient, test_registry: NodeRegistry
) -> None:
    profile = BUILTIN_PROFILES[0]
    runtime = _runtime(
        profile.runtime_request(reserve_mib=256, draft_artifact_id=None, gpu_class="l4")
    )
    test_registry.add(
        _node(
            "private-profile",
            profile.target.repo_id,
            engine=InferenceEngine.LLAMA_CPP,
            llamacpp_runtime=runtime,
            owner="someone-else@example.com",
        )
    )
    state = user_client.get("/onboarding/state").json()
    assert profile.target.repo_id not in state["models"]
    assert profile.target.repo_id not in state["model_names"]
    assert state["model_details"] == {}


def _mint(
    client: TestClient, models: list[str], name: str = "my laptop"
) -> dict[str, Any]:
    response = client.post("/onboarding/token", json={"name": name, "models": models})
    assert response.status_code == 201, response.text
    token: dict[str, Any] = response.json()["token"]
    return token


def _link(client: TestClient, harness: str, models: list[str]) -> dict[str, Any]:
    response = client.post(
        "/onboarding/setup-link", json={"harness": harness, "models": models}
    )
    assert response.status_code == 201, response.text
    link: dict[str, Any] = response.json()
    return link


def _legacy_token(store: AuthStore, name: str = "old") -> str:
    """Seed a pre-onboarding (random, unscoped) token; return its raw value."""
    user_id = store.list_users_with_stats()[0].id
    return store.create_token(user_id, name).token


def _script_token(script: str) -> str:
    start = script.index("qiip_")
    end = min(script.index(ch, start) for ch in '"\n' if ch in script[start:])
    return script[start:end]


def _assert_dead_link(client: TestClient, link_id: str) -> None:
    """A dead link serves the explain-and-exit-1 script, never a token."""
    response = client.get(f"/s/{link_id}")
    assert response.status_code == 200
    text = response.text
    assert "qiip_" not in text
    assert "expired" in text
    assert "exit 1" in text


class TestStartPage:
    def test_anonymous_gets_signin(self, app: FastAPI) -> None:
        response = TestClient(app).get("/start")
        assert response.status_code == 200
        assert "Google Auth" in response.text or "Local Admin" in response.text

    def test_local_admin_is_sent_to_dashboard(self, app: FastAPI) -> None:
        client = TestClient(app)
        client.post(
            "/auth/local-admin",
            json={"username": "test-admin", "password": "test-password"},
        )
        response = client.get("/start", follow_redirects=False)
        assert response.status_code == 302
        assert response.headers["location"] == "/dashboard"

    def test_leaderboard_is_linked_from_the_logo(self, user_client: TestClient) -> None:
        page = user_client.get("/start").text

        assert '<a class="ob-logo-link" href="/leaderboard"' in page
        assert '<a class="ob-link" href="/leaderboard"' not in page
        assert ">Leaderboard</a>" not in page

    def test_state_for_new_user(self, user_client: TestClient) -> None:
        assert "start.js" in user_client.get("/start").text
        state = user_client.get("/onboarding/state").json()
        assert state["token"] is None
        assert state["models"] == [MODEL_A, MODEL_B]
        assert state["model_names"] == {
            MODEL_A: MODEL_A.rsplit("/", 1)[-1],
            MODEL_B: MODEL_B.rsplit("/", 1)[-1],
        }
        harnesses = {h["id"]: h for h in state["harnesses"]}
        assert harnesses["opencode"]["available"] is True
        assert harnesses["opencode"]["multi_model"] is True
        assert harnesses["codex"]["multi_model"] is False

    @pytest.mark.parametrize(
        "asset",
        [
            "css/dashboard.css",
            "css/start.css",
            "js/start.js",
            "js/model_info.js",
            "js/clipboard.js",
            "img/qiip.svg",
        ],
    )
    def test_assets_are_content_versioned(
        self, user_client: TestClient, asset: str
    ) -> None:
        import hashlib

        static = Path(__file__).resolve().parents[2] / "inference_proxy" / "static"
        digest = hashlib.sha256((static / asset).read_bytes()).hexdigest()[:12]
        assert f"/static/{asset}?v={digest}" in user_client.get("/start").text

    def test_state_requires_sign_in(self, app: FastAPI) -> None:
        assert TestClient(app).get("/onboarding/state").status_code == 401

    def test_unreachable_models_are_not_offered(
        self, user_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        test_registry.add(_node("gpu03", "org/admin-model", admin_only=True))
        test_registry.add(_node("gpu04", "org/private", owner="bob@example.com"))
        test_registry.add(
            _node("gpu05", "org/draining").model_copy(
                update={"status": NodeStatus.DRAINING}
            )
        )

        assert user_client.get("/onboarding/state").json()["models"] == [
            MODEL_A,
            MODEL_B,
        ]

    def test_offline_token_models_keep_display_names(
        self, user_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        model = "publisher/offline-MTP-GGUF"
        test_registry.add(_node("offline-host", model))
        _mint(user_client, [model])
        test_registry.remove("offline-host")
        state = user_client.get("/onboarding/state").json()
        assert model not in state["models"]
        assert state["model_names"][model] == "offline"
        assert state["token"]["models"] == [model]


class TestSingleToken:
    def test_mint_replaces_every_previous_token(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        legacy = _legacy_token(auth_store)
        first = _mint(user_client, [MODEL_A])
        second = _mint(user_client, [MODEL_B], name="desktop")

        user_id = auth_store.list_users_with_stats()[0].id
        active = [t for t in auth_store.list_tokens(user_id) if not t.revoked]
        assert [t.id for t in active] == [second["id"]]
        assert auth_store.resolve_token(legacy) is None
        assert first["id"] != second["id"]
        state = user_client.get("/onboarding/state").json()
        assert state["token"]["name"] == "desktop"
        assert state["token"]["models"] == [MODEL_B]

    def test_mint_never_returns_the_raw_secret(self, user_client: TestClient) -> None:
        body = user_client.post(
            "/onboarding/token", json={"name": "x", "models": [MODEL_A]}
        ).text
        assert "qiip_" in body  # the display prefix only
        assert len(json.loads(body)["token"]["prefix"]) < 20
        assert '"token":"qiip_' not in body

    @pytest.mark.parametrize(
        ("payload", "status"),
        [
            ({"name": "x", "models": ["org/unknown"]}, 400),
            ({"name": "x", "models": []}, 201),
            ({"name": "   ", "models": [MODEL_A]}, 422),
            ({"name": "", "models": [MODEL_A]}, 422),
        ],
    )
    def test_mint_validation(
        self, user_client: TestClient, payload: dict[str, object], status: int
    ) -> None:
        response = user_client.post("/onboarding/token", json=payload)
        assert response.status_code == status

    def test_edit_models(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        response = user_client.put(
            "/onboarding/token/models", json={"models": [MODEL_A, MODEL_B]}
        )
        assert response.json()["token"]["models"] == [MODEL_A, MODEL_B]
        assert (
            user_client.put(
                "/onboarding/token/models", json={"models": ["org/nope"]}
            ).status_code
            == 400
        )
        assert (
            user_client.put("/onboarding/token/models", json={"models": []}).status_code
            == 422
        )

    def test_edit_keeps_a_scoped_model_that_went_offline(
        self, user_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        _mint(user_client, [MODEL_A, MODEL_B])
        test_registry.remove("gpu02")
        response = user_client.put(
            "/onboarding/token/models", json={"models": [MODEL_A, MODEL_B]}
        )
        assert response.status_code == 200

    def test_edit_without_token_is_404(self, user_client: TestClient) -> None:
        response = user_client.put(
            "/onboarding/token/models", json={"models": [MODEL_A]}
        )
        assert response.status_code == 404


class TestModelScope:
    def test_scoped_token_lists_only_its_models(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        raw = _script_token(
            user_client.get(
                _link(user_client, "pi", [MODEL_A])["url"].replace(
                    "http://testserver", ""
                )
            ).text
        )
        listed = TestClient(user_client.app).get(
            "/v1/models", headers={"Authorization": f"Bearer {raw}"}
        )
        assert [m["id"] for m in listed.json()["data"]] == [MODEL_A]
        anonymous = TestClient(user_client.app).get("/v1/models")
        assert len(anonymous.json()["data"]) == 2

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
    def test_out_of_scope_model_is_refused(
        self, user_client: TestClient, path: str
    ) -> None:
        _mint(user_client, [MODEL_A])
        url = _link(user_client, "pi", [MODEL_A])["url"].replace(
            "http://testserver", ""
        )
        raw = _script_token(user_client.get(url).text)
        body: dict[str, object] = (
            {"messages": [{"role": "user", "content": "hi"}]}
            if "chat" in path
            else {"prompt": "hi"}
        )
        body["model"] = MODEL_B
        response = TestClient(user_client.app).post(
            path, json=body, headers={"Authorization": f"Bearer {raw}"}
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "model_not_permitted"

    def test_unscoped_legacy_token_is_not_restricted(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        legacy = _legacy_token(auth_store)
        listed = TestClient(user_client.app).get(
            "/v1/models", headers={"Authorization": f"Bearer {legacy}"}
        )
        assert len(listed.json()["data"]) == 2


class TestSetupLinks:
    def test_link_serves_a_script_with_a_working_token(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        token = _mint(user_client, [MODEL_A, MODEL_B])
        link = _link(user_client, "opencode", [MODEL_A, MODEL_B])

        # No -f: an expired link must still pipe its explanation into bash.
        assert link["command"] == f"curl -sSL {link['url']} | bash"
        link_id = link["url"].rsplit("/", 1)[1]
        assert len(link_id) == 12
        # Fetched without any session: the link id is the credential.
        response = TestClient(user_client.app).get(f"/s/{link_id}")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        resolved = auth_store.resolve_token(_script_token(response.text))
        assert resolved is not None
        assert resolved.token.id == token["id"]

    def test_link_and_token_are_never_stored_in_the_clear(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        _mint(user_client, [MODEL_A])
        link = _link(user_client, "pi", [MODEL_A])
        link_id = link["url"].rsplit("/", 1)[1]
        raw = _script_token(user_client.get(f"/s/{link_id}").text)
        dump = "\n".join(auth_store._conn.iterdump())
        assert link_id not in dump
        assert raw not in dump

    def test_export_widens_the_token_scope(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        _link(user_client, "pi", [MODEL_B])
        state = user_client.get("/onboarding/state").json()
        assert state["token"]["models"] == [MODEL_A, MODEL_B]

    def test_expired_link_serves_nothing_useful(
        self,
        user_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _mint(user_client, [MODEL_A])
        link_id = _link(user_client, "pi", [MODEL_A])["url"].rsplit("/", 1)[1]
        real_now = store_module._utcnow
        monkeypatch.setattr(
            store_module, "_utcnow", lambda: real_now() + timedelta(minutes=16)
        )
        _assert_dead_link(user_client, link_id)

    def test_replacing_the_token_kills_old_links(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        link_id = _link(user_client, "pi", [MODEL_A])["url"].rsplit("/", 1)[1]
        _mint(user_client, [MODEL_A], name="new")
        _assert_dead_link(user_client, link_id)

    @pytest.mark.parametrize("link_id", ["aaaaaaaaaaaa", "A" * 12, "a" * 40])
    def test_unknown_link_serves_the_failing_script(
        self, app: FastAPI, link_id: str
    ) -> None:
        _assert_dead_link(TestClient(app), link_id)

    def test_dead_link_fails_the_advertised_pipeline(self, app: FastAPI) -> None:
        """A 404 would reach bash as empty stdin and exit 0 with nothing
        configured; the dead-link body must make the pipeline fail loudly."""
        body = TestClient(app).get("/s/aaaaaaaaaaaa").text
        result = subprocess.run(["bash"], input=body, text=True, capture_output=True)
        assert result.returncode == 1
        assert "expired" in result.stderr

    def test_link_id_is_not_logged(
        self, user_client: TestClient, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _mint(user_client, [MODEL_A])
        link_id = _link(user_client, "pi", [MODEL_A])["url"].rsplit("/", 1)[1]
        capsys.readouterr()
        response = user_client.get(f"/s/{link_id}")
        assert response.headers["referrer-policy"] == "no-referrer"
        logged = capsys.readouterr()
        assert "/s/[redacted]" in logged.out + logged.err
        assert link_id not in logged.out + logged.err

    def test_single_model_harness_rejects_two_models(
        self, user_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mint(user_client, [MODEL_A, MODEL_B])
        monkeypatch.setattr(
            "inference_proxy.api.onboarding._served_routes",
            lambda: {"/v1/responses", "/v1/chat/completions"},
        )
        response = user_client.post(
            "/onboarding/setup-link",
            json={"harness": "codex", "models": [MODEL_A, MODEL_B]},
        )
        assert response.status_code == 400
        assert "exactly one model" in response.json()["detail"]

    def test_harness_needing_an_unserved_route_is_refused(
        self, user_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mint(user_client, [MODEL_A])
        monkeypatch.setattr(
            "inference_proxy.api.onboarding._served_routes",
            lambda: {"/v1/chat/completions"},
        )
        for harness in ("claude", "codex", "nope"):
            response = user_client.post(
                "/onboarding/setup-link",
                json={"harness": harness, "models": [MODEL_A]},
            )
            assert response.status_code == 400

    @pytest.mark.parametrize("harness", ["claude", "codex"])
    def test_native_api_tools_are_available_and_exportable(
        self, user_client: TestClient, harness: str
    ) -> None:
        _mint(user_client, [MODEL_A])
        state = user_client.get("/onboarding/state").json()
        tools = {tool["id"]: tool for tool in state["harnesses"]}
        assert tools[harness]["available"] is True
        link = _link(user_client, harness, [MODEL_A])
        response = user_client.get(link["url"])
        assert response.status_code == 200
        assert MODEL_A in response.text

    def test_legacy_token_cannot_be_exported(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        _legacy_token(auth_store)
        state = user_client.get("/onboarding/state").json()
        assert state["token"]["exportable"] is False
        response = user_client.post(
            "/onboarding/setup-link", json={"harness": "pi", "models": [MODEL_A]}
        )
        assert response.status_code == 409

    def test_rotated_session_secret_blocks_export(
        self, tmp_path: Path, auth_store: AuthStore
    ) -> None:
        user = auth_store.upsert_google_user(
            google_sub="s", email="a@example.com", name="A", picture=""
        )
        created = auth_store.create_personal_token(user.id, "x", [MODEL_A], SECRET)
        assert auth_store.reveal_personal_token(created.id, SECRET) == created.token
        assert auth_store.reveal_personal_token(created.id, "rotated") is None


class TestSetupScripts:
    @pytest.mark.parametrize("harness_id", [h.id for h in HARNESSES])
    def test_script_writes_private_config_and_is_rerunnable(
        self, harness_id: str, tmp_path: Path
    ) -> None:
        harness = get_harness(harness_id)
        assert harness is not None
        models = [MODEL_A, MODEL_B] if harness.multi_model else [MODEL_A]
        script = render_setup_script(
            harness, base_url="https://qiip.example", token="qiip_secret", models=models
        )
        env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"]}
        for _ in range(2):
            result = subprocess.run(
                ["bash"], input=script, text=True, env=env, capture_output=True
            )
            assert result.returncode == 0, result.stderr
        target = tmp_path / harness.config_path
        text = target.read_text()
        assert "qiip_secret" in text
        assert MODEL_A in text
        assert "https://qiip.example" in text
        assert target.stat().st_mode & 0o777 == 0o600
        assert text.count("qiip_secret") == 1
        leftovers = [p.name for p in target.parent.iterdir() if ".qiip." in p.name]
        assert leftovers == []

    def test_json_merge_keeps_other_settings(self, tmp_path: Path) -> None:
        harness = get_harness("claude")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        target.write_text('{"permissions": {"allow": ["Bash"]}, "env": {"FOO": "1"}}')
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        subprocess.run(
            ["bash"],
            input=script,
            text=True,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            check=True,
            capture_output=True,
        )
        merged = json.loads(target.read_text())
        assert merged["permissions"] == {"allow": ["Bash"]}
        assert merged["env"]["FOO"] == "1"
        assert merged["env"]["ANTHROPIC_MODEL"] == MODEL_A
        assert (tmp_path / (harness.config_path + ".bak")).exists()

    def test_codex_merge_keeps_user_config_and_replaces_model(
        self, tmp_path: Path
    ) -> None:
        import tomllib

        harness = get_harness("codex")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        target.write_text('model = "old"\napproval_policy = "never"\n\n[tui]\nx = 1\n')
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"]}
        for _ in range(2):
            subprocess.run(
                ["bash"],
                input=script,
                text=True,
                env=env,
                check=True,
                capture_output=True,
            )
        parsed = tomllib.loads(target.read_text())
        assert parsed["model"] == MODEL_A
        assert parsed["model_provider"] == "qiip"
        assert parsed["approval_policy"] == "never"
        assert parsed["tui"] == {"x": 1}
        assert parsed["model_providers"]["qiip"]["base_url"] == "https://q/v1"

    def test_hostile_model_id_cannot_inject_shell(self, tmp_path: Path) -> None:
        harness = get_harness("pi")
        assert harness is not None
        evil = "$(touch pwned)`touch pwned`'; touch pwned; '"
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[evil]
        )
        subprocess.run(
            ["bash"],
            input=script,
            text=True,
            cwd=tmp_path,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            check=True,
            capture_output=True,
        )
        assert not (tmp_path / "pwned").exists()
        written = json.loads((tmp_path / harness.config_path).read_text())
        assert written["providers"]["qiip"]["models"] == [{"id": evil, "name": evil}]

    def test_codex_merge_replaces_a_hand_written_provider_table(
        self, tmp_path: Path
    ) -> None:
        """The README's manual Codex setup must not leave two qiip tables."""
        import tomllib

        harness = get_harness("codex")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        target.write_text(
            'model = "old"\nmodel_provider = "qiip"\n\n'
            '[model_providers.qiip]\nname = "qiip"\n'
            'base_url = "https://old.example/v1"\nenv_key = "QIIP_API_KEY"\n\n'
            '[model_providers.qiip.http_headers]\nX-Old = "1"\n\n'
            '[model_providers.other]\nname = "other"\n'
        )
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        result = subprocess.run(
            ["bash"],
            input=script,
            text=True,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        parsed = tomllib.loads(target.read_text())
        assert parsed["model_providers"]["qiip"]["base_url"] == "https://q/v1"
        assert "http_headers" not in parsed["model_providers"]["qiip"]
        assert parsed["model_providers"]["other"] == {"name": "other"}

    def test_codex_merge_that_cannot_parse_leaves_the_config_unchanged(
        self, tmp_path: Path
    ) -> None:
        harness = get_harness("codex")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        broken = 'approval_policy = "never"\n[tui]\nx = 1\n[tui]\ny = 2\n'
        target.write_text(broken)
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        result = subprocess.run(
            ["bash"],
            input=script,
            text=True,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            capture_output=True,
        )
        assert result.returncode == 1
        assert "left unchanged" in result.stderr
        assert target.read_text() == broken
        leftovers = [p.name for p in target.parent.iterdir() if ".qiip." in p.name]
        assert leftovers == []

    def test_json_merge_refuses_a_config_it_cannot_parse(self, tmp_path: Path) -> None:
        """OpenCode accepts JSONC; replacing it would silently drop settings."""
        harness = get_harness("opencode")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        jsonc = '{\n  // my theme\n  "theme": "dark",\n}\n'
        target.write_text(jsonc)
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        result = subprocess.run(
            ["bash"],
            input=script,
            text=True,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            capture_output=True,
        )
        assert result.returncode == 1
        assert "Kept your other settings" not in result.stdout
        assert "left unchanged" in result.stderr
        assert target.read_text() == jsonc

    def test_json_merge_treats_an_empty_config_as_empty(self, tmp_path: Path) -> None:
        harness = get_harness("claude")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        target.write_text("\n")
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        subprocess.run(
            ["bash"],
            input=script,
            text=True,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            check=True,
            capture_output=True,
        )
        assert json.loads(target.read_text())["env"]["ANTHROPIC_MODEL"] == MODEL_A


class TestReviewRegressions:
    """Findings from the independent reviews of the onboarding flow."""

    @pytest.mark.parametrize("name", ["bypass", "agent-config"])
    def test_normal_user_cannot_mint_on_the_legacy_surface(
        self, user_client: TestClient, auth_store: AuthStore, name: str
    ) -> None:
        token = _mint(user_client, [MODEL_A])
        response = user_client.post("/profile/tokens", json={"name": name})
        assert response.status_code == 403
        user_id = auth_store.list_users_with_stats()[0].id
        active = [t for t in auth_store.list_tokens(user_id) if not t.revoked]
        assert [t.id for t in active] == [token["id"]]

    def test_google_admin_is_kept_out_of_the_flow(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        user_id = auth_store.list_users_with_stats()[0].id
        pinned = auth_store.create_token(user_id, "pinned", ["gpu01"])
        auth_store.set_user_admin(user_id, True)

        page = user_client.get("/start", follow_redirects=False)
        assert page.status_code == 302
        assert page.headers["location"] == "/dashboard"
        for method, path, body in [
            ("GET", "/onboarding/state", None),
            ("POST", "/onboarding/token", {"name": "x", "models": [MODEL_A]}),
            ("PUT", "/onboarding/token/models", {"models": [MODEL_A]}),
            ("POST", "/onboarding/setup-link", {"harness": "pi", "models": [MODEL_A]}),
        ]:
            assert user_client.request(method, path, json=body).status_code == 403
        assert auth_store.resolve_token(pinned.token) is not None

    def test_deleted_user_cookie_gets_signin_not_the_shell(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        auth_store._conn.execute("DELETE FROM users")
        auth_store._conn.commit()
        page = user_client.get("/start")
        assert "start.js" not in page.text

    def test_legacy_token_scope_cannot_be_narrowed(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        raw = _legacy_token(auth_store)
        response = user_client.put(
            "/onboarding/token/models", json={"models": [MODEL_A]}
        )
        assert response.status_code == 409
        resolved = auth_store.resolve_token(raw)
        assert resolved is not None
        assert resolved.token.model_scope is None

    def test_in_scope_model_passes_the_scope_check(
        self, user_client: TestClient
    ) -> None:
        _mint(user_client, [MODEL_A])
        url = _link(user_client, "pi", [MODEL_A])["url"].replace(
            "http://testserver", ""
        )
        raw = _script_token(user_client.get(url).text)
        response = TestClient(user_client.app, raise_server_exceptions=False).post(
            "/v1/chat/completions",
            json={"model": MODEL_A, "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": f"Bearer {raw}"},
        )
        # The fake backend is unreachable; what matters is that it got past scope.
        assert response.status_code != 403

    def test_one_active_personal_token_is_a_database_invariant(
        self, auth_store: AuthStore
    ) -> None:
        import sqlite3

        user = auth_store.upsert_google_user(
            google_sub="s", email="a@example.com", name="A", picture=""
        )
        auth_store.create_personal_token(user.id, "x", [MODEL_A], SECRET)
        with pytest.raises(sqlite3.IntegrityError):
            auth_store._conn.execute(
                "INSERT INTO tokens (user_id, name, token_hash, prefix, created_at,"
                " purpose) VALUES (?, 'dup', 'h', 'p', 'now', 'personal')",
                (user.id,),
            )
        auth_store._conn.rollback()

    def test_pre_onboarding_database_migrates(self, tmp_path: Path) -> None:
        import sqlite3

        path = tmp_path / "legacy.db"
        first = AuthStore(path)
        user = first.upsert_google_user(
            google_sub="s", email="a@example.com", name="A", picture=""
        )
        legacy = first.create_token(user.id, "old")
        first.close()
        conn = sqlite3.connect(path)
        conn.execute("DROP INDEX idx_tokens_user_active_personal")
        conn.execute("DROP TABLE setup_links")
        conn.execute("ALTER TABLE tokens DROP COLUMN model_scope")
        conn.execute("ALTER TABLE tokens DROP COLUMN derive_nonce")
        conn.commit()
        conn.close()

        store = AuthStore(path)
        try:
            assert store.resolve_token(legacy.token) is not None
            created = store.create_personal_token(user.id, "new", [MODEL_A], SECRET)
            assert store.reveal_personal_token(created.id, SECRET) == created.token
            link_id, _ = store.create_setup_link(
                user.id, created.id, "pi", [MODEL_A], 60
            )
            assert store.resolve_setup_link(link_id) is not None
        finally:
            store.close()

    def test_rerun_keeps_the_original_backup(self, tmp_path: Path) -> None:
        harness = get_harness("pi")
        assert harness is not None
        target = tmp_path / harness.config_path
        target.parent.mkdir(parents=True)
        target.write_text('{"mine": true}')
        script = render_setup_script(
            harness, base_url="https://q", token="qiip_t", models=[MODEL_A]
        )
        env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"]}
        for _ in range(2):
            subprocess.run(
                ["bash"],
                input=script,
                text=True,
                env=env,
                check=True,
                capture_output=True,
            )
        backup = tmp_path / (harness.config_path + ".bak")
        assert json.loads(backup.read_text()) == {"mine": True}

    def test_model_named_like_the_heredoc_delimiter_is_not_offered(
        self, user_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        test_registry.add(_node("gpu09", "QIIP_CONFIG_EOF"))
        assert (
            "QIIP_CONFIG_EOF"
            not in user_client.get("/onboarding/state").json()["models"]
        )
        harness = get_harness("pi")
        assert harness is not None
        with pytest.raises(ValueError):
            render_setup_script(
                harness, base_url="https://q", token="t", models=["QIIP_CONFIG_EOF"]
            )


@pytest.mark.parametrize(
    ("redirect_uri", "expected"),
    [
        ("https://qiip.example/auth/callback", "https://qiip.example"),
        (
            "https://qiip.example:8443/auth/callback?param=value",
            "https://qiip.example:8443",
        ),
        ("http://localhost:5000/auth/callback", "http://localhost:5000"),
        ("https://[2001:db8::1]:8443/auth/callback", "https://[2001:db8::1]:8443"),
    ],
)
def test_public_base_url_uses_configured_scheme_host_and_port(
    test_settings: Settings, redirect_uri: str, expected: str
) -> None:
    from inference_proxy.api.onboarding import public_base_url

    test_settings.oauth = OAuthSettings(
        client_id="test-client",
        client_secret=SecretStr("test-secret"),
        redirect_uri=redirect_uri,
    )
    assert public_base_url(test_settings) == expected


def test_trust_listed_users_keep_their_tokens_on_the_profile_page(
    user_client: TestClient, test_settings: Settings
) -> None:
    """Minting on /start revokes every other token, so it is not their page."""
    email = user_client.get("/onboarding/state").json()["user"]["email"]
    me = user_client.get("/auth/me").json()
    assert me["can_create_tokens"] is False
    assert me["full_access"] is False
    assert me["personal_token_available"] is False
    test_settings.auth.admin_only_tokens_full_access.append(email)
    me = user_client.get("/auth/me").json()
    assert me["can_create_tokens"] is True
    assert me["full_access"] is True
    assert me["personal_token_available"] is False

    start = user_client.get("/start", follow_redirects=False)
    assert (start.status_code, start.headers["location"]) == (302, "/profile")
    assert user_client.get("/profile", follow_redirects=False).status_code == 200
    assert user_client.get("/onboarding/state").status_code == 403
    assert (
        user_client.post("/onboarding/token", json={"models": [MODEL_A]}).status_code
        == 403
    )


def test_the_full_access_check_needs_a_signed_in_user(
    app: FastAPI, test_settings: Settings
) -> None:
    from starlette.requests import Request

    from inference_proxy.config.dependencies import session_user_has_full_access

    anonymous = Request({"type": "http", "headers": [], "app": app})
    assert session_user_has_full_access(anonymous, test_settings) is False


def test_setup_link_requires_configured_origin_before_widening_scope(
    user_client: TestClient, test_settings: Settings
) -> None:
    _mint(user_client, [MODEL_A])
    test_settings.oauth = OAuthSettings()
    response = user_client.post(
        "/onboarding/setup-link",
        headers={"host": "attacker.example:5000"},
        json={"harness": "pi", "models": [MODEL_B]},
    )
    assert response.status_code == 503
    assert "oauth.redirect_uri" in response.json()["detail"]
    assert response.headers["cache-control"] == "no-store"
    assert user_client.get("/onboarding/state").json()["token"]["models"] == [MODEL_A]


@pytest.mark.parametrize(
    ("scheme", "headers"),
    [
        ("http", {"host": "attacker.example:5000"}),
        ("https", {"host": "alias.example:9443"}),
        ("https", {"host": "qiip.example:9443"}),
        ("https", {"host": "attacker.example@qiip.example:9443"}),
        (
            "http",
            {
                "host": "qiip.example:5000",
                "forwarded": "host=attacker.example;proto=https",
                "x-forwarded-host": "attacker.example",
                "x-forwarded-proto": "https",
                "x-forwarded-port": "9443",
            },
        ),
    ],
)
def test_setup_url_and_written_config_use_only_the_configured_origin(
    user_client: TestClient,
    test_settings: Settings,
    auth_store: AuthStore,
    tmp_path: Path,
    scheme: str,
    headers: dict[str, str],
) -> None:
    test_settings.oauth = OAuthSettings(
        client_id="test-client",
        client_secret=SecretStr("test-secret"),
        redirect_uri="https://qiip.example:8443/auth/callback",
        allowed_redirect_hosts=["alias.example"],
    )
    token = _mint(user_client, [MODEL_A])
    response = user_client.post(
        f"{scheme}://testserver/onboarding/setup-link",
        headers=headers,
        json={"harness": "claude", "models": [MODEL_A]},
    )
    assert response.status_code == 201, response.text
    link = response.json()
    assert link["url"].startswith("https://qiip.example:8443/s/")
    assert link["command"] == f"curl -sSL {link['url']} | bash"
    link_id = link["url"].rsplit("/", 1)[1]
    script = TestClient(user_client.app).get(
        f"{scheme}://testserver/s/{link_id}", headers=headers
    )
    assert script.status_code == 200
    assert script.headers["cache-control"] == "no-store"
    result = subprocess.run(
        ["bash"],
        input=script.text,
        text=True,
        capture_output=True,
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    config = json.loads((tmp_path / ".claude/settings.json").read_text())
    assert config["env"]["ANTHROPIC_BASE_URL"] == "https://qiip.example:8443"
    resolved = auth_store.resolve_token(config["env"]["ANTHROPIC_AUTH_TOKEN"])
    assert resolved is not None
    assert resolved.token.id == token["id"]
    assert "attacker.example" not in script.text


def test_existing_setup_script_refuses_unconfigured_origin(
    user_client: TestClient, test_settings: Settings, tmp_path: Path
) -> None:
    _mint(user_client, [MODEL_A])
    link = _link(user_client, "claude", [MODEL_A])
    link_id = link["url"].rsplit("/", 1)[1]
    valid_script = user_client.get(f"/s/{link_id}")
    raw = _script_token(valid_script.text)
    test_settings.oauth = OAuthSettings()
    response = TestClient(user_client.app).get(
        f"/s/{link_id}", headers={"host": "attacker.example:5000"}
    )
    assert response.status_code == 503
    assert "oauth.redirect_uri" in response.json()["detail"]
    assert response.headers["cache-control"] == "no-store"
    assert raw not in response.text
    result = subprocess.run(
        ["bash"],
        input=response.text,
        text=True,
        capture_output=True,
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        check=False,
    )
    assert result.returncode != 0
    assert not (tmp_path / ".claude/settings.json").exists()


class TestLeaderboard:
    def test_ranks_non_admins_by_usage_and_excludes_admins(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        me = auth_store.list_users_with_stats()[0]
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob", email="bob@example.com", name="Bob", picture=""
        )
        carol = auth_store.upsert_google_user(
            google_sub="sub-carol", email="carol@example.com", name="Carol", picture=""
        )
        admin = auth_store.upsert_google_user(
            google_sub="sub-admin", email="admin@example.com", name="Admin", picture=""
        )
        auth_store.set_user_admin(admin.id, True)
        bob_token = auth_store.create_token(bob.id, "bob-ci")
        carol_token = auth_store.create_token(carol.id, "carol-ci")
        admin_token = auth_store.create_token(admin.id, "admin-ci")
        auth_store.record_usage(
            user_id=bob.id,
            token_id=bob_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=2000,
        )
        auth_store.record_usage(
            user_id=carol.id,
            token_id=carol_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=1000,
        )
        auth_store.record_usage(
            user_id=admin.id,
            token_id=admin_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=999_000,
        )

        rows = user_client.get("/onboarding/leaderboard").json()

        assert [row["id"] for row in rows] == [bob.id, carol.id, me.id]
        assert "admin@example.com" not in {row["email"] for row in rows}
        assert rows[0]["total_tokens"] == 2000
        assert rows[1]["total_tokens"] == 1000
        assert rows[2]["total_tokens"] == 0
        assert rows[2]["estimated_cost_usd"] == 0.0

        # A non-admin client asking for admins gets the same ranking: the
        # widen flag only honors admin viewers (RFE #271).
        wide = user_client.get("/onboarding/leaderboard?include_admins=1").json()
        assert [row["id"] for row in wide] == [bob.id, carol.id, me.id]
        assert "admin@example.com" not in {row["email"] for row in wide}

    def test_rows_include_estimated_premium_cost(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        me = auth_store.list_users_with_stats()[0]
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob", email="bob@example.com", name="Bob", picture=""
        )
        bob_token = auth_store.create_token(bob.id, "bob-ci")
        auth_store.record_usage(
            user_id=bob.id,
            token_id=bob_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            total_tokens=1_500_000,
        )

        rows = user_client.get("/onboarding/leaderboard").json()

        by_id = {row["id"]: row for row in rows}
        assert by_id[bob.id]["estimated_cost_usd"] == pytest.approx(7.0)
        assert by_id[me.id]["estimated_cost_usd"] == 0.0

    def test_rows_use_configured_pricing(
        self,
        app: FastAPI,
        user_client: TestClient,
        auth_store: AuthStore,
        test_settings: Settings,
    ) -> None:
        configured = test_settings.model_copy(
            update={
                "pricing": PricingSettings(
                    input_rate_per_mtok=8.5,
                    output_rate_per_mtok=42.0,
                    model_label="gpt-neo-test",
                )
            }
        )
        app.dependency_overrides[get_settings] = lambda: configured
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob", email="bob@example.com", name="Bob", picture=""
        )
        bob_token = auth_store.create_token(bob.id, "bob-ci")
        auth_store.record_usage(
            user_id=bob.id,
            token_id=bob_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            total_tokens=1_500_000,
        )

        rows = user_client.get("/onboarding/leaderboard").json()
        by_id = {row["id"]: row for row in rows}
        assert by_id[bob.id]["estimated_cost_usd"] == pytest.approx(29.5)
        assert (
            "Est. premium cost @ gpt-neo-test" in user_client.get("/leaderboard").text
        )

    def test_page_renders_for_signed_in_user(self, user_client: TestClient) -> None:
        html = user_client.get("/leaderboard").text
        assert "clipboard.js" in html
        assert "leaderboard.js" in html
        assert "Usage leaderboard" in html
        assert 'id="token-legacy-note"' in html
        # The Include admin users toggle is admin-view only (RFE #271).
        assert 'id="include-admins"' not in html

    def test_page_declares_sortable_columns(self, user_client: TestClient) -> None:
        html = user_client.get("/leaderboard").text

        assert "js/table_sort.js" in html
        for asset in (
            "js/table_sort.js",
            "js/format_usd.js",
            "js/leaderboard.js",
            "js/confirm_dialog.js",
        ):
            assert re.search(rf"/static/{re.escape(asset)}\?v=[0-9a-f]{{12}}", html)
        kinds = re.findall(r'data-sort="([^"]*)"', html)
        assert kinds
        assert set(kinds) <= {"text", "number", "date"}
        headers = re.findall(r'<th[^>]*data-sort="[^"]*"[^>]*>(.*?)</th>', html)
        assert len(headers) == len(kinds)
        for header in headers:
            assert 'type="button"' in header
        # The rank is a fixed standing, not a row position: no sort control.
        assert re.search(r"<th[^>]*>Rank</th>", html)
        for label in ("Usage leaderboard", "Your tokens"):
            assert f'aria-label="{label}"' in html
        # The server sends the ranking by total tokens DESC; the header says so.
        assert html.count('aria-sort="descending"') == 1
        assert re.search(
            r'aria-sort="descending"[^>]*>\s*<button[^>]*>Total tokens', html
        )
        assert "Est. premium cost @ claude-sonnet-5" in html

    def test_anonymous_gets_signin(self, app: FastAPI) -> None:
        response = TestClient(app).get("/leaderboard")
        assert response.status_code == 200
        assert "Google Auth" in response.text or "Local Admin" in response.text

    def test_admin_sees_the_ranking_without_the_token_manager(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        user_id = auth_store.list_users_with_stats()[0].id
        auth_store.set_user_admin(user_id, True)

        page = user_client.get("/leaderboard", follow_redirects=False)

        assert page.status_code == 200
        assert "Usage leaderboard" in page.text
        assert "Est. premium cost" in page.text
        # The server still sends its ranking state on the Total tokens column.
        assert page.text.count('aria-sort="descending"') == 1
        # The normal-user token manager is not on the admin view; admins
        # manage tokens on their profile page instead. This id set is the
        # contract the JS harness models (tests/frontend/
        # test_leaderboard_javascript.py, ABSENT_IDS).
        for element_id in (
            "token-form",
            "token-model",
            "token-harness",
            "token-create-btn",
            "config-download-btn",
            "token-legacy-note",
            "tokens-head",
            "tokens-table-body",
        ):
            assert f'id="{element_id}"' not in page.text, element_id
        assert "Admins manage tokens on the" in page.text
        assert 'href="/profile"' in page.text
        # The admin view offers the Include admin users toggle (RFE #271).
        assert 'id="include-admins"' in page.text
        # The admin reads the same ranking, which never lists admins: the
        # only user here is the promoted admin, so the board is empty.
        assert user_client.get("/onboarding/leaderboard").json() == []

    def test_admin_viewer_may_include_admins(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        """An admin viewer opting in sees admin rows ranked alongside
        non-admin users by total tokens, with their token counts (RFE #271)."""
        me = auth_store.list_users_with_stats()[0]
        auth_store.set_user_admin(me.id, True)
        admin_token = auth_store.create_token(me.id, "admin-ci")
        auth_store.record_usage(
            user_id=me.id,
            token_id=admin_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=999_000,
        )
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob-include",
            email="bob@example.com",
            name="Bob",
            picture="",
        )
        bob_token = auth_store.create_token(bob.id, "bob-ci")
        auth_store.record_usage(
            user_id=bob.id,
            token_id=bob_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=1_000,
        )

        default_rows = user_client.get("/onboarding/leaderboard").json()
        wide_rows = user_client.get("/onboarding/leaderboard?include_admins=1").json()

        assert [row["email"] for row in default_rows] == ["bob@example.com"]
        assert [row["email"] for row in wide_rows] == [
            "alice@example.com",
            "bob@example.com",
        ]
        assert wide_rows[0]["total_tokens"] == 999_000
        assert wide_rows[0]["token_count"] == 1
        assert wide_rows[0]["active_token_count"] == 1
        assert wide_rows[1]["total_tokens"] == 1_000

    def test_local_admin_session_gets_the_leaderboard(
        self, app: FastAPI, auth_store: AuthStore
    ) -> None:
        client = TestClient(app)
        client.post(
            "/auth/local-admin",
            json={"username": "test-admin", "password": "test-password"},
        )
        response = client.get("/leaderboard", follow_redirects=False)
        assert response.status_code == 200
        assert "Usage leaderboard" in response.text
        assert 'id="token-form"' not in response.text
        # The local-admin session is an admin viewer: it gets the Include
        # admin users toggle and may widen the ranking (RFE #271).
        assert 'id="include-admins"' in response.text
        other_admin = auth_store.upsert_google_user(
            google_sub="sub-local-admin-widen",
            email="local-admin-widen@example.com",
            name="Widen Admin",
            picture="",
        )
        auth_store.set_user_admin(other_admin.id, True)
        other_token = auth_store.create_token(other_admin.id, "local-admin-widen-ci")
        auth_store.record_usage(
            user_id=other_admin.id,
            token_id=other_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=5_000,
        )
        default_rows = client.get("/onboarding/leaderboard").json()
        wide_rows = client.get("/onboarding/leaderboard?include_admins=1").json()
        assert "local-admin-widen@example.com" not in {
            row["email"] for row in default_rows
        }
        assert "local-admin-widen@example.com" in {row["email"] for row in wide_rows}

    def test_basic_admin_is_redirected_to_dashboard(self, client: TestClient) -> None:
        # HTTP Basic carries no cookie for the page's own requests, so the
        # session-less admin keeps the dashboard redirect.
        response = client.get("/leaderboard", follow_redirects=False)
        assert response.status_code == 302
        assert response.headers["location"] == "/dashboard"

    def test_every_authenticated_viewer_may_read_the_ranking(
        self, app: FastAPI, client: TestClient
    ) -> None:
        # The admin viewers read the same ranking the normal-user page shows;
        # anonymous callers stay locked out.
        assert client.get("/onboarding/leaderboard").status_code == 200
        local = TestClient(app)
        local.post(
            "/auth/local-admin",
            json={"username": "test-admin", "password": "test-password"},
        )
        assert local.get("/onboarding/leaderboard").status_code == 200
        assert TestClient(app).get("/onboarding/leaderboard").status_code == 401

    def test_admin_may_combine_include_admins_with_a_date_range(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        """The admin-wide view and the date-range filter meet in the same
        query; both constraints must apply together (issue #302)."""
        me = auth_store.list_users_with_stats()[0]
        auth_store.set_user_admin(me.id, True)
        admin_token = auth_store.create_token(me.id, "admin-range-ci")
        auth_store.record_usage(
            user_id=me.id,
            token_id=admin_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=900,
        )
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob-combo",
            email="bob-combo@example.com",
            name="Bob Combo",
            picture="",
        )
        bob_token = auth_store.create_token(bob.id, "bob-combo-ci")
        auth_store.record_usage(
            user_id=bob.id,
            token_id=bob_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=500,
        )
        # Out-of-range usage for bob: the date clauses must be load-bearing,
        # so dropping them from the include_admins path turns this red.
        tomorrow = (store_module._utcnow() + timedelta(days=1)).date().isoformat()
        auth_store._conn.execute(
            "INSERT INTO usage (user_id, token_id, model, endpoint,"
            " request_count, prompt_tokens, completion_tokens,"
            " total_tokens, created_at)"
            " VALUES (?, ?, ?, ?, 1, 350, 350, 700, ?)",
            (
                bob.id,
                bob_token.id,
                MODEL_A,
                "/v1/chat/completions",
                f"{tomorrow}T12:00:00+00:00",
            ),
        )
        auth_store._conn.commit()
        today = store_module._utcnow().date()

        rows = user_client.get(
            "/onboarding/leaderboard",
            params={
                "include_admins": "1",
                "since": today.isoformat(),
                "until": today.isoformat(),
                "tz": "UTC",
            },
        ).json()

        by_id = {row["id"]: row for row in rows}
        assert by_id[me.id]["total_tokens"] == 900
        # Only bob's in-range usage counts; the tomorrow row is excluded.
        assert by_id[bob.id]["total_tokens"] == 500

        wide = user_client.get(
            "/onboarding/leaderboard", params={"include_admins": "1"}
        ).json()
        wide_by_id = {row["id"]: row for row in wide}
        assert wide_by_id[me.id]["total_tokens"] == 900
        assert wide_by_id[bob.id]["total_tokens"] == 1200

    def test_timezone_dropdown_offers_only_browser_valid_names(
        self, user_client: TestClient
    ) -> None:
        """Feed offers only zone identifiers browsers accept: the junk
        entries Fedora tzdata ships (Factory, localtime) are pruned
        (PR #300)."""
        html = user_client.get("/leaderboard").text
        assert 'value="localtime"' not in html
        assert 'value="Factory"' not in html
        assert 'value="UTC"' in html
        assert 'value="America/New_York"' in html

    def test_leaderboard_scopes_usage_to_a_date_range(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        """since/until/tz limit the ranking sums to the requested range
        (RFE #299); usage outside the range counts zero."""
        me = auth_store.list_users_with_stats()[0]
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob-range",
            email="bob-range@example.com",
            name="Bob Range",
            picture="",
        )
        bob_token = auth_store.create_token(bob.id, "bob-range-ci")
        auth_store.record_usage(
            user_id=bob.id,
            token_id=bob_token.id,
            model=MODEL_A,
            endpoint="/v1/chat/completions",
            total_tokens=1000,
        )
        today = store_module._utcnow().date()

        rows = user_client.get(
            "/onboarding/leaderboard",
            params={
                "since": today.isoformat(),
                "until": today.isoformat(),
                "tz": "UTC",
            },
        ).json()
        by_id = {row["id"]: row for row in rows}
        assert by_id[bob.id]["total_tokens"] == 1000
        assert by_id[me.id]["total_tokens"] == 0

        future = (today + timedelta(days=2)).isoformat()
        future_rows = user_client.get(
            "/onboarding/leaderboard",
            params={
                "since": future,
                "until": (today + timedelta(days=3)).isoformat(),
                "tz": "UTC",
            },
        ).json()
        assert {row["id"]: row["total_tokens"] for row in future_rows}[bob.id] == 0

    def test_leaderboard_scopes_dates_in_the_requested_timezone(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        """A non-UTC zone shifts the day boundaries: 2026-11-01T02:30Z is
        Oct 31 22:30 EDT (outside Nov 1 America/New_York) but inside Nov 1
        UTC, while 05:00Z is Nov 1 01:00 EDT (inside both)."""
        bob = auth_store.upsert_google_user(
            google_sub="sub-bob-tz",
            email="bob-tz@example.com",
            name="Bob Tz",
            picture="",
        )
        bob_token = auth_store.create_token(bob.id, "bob-tz-ci")
        for created_at, total in (
            ("2026-11-01T02:30:00+00:00", 1000),
            ("2026-11-01T05:00:00+00:00", 500),
        ):
            auth_store._conn.execute(
                "INSERT INTO usage (user_id, token_id, model, endpoint,"
                " request_count, prompt_tokens, completion_tokens,"
                " total_tokens, created_at)"
                " VALUES (?, ?, ?, ?, 1, 500, 500, ?, ?)",
                (
                    bob.id,
                    bob_token.id,
                    MODEL_A,
                    "/v1/chat/completions",
                    total,
                    created_at,
                ),
            )
        auth_store._conn.commit()

        params = {"since": "2026-11-01", "until": "2026-11-02"}
        utc = user_client.get(
            "/onboarding/leaderboard", params={**params, "tz": "UTC"}
        ).json()
        ny = user_client.get(
            "/onboarding/leaderboard",
            params={**params, "tz": "America/New_York"},
        ).json()
        by_id = {row["id"]: row["total_tokens"] for row in utc}
        assert by_id[bob.id] == 1500
        by_id_ny = {row["id"]: row["total_tokens"] for row in ny}
        assert by_id_ny[bob.id] == 500

    def test_leaderboard_rejects_bad_range_params(
        self, user_client: TestClient
    ) -> None:
        """Invalid timezone, malformed dates, a reversed range, and
        one-sided ranges are 400s."""
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={
                    "since": "2026-11-01",
                    "until": "2026-12-01",
                    "tz": "Not/AZone",
                },
            ).status_code
            == 400
        )
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={"since": "2026-13-01", "until": "2026-12-01"},
            ).status_code
            == 400
        )
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={"since": "2026-12-01", "until": "2026-11-01"},
            ).status_code
            == 400
        )
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={"since": "2026-11-01"},
            ).status_code
            == 400
        )
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={"until": "2026-11-01"},
            ).status_code
            == 400
        )
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={"since": "9999-12-30", "until": "9999-12-31"},
            ).status_code
            == 400
        )
        assert (
            user_client.get(
                "/onboarding/leaderboard",
                params={
                    "since": "0001-01-01",
                    "until": "0001-01-31",
                    "tz": "Asia/Tokyo",
                },
            ).status_code
            == 400
        )


class TestConfigDownload:
    def test_download_renders_harness_config_with_token(
        self, user_client: TestClient
    ) -> None:
        _mint(user_client, [MODEL_A])
        response = user_client.post(
            "/onboarding/config", json={"harness": "opencode", "models": [MODEL_A]}
        )
        assert response.status_code == 200
        assert response.headers["content-disposition"] == (
            'attachment; filename="opencode.json"'
        )
        config = json.loads(response.text)
        provider = config["provider"]["qiip"]
        assert provider["options"]["baseURL"] == "http://testserver/v1"
        assert provider["options"]["apiKey"].startswith("qiip_")
        assert provider["models"][MODEL_A]["name"] == "model-a"

    def test_download_requires_a_token(self, user_client: TestClient) -> None:
        assert (
            user_client.post(
                "/onboarding/config",
                json={"harness": "opencode", "models": [MODEL_A]},
            ).status_code
            == 404
        )

    def test_download_widens_token_scope(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        response = user_client.post(
            "/onboarding/config", json={"harness": "pi", "models": [MODEL_B]}
        )
        assert response.status_code == 200
        state = user_client.get("/onboarding/state").json()
        assert set(state["token"]["models"]) == {MODEL_A, MODEL_B}

    def test_single_model_harness_rejects_two_models(
        self, user_client: TestClient
    ) -> None:
        _mint(user_client, [MODEL_A])
        assert (
            user_client.post(
                "/onboarding/config",
                json={"harness": "claude", "models": [MODEL_A, MODEL_B]},
            ).status_code
            == 400
        )

    def test_unknown_model_is_refused(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        assert (
            user_client.post(
                "/onboarding/config",
                json={"harness": "opencode", "models": ["org/unknown"]},
            ).status_code
            == 400
        )


class TestTokenReveal:
    """The page Copy action: the raw token is re-derived on click only."""

    def test_state_marks_a_minted_token_exportable(
        self, user_client: TestClient
    ) -> None:
        _mint(user_client, [MODEL_A])
        state = user_client.get("/onboarding/state").json()
        assert state["token"]["exportable"] is True

    def test_reveal_returns_the_token_the_setup_script_embeds(
        self, user_client: TestClient
    ) -> None:
        _mint(user_client, [MODEL_A])
        url = _link(user_client, "pi", [MODEL_A])["url"].replace(
            "http://testserver", ""
        )
        from_script = _script_token(user_client.get(url).text)

        response = user_client.post("/onboarding/token/reveal")

        assert response.status_code == 200
        assert response.json() == {"token": from_script}
        assert response.headers["cache-control"] == "no-store"

    def test_revealed_token_matches_the_config_download(
        self, user_client: TestClient
    ) -> None:
        _mint(user_client, [MODEL_A])
        download = user_client.post(
            "/onboarding/config", json={"harness": "opencode", "models": [MODEL_A]}
        )
        api_key = json.loads(download.text)["provider"]["qiip"]["options"]["apiKey"]
        assert user_client.post("/onboarding/token/reveal").json()["token"] == api_key

    def test_revealed_token_authenticates_v1(self, user_client: TestClient) -> None:
        _mint(user_client, [MODEL_A])
        raw = user_client.post("/onboarding/token/reveal").json()["token"]
        listed = TestClient(user_client.app).get(
            "/v1/models", headers={"Authorization": f"Bearer {raw}"}
        )
        assert listed.status_code == 200
        assert [m["id"] for m in listed.json()["data"]] == [MODEL_A]

    def test_reveal_without_a_token_is_404(self, user_client: TestClient) -> None:
        assert user_client.post("/onboarding/token/reveal").status_code == 404

    def test_revoked_token_is_404(self, user_client: TestClient) -> None:
        token = _mint(user_client, [MODEL_A])
        assert user_client.post("/onboarding/token/reveal").status_code == 200
        revoked = user_client.delete(f"/profile/tokens/{token['id']}")
        assert revoked.status_code == 200
        assert user_client.post("/onboarding/token/reveal").status_code == 404

    def test_legacy_token_cannot_be_revealed(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        _legacy_token(auth_store)
        response = user_client.post("/onboarding/token/reveal")
        assert response.status_code == 409
        assert "old way" in response.json()["detail"]

    def test_rotated_session_secret_cannot_be_revealed(
        self, user_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mint(user_client, [MODEL_A])
        monkeypatch.setattr(
            "inference_proxy.api.onboarding._session_secret",
            lambda settings: "rotated-secret",
        )
        response = user_client.post("/onboarding/token/reveal")
        assert response.status_code == 409
        assert "no longer be exported" in response.json()["detail"]

    def test_reveal_requires_a_session(self, app: FastAPI) -> None:
        assert TestClient(app).post("/onboarding/token/reveal").status_code == 401

    def test_reveal_needs_no_configured_origin(
        self, user_client: TestClient, test_settings: Settings
    ) -> None:
        """Copy keeps working where setup links cannot be built."""
        _mint(user_client, [MODEL_A])
        test_settings.oauth = OAuthSettings()
        assert user_client.post("/onboarding/token/reveal").status_code == 200
        blocked = user_client.post(
            "/onboarding/config", json={"harness": "opencode", "models": [MODEL_A]}
        )
        assert blocked.status_code == 503
        assert "oauth.redirect_uri" in blocked.json()["detail"]

    def test_reveal_is_post_only(self, user_client: TestClient) -> None:
        """A GET would put the request in a URL and a cache; only POST exists."""
        assert user_client.get("/onboarding/token/reveal").status_code == 405

    def test_reveal_returns_only_the_callers_own_token(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        other = auth_store.upsert_google_user(
            google_sub="sub-other", email="other@example.com", name="Other", picture=""
        )
        theirs = auth_store.create_personal_token(other.id, "theirs", [MODEL_A], SECRET)
        _mint(user_client, [MODEL_A])
        mine = user_client.post("/onboarding/token/reveal").json()["token"]
        assert mine != theirs.token
        assert user_client.post("/onboarding/token/reveal").json()["token"] == mine

    def test_admin_reveals_only_a_personal_token(
        self, user_client: TestClient, auth_store: AuthStore
    ) -> None:
        """Admins may reveal the personal token the chat playground uses
        (issue #294); without one there is nothing to return."""
        admin = auth_store.list_users_with_stats()[0]
        auth_store.set_user_admin(admin.id, True)

        assert user_client.post("/onboarding/token/reveal").status_code == 404

        created = auth_store.create_personal_token(
            admin.id, "chat", None, SECRET, replace_all=False
        )
        revealed = user_client.post("/onboarding/token/reveal")
        assert revealed.status_code == 200
        assert revealed.json()["token"] == created.token
