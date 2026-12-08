"""Tests for the per-user profile surface: tokens CRUD and usage reporting."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_proxy.auth.dependencies import get_auth_plugin, get_sso_allowlist
from inference_proxy.auth.store import AuthStore
from inference_proxy.config.dependencies import get_settings
from inference_proxy.config.settings import Settings
from inference_proxy.discovery.registry import NodeRegistry

from .conftest import FakeAllowlist, FakeAuthPluginBuilder


class TestProfilePage:
    def test_profile_page_is_public_shell(self, app: FastAPI) -> None:
        client = TestClient(app)

        response = client.get("/profile")

        assert response.status_code == 200
        assert "QIIP - Profile" in response.text
        assert "API Tokens" in response.text

    def test_normal_user_can_open_own_profile(
        self, normal_profile_client: TestClient
    ) -> None:
        page = normal_profile_client.get("/profile", follow_redirects=False)

        assert page.status_code == 200
        assert "API Tokens" in page.text
        assert "Usage" in page.text
        assert normal_profile_client.get("/profile/tokens").status_code == 200
        assert normal_profile_client.get("/profile/usage").status_code == 200

    def test_profile_page_has_token_required_note(self, app: FastAPI) -> None:
        """The no-token guidance callout is present in the page shell."""
        response = TestClient(app).get("/profile")

        assert response.status_code == 200
        assert 'id="token-required-note"' in response.text
        assert "Agent configuration downloads mint the per-user" in response.text


class TestProfileMe:
    def test_me_requires_sign_in(self, app: FastAPI) -> None:
        client = TestClient(app)

        response = client.get("/profile/me")

        assert response.status_code == 401

    def test_me_returns_identity(self, profile_client: TestClient) -> None:
        response = profile_client.get("/profile/me")

        assert response.status_code == 200
        assert response.json()["email"] == "alice@example.com"
        assert "id" in response.json()
        assert response.json()["can_create_tokens"] is True
        assert response.json()["full_access"] is False
        assert response.json()["personal_token_available"] is True

    def test_full_access_member_is_not_offered_a_personal_token(
        self,
        app: FastAPI,
        test_settings: Settings,
        profile_client: TestClient,
    ) -> None:
        """Trust-listed viewers keep the anonymous playground, so the
        server-derived capability must not offer the personal option
        (bspreston-esq review)."""
        enabled = test_settings.model_copy(
            deep=True,
            update={
                "auth": test_settings.auth.model_copy(
                    update={"admin_only_tokens_full_access": ["alice@example.com"]}
                )
            },
        )
        app.dependency_overrides[get_settings] = lambda: enabled

        me = profile_client.get("/profile/me").json()

        assert me["full_access"] is True
        assert me["personal_token_available"] is False

    def test_full_access_member_cannot_mint_a_personal_token(
        self,
        app: FastAPI,
        test_settings: Settings,
        profile_client: TestClient,
    ) -> None:
        """The capability flag is enforced at the minting endpoint: a
        trust-listed viewer gets 400, not a credential the anonymous
        playground never uses (issue #304)."""
        enabled = test_settings.model_copy(
            deep=True,
            update={
                "auth": test_settings.auth.model_copy(
                    update={"admin_only_tokens_full_access": ["alice@example.com"]}
                )
            },
        )
        app.dependency_overrides[get_settings] = lambda: enabled

        response = profile_client.post(
            "/profile/tokens", json={"name": "chat", "personal": True}
        )

        assert response.status_code == 400
        assert "not available" in response.json()["detail"]

    def test_normal_user_profile_is_read_only(
        self, normal_profile_client: TestClient
    ) -> None:
        response = normal_profile_client.get("/profile/me")

        assert response.status_code == 200
        assert response.json()["is_admin"] is False
        assert response.json()["can_create_tokens"] is False


class TestTokenManagement:
    def test_list_tokens_starts_empty(self, profile_client: TestClient) -> None:
        response = profile_client.get("/profile/tokens")

        assert response.status_code == 200
        assert response.json() == []

    def test_create_list_and_revoke_roundtrip(
        self,
        profile_client: TestClient,
    ) -> None:
        created_resp = profile_client.post("/profile/tokens", json={"name": "ci-job"})
        assert created_resp.status_code == 201
        created: dict[str, Any] = created_resp.json()
        assert created["name"] == "ci-job"
        assert created["token"].startswith("qiip_")
        assert created["revoked"] is False

        tokens = profile_client.get("/profile/tokens")
        assert tokens.status_code == 200
        listed = tokens.json()
        assert len(listed) == 1
        # The raw secret never appears in the list endpoint (AUTH-02).
        assert all("token" not in item for item in listed)
        assert listed[0]["prefix"] == created["prefix"]
        assert listed[0]["id"] == created["id"]

        revoked = profile_client.delete(f"/profile/tokens/{created['id']}")
        assert revoked.status_code == 200
        assert revoked.json() == {"revoked": True}

        revoked_list = profile_client.get("/profile/tokens")
        assert revoked_list.json()[0]["revoked"] is True

    def test_agent_config_token_reused_until_revoked(
        self,
        profile_client: TestClient,
    ) -> None:
        first = profile_client.post("/profile/tokens", json={"name": "agent-config"})
        assert first.status_code == 201
        first_body = first.json()
        assert first_body["name"] == "agent-config"

        # A second download (any browser, any machine) gets the same key.
        second = profile_client.post("/profile/tokens", json={"name": "agent-config"})
        assert second.json()["token"] == first_body["token"]
        assert second.json()["id"] == first_body["id"]

        revoked = profile_client.delete(f"/profile/tokens/{first_body['id']}")
        assert revoked.status_code == 200

        # After a revoke, the next download receives a rotated key.
        third = profile_client.post("/profile/tokens", json={"name": "agent-config"})
        assert third.status_code == 201
        assert third.json()["token"] != first_body["token"]
        assert third.json()["id"] != first_body["id"]

    def test_personal_token_keeps_the_portfolio_and_is_revealable(
        self,
        profile_client: TestClient,
    ) -> None:
        """The chat playground reveals the admin's personal token; minting it
        must not revoke the rest of the admin's tokens (issue #294)."""
        legacy = profile_client.post("/profile/tokens", json={"name": "ci-job"})
        assert legacy.status_code == 201
        personal = profile_client.post(
            "/profile/tokens", json={"name": "chat", "personal": True}
        )
        assert personal.status_code == 201
        assert personal.json()["purpose"] == "personal"

        revealed = profile_client.post("/onboarding/token/reveal")
        assert revealed.status_code == 200
        assert revealed.json()["token"] == personal.json()["token"]

        listed = profile_client.get("/profile/tokens").json()
        active = {token["name"] for token in listed if not token["revoked"]}
        assert {"ci-job", "chat"} <= active
        by_name = {token["name"]: token for token in listed}
        assert by_name["chat"]["purpose"] == "personal"
        assert by_name["ci-job"]["purpose"] is None

    def test_personal_token_cannot_be_pinned(
        self,
        profile_client: TestClient,
    ) -> None:
        response = profile_client.post(
            "/profile/tokens",
            json={"name": "chat", "personal": True, "endpoints": ["node-a"]},
        )

        assert response.status_code == 400
        assert "pinned" in response.json()["detail"]

    def test_personal_token_cannot_be_named_agent_config(
        self,
        profile_client: TestClient,
    ) -> None:
        """The agent-config key and the chat credential are different
        tokens; minting with both selects the wrong one (bspreston-esq)."""
        response = profile_client.post(
            "/profile/tokens",
            json={"name": "agent-config", "personal": True},
        )

        assert response.status_code == 400
        assert "not a personal token" in response.json()["detail"]

    def test_revoke_unknown_token_returns_404(
        self,
        profile_client: TestClient,
    ) -> None:
        response = profile_client.delete("/profile/tokens/4242")

        assert response.status_code == 404

    def test_normal_user_cannot_create_tokens(
        self, normal_profile_client: TestClient
    ) -> None:
        response = normal_profile_client.post("/profile/tokens", json={"name": "x"})

        assert response.status_code == 403

    def test_create_blank_name_rejected(self, profile_client: TestClient) -> None:
        response = profile_client.post("/profile/tokens", json={"name": "  "})

        assert response.status_code == 422

    def test_tokens_require_sign_in(self, app: FastAPI) -> None:
        client = TestClient(app)

        assert client.get("/profile/tokens").status_code == 401
        assert client.post("/profile/tokens", json={"name": "x"}).status_code == 401

    def test_stale_session_user_returns_401(
        self,
        profile_client: TestClient,
        auth_store: AuthStore,
    ) -> None:
        # A signed-in session whose user row has been removed must not
        # resurrect the identity (session re-read from the store).
        auth_store._conn.execute("DELETE FROM users")
        auth_store._conn.commit()

        response = profile_client.get("/profile/tokens")

        assert response.status_code == 401


class TestUsageSummary:
    def test_usage_starts_empty(self, profile_client: TestClient) -> None:
        response = profile_client.get("/profile/usage")

        assert response.status_code == 200
        data = response.json()
        assert data["rows"] == []
        assert data["totals"]["request_count"] == 0

    def test_usage_reflects_recorded_usage(
        self,
        profile_client: TestClient,
        auth_store: AuthStore,
    ) -> None:
        me = profile_client.get("/profile/me").json()
        created = profile_client.post("/profile/tokens", json={"name": "ci-job"}).json()
        auth_store.record_usage(
            user_id=me["id"],
            token_id=created["id"],
            model="llama-3",
            endpoint="/v1/chat/completions",
            prompt_tokens=4,
            completion_tokens=6,
            total_tokens=10,
        )

        data = profile_client.get("/profile/usage").json()

        assert data["rows"][0]["token_name"] == "ci-job"
        assert data["rows"][0]["total_tokens"] == 10
        assert data["totals"]["request_count"] == 1
        assert data["totals"]["total_tokens"] == 10

    def test_usage_requires_sign_in(self, app: FastAPI) -> None:
        client = TestClient(app)

        assert client.get("/profile/usage").status_code == 401

    def test_usage_includes_premium_cost_estimate(
        self,
        profile_client: TestClient,
        auth_store: AuthStore,
    ) -> None:
        me = profile_client.get("/profile/me").json()
        created = profile_client.post("/profile/tokens", json={"name": "ci"}).json()
        auth_store.record_usage(
            user_id=me["id"],
            token_id=created["id"],
            model="llama-3",
            endpoint="/v1/chat/completions",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            total_tokens=1_500_000,
        )

        data = profile_client.get("/profile/usage").json()

        assert data["estimated_premium_cost_usd"] == pytest.approx(7.0)
        assert data["model_label"] == "claude-sonnet-5"


class TestTokenMintWhitelist:
    """SSO whitelist gate on POST /profile/tokens (fail closed)."""

    @staticmethod
    def _enforced_settings(test_settings: Settings) -> Settings:
        auth = test_settings.auth.model_copy(
            update={
                "sso_whitelist_url": "https://allowlist.example.com/list.json",
                "enforce_sso_whitelist": True,
            }
        )
        return test_settings.model_copy(deep=True, update={"auth": auth})

    def _signed_in_client(
        self,
        app: FastAPI,
        test_settings: Settings,
        mint_allowlist: object,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> TestClient:
        app.dependency_overrides[get_auth_plugin] = lambda: make_fake_auth_plugin()
        app.dependency_overrides[get_settings] = lambda: (
            TestTokenMintWhitelist._enforced_settings(test_settings)
        )
        # Sign in with an allow-all list; the mint-time gate uses the
        # allowlist under test afterwards.
        app.dependency_overrides[get_sso_allowlist] = lambda: FakeAllowlist(
            allowed=True
        )
        client = TestClient(app)
        assert (
            client.get(
                "/auth/callback?code=code&state=state", follow_redirects=False
            ).status_code
            == 302
        )
        # Minting on /profile is admin-only; admins still pass the whitelist.
        store = app.state.auth_store
        for user in store.list_users_with_stats():
            store.set_user_admin(user.id, True)
        app.dependency_overrides[get_sso_allowlist] = lambda: mint_allowlist
        return client

    def test_whitelisted_user_can_mint(
        self,
        app: FastAPI,
        test_settings: Settings,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        client = self._signed_in_client(
            app, test_settings, FakeAllowlist(allowed=True), make_fake_auth_plugin
        )

        response = client.post("/profile/tokens", json={"name": "ci"})

        assert response.status_code == 201

    def test_denied_user_cannot_mint(
        self,
        app: FastAPI,
        test_settings: Settings,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        client = self._signed_in_client(
            app, test_settings, FakeAllowlist(allowed=False), make_fake_auth_plugin
        )

        response = client.post("/profile/tokens", json={"name": "ci"})

        assert response.status_code == 403

    def test_unavailable_allowlist_blocks_mint(
        self,
        app: FastAPI,
        test_settings: Settings,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        client = self._signed_in_client(
            app, test_settings, FakeAllowlist(raises=True), make_fake_auth_plugin
        )

        response = client.post("/profile/tokens", json={"name": "ci"})

        assert response.status_code == 503

    def test_missing_allowlist_blocks_mint(
        self,
        app: FastAPI,
        test_settings: Settings,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        client = self._signed_in_client(app, test_settings, None, make_fake_auth_plugin)

        response = client.post("/profile/tokens", json={"name": "ci"})

        assert response.status_code == 503


class TestTokenEndpointScope:
    """Endpoint pinning at mint time and pickable endpoint listing (RFE #107)."""

    @staticmethod
    def _seed_nodes(test_registry: NodeRegistry) -> None:
        from inference_proxy.models.node import Node

        test_registry.add(
            Node(node_id="shared-1", endpoint="10.0.0.1:8000", model="llama-3")
        )
        test_registry.add(
            Node(
                node_id="mine-1",
                endpoint="10.0.0.2:8000",
                model="mistral",
                owner="alice@example.com",
            )
        )
        test_registry.add(
            Node(
                node_id="theirs-1",
                endpoint="10.0.0.3:8000",
                model="mixtral",
                owner="bob@example.com",
            )
        )

    def test_mint_with_endpoints_creates_scoped_token(
        self, profile_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        self._seed_nodes(test_registry)
        response = profile_client.post(
            "/profile/tokens",
            json={"name": "pinned", "endpoints": ["mine-1", "shared-1"]},
        )

        assert response.status_code == 201
        assert response.json()["endpoint_scope"] == ["mine-1", "shared-1"]
        listed = profile_client.get("/profile/tokens").json()
        assert listed[0]["endpoint_scope"] == ["mine-1", "shared-1"]

    def test_mint_unknown_endpoint_rejected(
        self, profile_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        response = profile_client.post(
            "/profile/tokens", json={"name": "x", "endpoints": ["nope.example.com"]}
        )

        assert response.status_code == 400

    def test_mint_other_users_endpoint_rejected(
        self, normal_profile_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        self._seed_nodes(test_registry)
        response = normal_profile_client.post(
            "/profile/tokens", json={"name": "x", "endpoints": ["theirs-1"]}
        )

        assert response.status_code == 403

    def test_non_admin_cannot_pin_admin_only_endpoint(
        self, normal_profile_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        """Regression (second review): pinning an admin-only server must not
        mint a dead token that ``_in_scope`` rejects on every use."""
        from inference_proxy.models.node import Node

        test_registry.add(
            Node(
                node_id="private-1",
                endpoint="10.0.0.4:8000",
                model="llama-4",
                admin_only=True,
            )
        )
        response = normal_profile_client.post(
            "/profile/tokens", json={"name": "x", "endpoints": ["private-1"]}
        )

        assert response.status_code == 403

    def test_admin_role_user_can_pin_admin_only_endpoint(
        self,
        app: FastAPI,
        test_registry: NodeRegistry,
        auth_store: AuthStore,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        from inference_proxy.models.node import Node

        test_registry.add(
            Node(
                node_id="private-1",
                endpoint="10.0.0.4:8000",
                model="llama-4",
                admin_only=True,
            )
        )
        app.dependency_overrides[get_auth_plugin] = lambda: make_fake_auth_plugin()
        client = TestClient(app)
        assert (
            client.get(
                "/auth/callback?code=code&state=state", follow_redirects=False
            ).status_code
            == 302
        )
        users = auth_store.list_users_with_stats()
        assert len(users) == 1
        auth_store.set_user_admin(users[0].id, True)

        response = client.post(
            "/profile/tokens", json={"name": "admin", "endpoints": ["private-1"]}
        )

        assert response.status_code == 201
        assert response.json()["endpoint_scope"] == ["private-1"]

    def test_endpoints_lists_pickable(
        self, normal_profile_client: TestClient, test_registry: NodeRegistry
    ) -> None:
        self._seed_nodes(test_registry)
        response = normal_profile_client.get("/profile/endpoints")

        assert response.status_code == 200
        assert [e["node_id"] for e in response.json()] == ["mine-1", "shared-1"]
        assert response.json()[0]["model"] == "mistral"

    def test_admin_pins_any_endpoint(
        self,
        app: FastAPI,
        test_settings: Settings,
        test_registry: NodeRegistry,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        self._seed_nodes(test_registry)
        admin_settings = test_settings.model_copy(
            deep=True,
            update={
                "auth": test_settings.auth.model_copy(
                    update={"admin_only_tokens_full_access": ["ops@example.com"]}
                )
            },
        )
        app.dependency_overrides[get_auth_plugin] = lambda: make_fake_auth_plugin(
            userinfo={
                "sub": "sub-ops",
                "email": "ops@example.com",
                "email_verified": True,
                "name": "Ops",
                "picture": "",
            }
        )
        app.dependency_overrides[get_settings] = lambda: admin_settings
        client = TestClient(app)
        assert (
            client.get(
                "/auth/callback?code=code&state=state", follow_redirects=False
            ).status_code
            == 302
        )

        response = client.post(
            "/profile/tokens", json={"name": "admin", "endpoints": ["theirs-1"]}
        )

        assert response.status_code == 201
        assert response.json()["endpoint_scope"] == ["theirs-1"]

    def test_admin_role_user_pins_any_endpoint(
        self,
        app: FastAPI,
        test_settings: Settings,
        test_registry: NodeRegistry,
        auth_store: AuthStore,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        """An admin-role (not trust-list) user may pin another user's node.

        Regression for the predicate mismatch between the endpoint picker
        (list_pickable_endpoints uses is_admin) and create_token (which only
        checked the trust list): an admin-role user was offered ``theirs-1``
        in the picker but 403'd when pinning it.
        """
        self._seed_nodes(test_registry)
        app.dependency_overrides[get_auth_plugin] = lambda: make_fake_auth_plugin(
            userinfo={
                "sub": "sub-admin-role",
                "email": "alice@example.com",
                "email_verified": True,
                "name": "Alice",
                "picture": "",
            }
        )
        client = TestClient(app)
        assert (
            client.get(
                "/auth/callback?code=code&state=state", follow_redirects=False
            ).status_code
            == 302
        )
        users = auth_store.list_users_with_stats()
        assert len(users) == 1
        auth_store.set_user_admin(users[0].id, True)

        response = client.post(
            "/profile/tokens", json={"name": "admin-role", "endpoints": ["theirs-1"]}
        )

        assert response.status_code == 201
        assert response.json()["endpoint_scope"] == ["theirs-1"]

    def test_admin_bypasses_mint_whitelist(
        self,
        app: FastAPI,
        test_settings: Settings,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        enforced = test_settings.model_copy(
            deep=True,
            update={
                "auth": test_settings.auth.model_copy(
                    update={
                        "sso_whitelist_url": "https://allowlist.example.com/list.json",
                        "enforce_sso_whitelist": True,
                        "admin_only_tokens_full_access": ["ops@example.com"],
                    }
                )
            },
        )
        app.dependency_overrides[get_auth_plugin] = lambda: make_fake_auth_plugin(
            userinfo={
                "sub": "sub-ops",
                "email": "ops@example.com",
                "email_verified": True,
                "name": "Ops",
                "picture": "",
            }
        )
        app.dependency_overrides[get_settings] = lambda: enforced
        app.dependency_overrides[get_sso_allowlist] = lambda: FakeAllowlist(
            allowed=False
        )
        client = TestClient(app)
        assert (
            client.get(
                "/auth/callback?code=code&state=state", follow_redirects=False
            ).status_code
            == 302
        )

        response = client.post("/profile/tokens", json={"name": "ci"})

        assert response.status_code == 201

    def test_admin_role_user_does_not_bypass_mint_whitelist(
        self,
        app: FastAPI,
        test_settings: Settings,
        auth_store: AuthStore,
        make_fake_auth_plugin: FakeAuthPluginBuilder,
    ) -> None:
        """Regression (second review): the mint whitelist gate must match the
        login and use-time gates -- only the full-access trust list bypasses.
        Granting the admin role cannot sidestep the allowlist at mint (the
        resulting token would 401 at every /v1 use anyway)."""
        enforced = test_settings.model_copy(
            deep=True,
            update={
                "auth": test_settings.auth.model_copy(
                    update={
                        "sso_whitelist_url": "https://allowlist.example.com/list.json",
                        "enforce_sso_whitelist": True,
                    }
                )
            },
        )
        app.dependency_overrides[get_auth_plugin] = lambda: make_fake_auth_plugin()
        app.dependency_overrides[get_settings] = lambda: enforced
        # Allow at the login gate, deny at mint.
        app.dependency_overrides[get_sso_allowlist] = lambda: FakeAllowlist(
            allowed=True
        )
        client = TestClient(app)
        assert (
            client.get(
                "/auth/callback?code=code&state=state", follow_redirects=False
            ).status_code
            == 302
        )
        users = auth_store.list_users_with_stats()
        assert len(users) == 1
        auth_store.set_user_admin(users[0].id, True)
        app.dependency_overrides[get_sso_allowlist] = lambda: FakeAllowlist(
            allowed=False
        )

        response = client.post("/profile/tokens", json={"name": "ci"})

        assert response.status_code == 403


class TestConfigTokenReuse:
    """POST /profile/tokens with name 'agent-config' reuses the stable key."""

    def test_agent_config_with_endpoints_rejected(
        self,
        profile_client: TestClient,
    ) -> None:
        """Regression (second review): the agent-config key is intentionally
        full-access; accepting a pin would silently discard it."""
        response = profile_client.post(
            "/profile/tokens",
            json={"name": "agent-config", "endpoints": ["shared-1"]},
        )

        assert response.status_code == 400

    def test_agent_config_reuses_same_token(
        self,
        profile_client: TestClient,
    ) -> None:
        first = profile_client.post(
            "/profile/tokens", json={"name": "agent-config"}
        ).json()
        second = profile_client.post(
            "/profile/tokens", json={"name": "agent-config"}
        ).json()

        assert first["token"] == second["token"]
        assert first["id"] == second["id"]
        assert first["name"] == "agent-config"

    def test_agent_config_rotates_after_revoke(
        self,
        profile_client: TestClient,
    ) -> None:
        first = profile_client.post(
            "/profile/tokens", json={"name": "agent-config"}
        ).json()
        assert (
            profile_client.delete(f"/profile/tokens/{first['id']}").status_code == 200
        )

        second = profile_client.post(
            "/profile/tokens", json={"name": "agent-config"}
        ).json()

        assert second["token"] != first["token"]
        assert second["id"] != first["id"]
