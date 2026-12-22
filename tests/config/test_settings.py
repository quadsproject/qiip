"""Unit tests for configuration settings loading and env var overrides."""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import pytest
from pydantic import BaseModel, SecretStr, ValidationError
from pydantic_settings import BaseSettings

from inference_proxy.config.settings import (
    DEFAULT_LLAMACPP_SHA256,
    DEFAULT_LLAMACPP_SOURCE_URL,
    DEFAULT_LLAMACPP_VERSION,
    DEFAULT_LLMFIT_VERSION,
    AdminSettings,
    AuthSettings,
    DashboardSettings,
    EtcdSettings,
    HuggingFaceSettings,
    LLMFitSettings,
    LoggingSettings,
    ModelMetadataEntry,
    ModelMetadataSettings,
    OAuthSettings,
    PricingSettings,
    ProvisioningSettings,
    QUADSSettings,
    RedfishSettings,
    ResilienceSettings,
    RoutingSettings,
    Settings,
    SSHSettings,
)


@pytest.fixture(autouse=True)
def _no_ambient_quads_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop exported QUADS and placement settings before each test.

    conftest pins ``INFERENCE_PROXY_CONF_DIR`` for the same reason: a shell
    or runner with deployment values exported must not decide what these
    tests construct. Every test that needs a value sets it itself.
    """
    for name in list(os.environ):
        if name.startswith(("INFERENCE_PROXY_QUADS__", "INFERENCE_PROXY_PLACEMENT__")):
            monkeypatch.delenv(name, raising=False)


class TestServerSettings:
    def test_defaults_keep_one_worker(self) -> None:
        settings = Settings(_env_file=None)

        assert settings.server.workers == 1
        assert settings.server.limit_concurrency == 150
        assert settings.server.max_requests is None
        assert settings.server.max_requests_jitter == 500
        assert settings.server.log_level == "info"
        assert settings.server.port == 5000

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_SERVER__WORKERS", "3")
        monkeypatch.setenv("INFERENCE_PROXY_SERVER__LOG_LEVEL", "debug")

        settings = Settings(_env_file=None)

        assert settings.server.workers == 3
        assert settings.server.log_level == "debug"

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("PORT", "0"),
            ("PORT", "70000"),
            ("WORKERS", "0"),
            ("LIMIT_CONCURRENCY", "0"),
            ("MAX_REQUESTS", "0"),
            ("MAX_REQUESTS_JITTER", "-1"),
        ],
    )
    def test_server_bounds_are_validated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        value: str,
    ) -> None:
        monkeypatch.setenv(f"INFERENCE_PROXY_SERVER__{name}", value)

        with pytest.raises(ValidationError, match="server"):
            Settings(_env_file=None)


class TestAdminSettings:
    def test_admin_credentials_required(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("INFERENCE_PROXY_ADMIN__USERNAME", raising=False)
        monkeypatch.delenv("INFERENCE_PROXY_ADMIN__PASSWORD", raising=False)

        with pytest.raises(ValidationError, match="admin"):
            Settings(_env_file=None)

    @pytest.mark.parametrize(
        ("present", "missing"),
        [("USERNAME", "password"), ("PASSWORD", "username")],
    )
    def test_admin_partial_credentials_rejected(
        self,
        monkeypatch: pytest.MonkeyPatch,
        present: str,
        missing: str,
    ) -> None:
        monkeypatch.delenv("INFERENCE_PROXY_ADMIN__USERNAME", raising=False)
        monkeypatch.delenv("INFERENCE_PROXY_ADMIN__PASSWORD", raising=False)
        monkeypatch.setenv(f"INFERENCE_PROXY_ADMIN__{present}", "configured")

        with pytest.raises(ValidationError, match=missing):
            Settings(_env_file=None)

    def test_admin_password_is_masked(self) -> None:
        settings = AdminSettings(
            username="operator",
            password=SecretStr("admin-secret"),
        )

        assert "admin-secret" not in repr(settings)
        assert settings.model_dump()["password"] != "admin-secret"

    def test_admin_credentials_load_from_environment(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_ADMIN__USERNAME", "operator")
        monkeypatch.setenv("INFERENCE_PROXY_ADMIN__PASSWORD", "admin-secret")

        settings = Settings(_env_file=None)

        assert settings.admin.username == "operator"
        assert settings.admin.password.get_secret_value() == "admin-secret"


class TestLoggingSettings:
    @pytest.mark.parametrize(
        ("configured", "canonical"),
        [
            ("debug", "DEBUG"),
            ("INFO", "INFO"),
            ("Warning", "WARNING"),
            ("ERROR", "ERROR"),
            ("critical", "CRITICAL"),
        ],
    )
    def test_log_level_validation_matrix(
        self,
        configured: str,
        canonical: str,
    ) -> None:
        assert LoggingSettings(level=configured).level == canonical

    @pytest.mark.parametrize("configured", ["TRACE", "VERBOSE", "inf", "", 10])
    def test_unknown_log_level_is_rejected(self, configured: object) -> None:
        with pytest.raises(ValidationError, match="logging.level"):
            LoggingSettings.model_validate({"level": configured})


class TestDefaultEtcdSettings:
    def test_default_etcd_settings(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.etcd.endpoints == ["http://localhost:2379"]
        assert settings.etcd.node_prefix == "/nodes/"
        assert settings.etcd.node_lease_ttl == 600

    def test_node_lease_ttl_exceeds_health_and_restart_budgets(self) -> None:
        settings = Settings(_env_file=None)

        assert settings.etcd.node_lease_ttl > 300
        assert (
            settings.etcd.node_lease_ttl > 3 * settings.resilience.health_check_interval
        )

        with pytest.raises(ValidationError, match="greater than 300"):
            EtcdSettings(node_lease_ttl=300)
        with pytest.raises(ValidationError, match="three times"):
            Settings(
                _env_file=None,
                etcd=EtcdSettings(node_lease_ttl=600),
                resilience=ResilienceSettings(health_check_interval=200),
            )


class TestDefaultRoutingSettings:
    def test_default_routing_settings(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.routing.max_attempts == 3
        assert settings.routing.timeout == 30
        assert settings.routing.allowed_endpoint_hosts == ["localhost"]
        assert settings.routing.allowed_endpoint_networks == [
            "127.0.0.0/8",
            "::1/128",
        ]
        assert settings.routing.allowed_endpoint_ports == [8000]

    def test_max_attempts_rejects_zero(self) -> None:
        with pytest.raises(ValidationError) as caught:
            RoutingSettings(max_attempts=0)

        assert caught.value.errors()[0]["loc"] == ("max_attempts",)

    def test_max_attempts_loads_from_environment(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_ROUTING__MAX_ATTEMPTS", "4")

        settings = Settings(_env_file=None)

        assert settings.routing.max_attempts == 4

    def test_max_retries_environment_name_is_not_accepted(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_ROUTING__MAX_RETRIES", "9")

        settings = Settings(_env_file=None)

        assert settings.routing.max_attempts == 3

    def test_provisioning_port_must_be_allowed(self) -> None:
        with pytest.raises(
            ValidationError,
            match="provisioning.vllm_port must be included",
        ):
            Settings(
                _env_file=None,
                provisioning=ProvisioningSettings(vllm_port=9000),
            )


class TestPreAdoptionSettingsCleanup:
    def test_removed_compatibility_fields_are_absent(self) -> None:
        """Guard only the retired fields, without freezing unrelated settings."""
        affected_models = (RoutingSettings, ProvisioningSettings)
        assert all(
            not field_name.startswith("retired_")
            for model in affected_models
            for field_name in model.model_fields
        )
        assert "gateway" not in Settings.model_fields
        assert "strategy" not in RoutingSettings.model_fields
        assert "health_check_interval" not in RoutingSettings.model_fields
        assert "llmfit_version" not in ProvisioningSettings.model_fields
        assert "nfs_server" not in ProvisioningSettings.model_fields
        assert "max_retries" not in RoutingSettings.model_fields
        assert "max_attempts" in RoutingSettings.model_fields

    def test_removed_environment_names_are_silently_ignored(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_GATEWAY__GRACEFUL_SHUTDOWN_TIMEOUT",
            "60",
        )
        monkeypatch.setenv("INFERENCE_PROXY_GATEWAY__HOST", "127.0.0.1")
        monkeypatch.setenv("INFERENCE_PROXY_GATEWAY__PORT", "9090")
        monkeypatch.setenv("INFERENCE_PROXY_ROUTING__STRATEGY", "round_robin")
        monkeypatch.setenv("INFERENCE_PROXY_ROUTING__HEALTH_CHECK_INTERVAL", "5")
        monkeypatch.setenv(
            "INFERENCE_PROXY_PROVISIONING__LLMFIT_VERSION",
            "9.9.9",
        )
        monkeypatch.setenv(
            "INFERENCE_PROXY_PROVISIONING__NFS_SERVER",
            "legacy.example:/old/export",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            settings = Settings(_env_file=None)

        assert settings.resilience.health_check_interval == 30
        assert settings.llmfit.version == DEFAULT_LLMFIT_VERSION
        assert settings.huggingface.nfs_export is None


class TestEnvVarOverrideEtcdPrefix:
    def test_env_var_override_etcd_prefix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_ETCD__NODE_PREFIX", "/test-nodes/")
        settings = Settings(_env_file=None)
        assert settings.etcd.node_prefix == "/test-nodes/"


class TestEnvVarOverrideRoutingAllowlist:
    def test_endpoint_allowlist_env_overrides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_HOSTS",
            '["*.lab.example.com"]',
        )
        monkeypatch.setenv(
            "INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_NETWORKS",
            '["10.0.1.0/24"]',
        )
        monkeypatch.setenv(
            "INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_PORTS",
            "[8000,8443]",
        )

        settings = Settings(_env_file=None)

        assert settings.routing.allowed_endpoint_hosts == ["*.lab.example.com"]
        assert settings.routing.allowed_endpoint_networks == ["10.0.1.0/24"]
        assert settings.routing.allowed_endpoint_ports == [8000, 8443]


class TestDefaultDashboardSettings:
    def test_default_dashboard_poll_interval(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.dashboard.poll_interval == 10


class TestEnvVarOverrideDashboardPollInterval:
    def test_env_var_override_dashboard_poll_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_DASHBOARD__POLL_INTERVAL", "30")
        settings = Settings(_env_file=None)
        assert settings.dashboard.poll_interval == 30


class TestSubModelsAreNotBaseSettings:
    def test_sub_models_are_not_base_settings(self) -> None:
        assert not issubclass(EtcdSettings, BaseSettings)
        assert not issubclass(RoutingSettings, BaseSettings)
        assert not issubclass(DashboardSettings, BaseSettings)
        assert issubclass(EtcdSettings, BaseModel)
        assert issubclass(RoutingSettings, BaseModel)
        assert issubclass(DashboardSettings, BaseModel)


class TestEtcdSettingsEmptyEndpointsRejected:
    """EtcdSettings rejects an empty endpoints list with a validation error."""

    def test_empty_endpoints_raises_validation_error(self) -> None:
        with pytest.raises(
            ValidationError, match="At least one etcd endpoint must be configured"
        ):
            EtcdSettings(endpoints=[])


class TestDefaultSSHSettings:
    """D-01, D-02, D-04: SSHSettings defaults."""

    def test_default_key_path(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.ssh.key_path == Path("~/.ssh/id_rsa").expanduser()

    def test_default_username(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.ssh.username == "root"

    def test_default_connect_timeout(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.ssh.connect_timeout == 10

    def test_default_streaming_deadlines(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.ssh.streaming_command_timeout == 3600.0
        assert settings.ssh.streaming_inactivity_timeout == 900.0

    def test_ssh_key_path_from_environment_is_expanded(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv(
            "INFERENCE_PROXY_SSH__KEY_PATH",
            "~/.ssh/provisioning-key",
        )

        settings = Settings(_env_file=None)

        assert settings.ssh.key_path == tmp_path / ".ssh/provisioning-key"


class TestDefaultProvisioningSettings:
    """D-09, D-17: ProvisioningSettings defaults."""

    def test_default_health_poll_timeout(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.provisioning.health_poll_timeout == 600

    def test_default_health_poll_interval(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.provisioning.health_poll_interval == 10

    def test_default_vllm_port(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.provisioning.vllm_port == 8000


class TestEnvVarOverrideSSHUsername:
    def test_env_var_override_ssh_username(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_SSH__USERNAME", "deploy")
        settings = Settings(_env_file=None)
        assert settings.ssh.username == "deploy"


class TestEnvVarOverrideProvisioningTimeout:
    def test_env_var_override_provisioning_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_PROVISIONING__HEALTH_POLL_TIMEOUT", "300")
        settings = Settings(_env_file=None)
        assert settings.provisioning.health_poll_timeout == 300


class TestArtifactDigestSettings:
    def test_default_version_digest_pairs_are_usable(self) -> None:
        provisioning = ProvisioningSettings()
        llmfit = LLMFitSettings()

        assert provisioning.nvidia_driver_version == "580.126.09"
        assert provisioning.nvidia_driver_sha256 == (
            "4cac53e48f8adff661d47c8788ed24059a248c9fd8098ceafd088a498986ec26"
        )
        assert provisioning.llamacpp_version == DEFAULT_LLAMACPP_VERSION
        assert provisioning.llamacpp_sha256 == DEFAULT_LLAMACPP_SHA256
        assert provisioning.llamacpp_source_url == DEFAULT_LLAMACPP_SOURCE_URL
        assert provisioning.llamacpp_fit_target_mib == 512
        assert provisioning.llamacpp_source_download_url() == (
            "https://github.com/ggml-org/llama.cpp/archive/refs/tags/v0.4.1.tar.gz"
        )
        assert llmfit.version == "1.1.6"
        assert llmfit.sha256 == (
            "1e09232a128455596a2d348ab5893741d04b94aa6d924f1253462dc13304f7c6"
        )

    @pytest.mark.parametrize("digest", ["", "a" * 63, "g" * 64, "sha256:" + "a" * 64])
    def test_nvidia_driver_digest_must_be_sha256(self, digest: str) -> None:
        with pytest.raises(ValidationError, match="64 hexadecimal characters"):
            ProvisioningSettings(nvidia_driver_sha256=digest)

    @pytest.mark.parametrize("digest", ["", "a" * 63, "g" * 64, "sha256:" + "a" * 64])
    def test_llmfit_digest_must_be_sha256(self, digest: str) -> None:
        with pytest.raises(ValidationError, match="64 hexadecimal characters"):
            LLMFitSettings(sha256=digest)

    @pytest.mark.parametrize("digest", ["", "a" * 63, "g" * 64, "sha256:" + "a" * 64])
    def test_llamacpp_digest_must_be_sha256(self, digest: str) -> None:
        with pytest.raises(ValidationError, match="64 hexadecimal characters"):
            ProvisioningSettings(llamacpp_sha256=digest)

    def test_custom_driver_version_requires_explicit_digest(self) -> None:
        with pytest.raises(ValidationError, match="nvidia_driver_sha256"):
            ProvisioningSettings(nvidia_driver_version="999.1")

        configured = ProvisioningSettings(
            nvidia_driver_version="999.1", nvidia_driver_sha256="b" * 64
        )
        assert configured.nvidia_driver_sha256 == "b" * 64

    def test_custom_llmfit_version_requires_explicit_digest(self) -> None:
        with pytest.raises(ValidationError, match="llmfit.sha256"):
            LLMFitSettings(version="2.0.0")

        configured = LLMFitSettings(version="2.0.0", sha256="b" * 64)
        assert configured.sha256 == "b" * 64

    def test_custom_llamacpp_version_requires_explicit_digest(self) -> None:
        with pytest.raises(ValidationError, match="llamacpp_sha256"):
            ProvisioningSettings(llamacpp_version="b12345")

        configured = ProvisioningSettings(
            llamacpp_version="b12345", llamacpp_sha256="b" * 64
        )
        assert configured.llamacpp_sha256 == "b" * 64

    @pytest.mark.parametrize(
        "version",
        ["10242", "v10242", "v0.4", "0.4.1", "v0.4.1-dev", "b0", "b1.2", "latest"],
    )
    def test_llamacpp_version_requires_upstream_tag(self, version: str) -> None:
        with pytest.raises(ValidationError, match=r"b<number>"):
            ProvisioningSettings(
                llamacpp_version=version,
                llamacpp_sha256="b" * 64,
            )

    @pytest.mark.parametrize("version", ["v0.5.0", "v1.10.2", "b11052"])
    def test_llamacpp_version_accepts_release_and_build_tags(
        self, version: str
    ) -> None:
        configured = ProvisioningSettings(
            llamacpp_version=version, llamacpp_sha256="b" * 64
        )
        assert configured.llamacpp_version == version

    @pytest.mark.parametrize(
        "url",
        [
            "ftp://downloads.example/llama-{version}.tar.gz",
            "https://user:secret@downloads.example/llama-{version}.tar.gz",
            "https://downloads.example/llama.tar.gz",
            "https://downloads.example/{version}/{version}/llama.tar.gz",
            "https://downloads.example/llama-{version!r}.tar.gz",
            "https://downloads.example/llama-{other}.tar.gz",
            "https://downloads.example/llama-{version}.tar.gz#fragment",
            "https://downloads.example/llama-{version}.tar.gz\ncommand",
        ],
    )
    def test_llamacpp_source_url_rejects_unsafe_templates(self, url: str) -> None:
        with pytest.raises(ValidationError, match="llamacpp_source_url"):
            ProvisioningSettings(llamacpp_source_url=url)

    @pytest.mark.parametrize("scheme", ["https", "http"])
    def test_llamacpp_source_url_accepts_verified_mirrors(self, scheme: str) -> None:
        settings = ProvisioningSettings(
            llamacpp_source_url=(
                f"{scheme}://mirror.example/llama/{{version}}/source.tar.gz"
            )
        )
        assert settings.llamacpp_source_download_url() == (
            f"{scheme}://mirror.example/llama/v0.4.1/source.tar.gz"
        )

    @pytest.mark.parametrize(
        "url",
        [
            "ftp://downloads.example/llmfit-{version}.tar.gz",
            "https://user:secret@downloads.example/llmfit-{version}.tar.gz",
            "https://downloads.example/llmfit.tar.gz",
            "https://downloads.example/llmfit-{version!r}.tar.gz",
            "https://downloads.example/llmfit-{other}.tar.gz",
            "https://downloads.example/llmfit-{version}.tar.gz#fragment",
            "https://downloads.example/llmfit-{version}.tar.gz\ncommand",
        ],
    )
    def test_llmfit_install_url_rejects_unsafe_templates(self, url: str) -> None:
        with pytest.raises(ValidationError, match="llmfit.install_url"):
            LLMFitSettings(install_url=url)

    def test_llmfit_install_url_accepts_repeated_version_fields(self) -> None:
        """The shipped default repeats {version} (release path + asset name)."""
        url = (
            "https://downloads.example/releases/v{version}/"
            "llmfit-v{version}-x86_64.tar.gz"
        )
        settings = LLMFitSettings(install_url=url)

        assert settings.install_url.format(version=settings.version) == (
            "https://downloads.example/releases/v1.1.6/llmfit-v1.1.6-x86_64.tar.gz"
        )

    @pytest.mark.parametrize("scheme", ["https", "http"])
    def test_llmfit_install_url_accepts_verified_mirrors(self, scheme: str) -> None:
        settings = LLMFitSettings(
            install_url=f"{scheme}://mirror.example/releases/{{version}}/llmfit.tar.gz"
        )
        assert settings.install_url.startswith(f"{scheme}://")


class TestProvisioningResourceLimits:
    @pytest.mark.parametrize(
        "field",
        [
            "max_concurrent_provisions",
            "log_max_entries_per_host",
            "log_max_bytes_per_host",
            "log_max_entry_bytes",
            "log_max_completed_hosts",
            "llamacpp_fit_target_mib",
        ],
    )
    def test_provisioning_resource_limits_reject_zero(self, field: str) -> None:
        with pytest.raises(ValidationError):
            ProvisioningSettings(**{field: 0})

    def test_log_entry_limit_cannot_exceed_host_budget(self) -> None:
        with pytest.raises(
            ValidationError,
            match="log_max_entry_bytes must not exceed",
        ):
            ProvisioningSettings(
                log_max_bytes_per_host=100,
                log_max_entry_bytes=101,
            )


class TestSSHAndProvisioningAreNotBaseSettings:
    def test_ssh_settings_is_base_model_not_base_settings(self) -> None:
        assert not issubclass(SSHSettings, BaseSettings)
        assert issubclass(SSHSettings, BaseModel)

    def test_provisioning_settings_is_base_model_not_base_settings(self) -> None:
        assert not issubclass(ProvisioningSettings, BaseSettings)
        assert issubclass(ProvisioningSettings, BaseModel)


class TestDefaultQUADSSettings:
    def test_base_url_is_none(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.quads.base_url is None

    def test_timeout_is_10(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.quads.timeout == 10.0

    def test_server_timezone_is_none_while_disabled(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.quads.server_timezone is None


class TestEnvVarOverrideQUADSBaseUrl:
    def test_env_var_override_quads_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", "America/New_York")
        settings = Settings(_env_file=None)
        assert settings.quads.base_url == "http://quads.example.com"
        assert settings.quads.server_timezone == "America/New_York"

    def test_enabled_quads_requires_server_timezone(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.delenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", raising=False)

        with pytest.raises(ValidationError, match="server_timezone is required"):
            Settings(_env_file=None)

    def test_unknown_quads_server_timezone_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="known IANA timezone"):
            QUADSSettings(
                base_url="http://quads.example.com",
                server_timezone="Mars/Olympus_Mons",
            )

    def test_stale_bound_under_two_poll_intervals_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", "America/New_York")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "300")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__STALE_AFTER_SECONDS", "599")
        # Ambient deployment env must not decide whether the rule applies.
        monkeypatch.setenv("INFERENCE_PROXY_PLACEMENT__ENABLED", "true")

        with pytest.raises(ValidationError, match="at least twice quads.poll_interval"):
            Settings(_env_file=None)

    def test_stale_bound_of_exactly_two_poll_intervals_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", "America/New_York")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "300")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__STALE_AFTER_SECONDS", "600")
        monkeypatch.setenv("INFERENCE_PROXY_PLACEMENT__ENABLED", "true")

        assert Settings(_env_file=None).quads.stale_after_seconds == 600

    def test_a_longer_poll_interval_needs_a_longer_stale_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Raising the poll interval alone can invalidate the default bound."""
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", "America/New_York")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "600")
        monkeypatch.setenv("INFERENCE_PROXY_PLACEMENT__ENABLED", "true")
        with pytest.raises(ValidationError, match="1200s for a 600s poll interval"):
            Settings(_env_file=None)
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__STALE_AFTER_SECONDS", "1200")
        assert Settings(_env_file=None).quads.stale_after_seconds == 1200

    def test_a_longer_poll_interval_without_placement_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only placement reads the bound, so an opted-out deployment may tune."""
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", "America/New_York")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "600")
        monkeypatch.setenv("INFERENCE_PROXY_PLACEMENT__ENABLED", "false")

        settings = Settings(_env_file=None)
        assert settings.quads.base_url == "http://quads.example.com"
        assert settings.placement.enabled is False
        assert settings.quads.poll_interval == 600

    def test_a_longer_poll_interval_without_quads_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No QUADS means no poller and no placement, so the bound is unused."""
        monkeypatch.delenv("INFERENCE_PROXY_QUADS__BASE_URL", raising=False)
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "600")

        settings = Settings(_env_file=None)
        assert settings.quads.base_url is None
        assert settings.quads.poll_interval == 600

    def test_poll_interval_must_be_positive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "0")

        with pytest.raises(ValidationError, match="poll_interval"):
            Settings(_env_file=None)

    def test_schedule_check_interval_must_be_positive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The enforcer sleeps this long between checks, like the poller."""
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SCHEDULE_CHECK_INTERVAL", "0")

        with pytest.raises(ValidationError, match="schedule_check_interval"):
            Settings(_env_file=None)

    def test_schedule_lookahead_hours_must_be_positive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Whole hours only: zero is not a window anyone can be free for."""
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SCHEDULE_LOOKAHEAD_HOURS", "0")

        with pytest.raises(ValidationError, match="schedule_lookahead_hours"):
            Settings(_env_file=None)

    def test_stale_bound_has_an_absolute_floor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Below a minute the bound is not a bound, whatever the poll cadence."""
        monkeypatch.setenv(
            "INFERENCE_PROXY_QUADS__BASE_URL", "http://quads.example.com"
        )
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__SERVER_TIMEZONE", "America/New_York")
        # A short interval keeps the 2x interlock satisfied, so only the
        # absolute floor can reject this.
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__POLL_INTERVAL", "10")
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__STALE_AFTER_SECONDS", "59")

        with pytest.raises(ValidationError, match="greater than or equal to 60"):
            Settings(_env_file=None)


class TestEnvVarOverrideQUADSTimeout:
    def test_env_var_override_quads_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_QUADS__TIMEOUT", "5.0")
        settings = Settings(_env_file=None)
        assert settings.quads.timeout == 5.0


class TestQUADSSettingsIsNotBaseSettings:
    def test_quads_settings_is_base_model_not_base_settings(self) -> None:
        assert not issubclass(QUADSSettings, BaseSettings)
        assert issubclass(QUADSSettings, BaseModel)


class TestDefaultRedfishSettings:
    def test_bmc_username_is_none(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.bmc_username is None

    def test_bmc_password_is_none(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.bmc_password is None

    def test_bmc_host_template(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.bmc_host_template == "mgmt-{hostname}"

    def test_system_id(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.system_id == "1"

    def test_connect_timeout(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.connect_timeout == 10.0

    def test_read_timeout(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.read_timeout == 60.0

    def test_power_poll_timeout(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.power_poll_timeout == 60.0

    def test_power_poll_interval(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.power_poll_interval == 5.0

    def test_verify_ssl_is_false(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.redfish.verify_ssl is False


class TestEnvVarOverrideRedfishBmcUsername:
    def test_env_var_override_redfish_bmc_username(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_REDFISH__BMC_USERNAME", "admin")
        monkeypatch.setenv("INFERENCE_PROXY_REDFISH__BMC_PASSWORD", "secret123")
        settings = Settings(_env_file=None)
        assert settings.redfish.bmc_username == "admin"


class TestEnvVarOverrideRedfishBmcPassword:
    def test_env_var_override_redfish_bmc_password(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_REDFISH__BMC_USERNAME", "admin")
        monkeypatch.setenv("INFERENCE_PROXY_REDFISH__BMC_PASSWORD", "secret123")
        settings = Settings(_env_file=None)
        assert settings.redfish.bmc_password is not None
        assert settings.redfish.bmc_password.get_secret_value() == "secret123"


class TestEnvVarOverrideRedfishBmcHostTemplate:
    def test_env_var_override_redfish_bmc_host_template(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "INFERENCE_PROXY_REDFISH__BMC_HOST_TEMPLATE", "bmc-{hostname}.mgmt"
        )
        settings = Settings(_env_file=None)
        assert settings.redfish.bmc_host_template == "bmc-{hostname}.mgmt"


class TestRedfishSettingsSecretStr:
    def test_repr_does_not_contain_password(self) -> None:
        rs = RedfishSettings(
            bmc_username="admin",
            bmc_password=SecretStr("hunter2"),
        )
        assert "hunter2" not in repr(rs)

    def test_model_dump_masks_password(self) -> None:
        rs = RedfishSettings(
            bmc_username="admin",
            bmc_password=SecretStr("hunter2"),
        )
        dumped = rs.model_dump()
        assert dumped["bmc_password"] != "hunter2"


@pytest.mark.parametrize(
    ("values", "missing_field"),
    [
        ({"bmc_username": "admin"}, "bmc_password"),
        ({"bmc_password": SecretStr("secret")}, "bmc_username"),
    ],
)
def test_redfish_partial_config_rejected(
    values: dict[str, object],
    missing_field: str,
) -> None:
    with pytest.raises(ValidationError, match=missing_field):
        RedfishSettings.model_validate(values)


class TestRedfishBmcCredentials:
    def test_parses_labs_and_hosts(self) -> None:
        rs = RedfishSettings.model_validate(
            {
                "bmc_username": "root",
                "bmc_password": SecretStr("mypass1"),
                "bmc_credentials": {
                    "labs": {
                        "rdu2.scalelab": {"username": "root", "password": "mypass1"},
                    },
                    "hosts": {
                        "a20-h10-000-r670.rdu2.scalelab.example.com": {
                            "username": "root",
                            "password": "mypass3",
                        },
                    },
                },
            }
        )
        lab = rs.bmc_credentials.labs["rdu2.scalelab"]
        assert lab.username == "root"
        assert lab.password.get_secret_value() == "mypass1"
        host = rs.bmc_credentials.hosts["a20-h10-000-r670.rdu2.scalelab.example.com"]
        assert host.password.get_secret_value() == "mypass3"

    def test_password_is_secret(self) -> None:
        rs = RedfishSettings.model_validate(
            {
                "bmc_username": "root",
                "bmc_password": SecretStr("default-bmc-secret"),
                "bmc_credentials": {
                    "labs": {
                        "rdu2.scalelab": {
                            "username": "root",
                            "password": "lab-override-secret",
                        }
                    }
                },
            }
        )
        rendered = repr(rs)
        # Guards the nested BmcCredential.password specifically: a distinctive
        # override value must be masked, so the test fails if it stops being a
        # SecretStr even though the default password is still masked.
        assert "lab-override-secret" not in rendered
        assert "default-bmc-secret" not in rendered

    def test_overrides_require_default_credentials(self) -> None:
        with pytest.raises(ValidationError, match="bmc_credentials requires"):
            RedfishSettings.model_validate(
                {
                    "bmc_credentials": {
                        "labs": {"rdu2.scalelab": {"username": "root", "password": "x"}}
                    }
                }
            )

    def test_default_is_empty(self) -> None:
        rs = RedfishSettings()
        assert rs.bmc_credentials.labs == {}
        assert rs.bmc_credentials.hosts == {}

    def test_keys_are_normalized(self) -> None:
        rs = RedfishSettings.model_validate(
            {
                "bmc_username": "root",
                "bmc_password": SecretStr("mypass1"),
                "bmc_credentials": {
                    "labs": {" RDU2.Scalelab ": {"username": "root", "password": "x"}},
                    "hosts": {
                        "A20-H10-000-R670.RDU2.SCALELAB.EXAMPLE.COM.": {
                            "username": "root",
                            "password": "y",
                        }
                    },
                },
            }
        )
        assert list(rs.bmc_credentials.labs) == ["rdu2.scalelab"]
        assert list(rs.bmc_credentials.hosts) == [
            "a20-h10-000-r670.rdu2.scalelab.example.com"
        ]

    @pytest.mark.parametrize(
        ("key", "match"),
        [
            ("", "must not be empty"),
            ("  ", "must not be empty"),
            (".rdu2.scalelab", "starts with a dot"),
            ("rdu2.scalelab.", "ends with a dot"),
        ],
        ids=["empty", "blank", "leading-dot", "trailing-dot"],
    )
    def test_lab_key_that_can_never_match_is_rejected(
        self, key: str, match: str
    ) -> None:
        with pytest.raises(ValidationError, match=match):
            RedfishSettings.model_validate(
                {
                    "bmc_username": "root",
                    "bmc_password": SecretStr("mypass1"),
                    "bmc_credentials": {
                        "labs": {key: {"username": "root", "password": "x"}}
                    },
                }
            )

    def test_case_duplicate_keys_are_rejected(self) -> None:
        with pytest.raises(
            ValidationError, match="duplicates 'rdu2.scalelab' after normalization"
        ):
            RedfishSettings.model_validate(
                {
                    "bmc_username": "root",
                    "bmc_password": SecretStr("mypass1"),
                    "bmc_credentials": {
                        "labs": {
                            "rdu2.scalelab": {"username": "root", "password": "x"},
                            "RDU2.SCALELAB": {"username": "root", "password": "y"},
                        }
                    },
                }
            )

    def test_host_key_with_leading_dot_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="starts with a dot"):
            RedfishSettings.model_validate(
                {
                    "bmc_username": "root",
                    "bmc_password": SecretStr("mypass1"),
                    "bmc_credentials": {
                        "hosts": {
                            ".a20.example.com": {"username": "root", "password": "x"}
                        }
                    },
                }
            )


class TestModelMetadataSettings:
    def test_keys_are_stripped_and_case_is_preserved(self) -> None:
        settings = ModelMetadataSettings.model_validate(
            {
                "models": {
                    " glm-flash ": {"display_name": "GLM"},
                    "GLM-Flash": {"display_name": "GLM caps"},
                }
            }
        )
        assert list(settings.models) == ["glm-flash", "GLM-Flash"]
        assert settings.models["glm-flash"].display_name == "GLM"

    @pytest.mark.parametrize("key", ["", "   "], ids=["empty", "blank"])
    def test_key_that_can_never_match_is_rejected(self, key: str) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            ModelMetadataSettings.model_validate({"models": {key: {}}})

    def test_duplicate_after_trim_is_rejected(self) -> None:
        with pytest.raises(
            ValidationError, match="duplicates 'glm-flash' after trimming"
        ):
            ModelMetadataSettings.model_validate(
                {
                    "models": {
                        "glm-flash": {"display_name": "one"},
                        " glm-flash ": {"display_name": "two"},
                    }
                }
            )

    def test_unknown_setting_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ModelMetadataSettings.model_validate(
                {"modles": {"glm-flash": {"display_name": "GLM"}}}
            )

    def test_unknown_entry_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ModelMetadataEntry.model_validate({"display_nam": "GLM"})

    def test_reasoning_levels_are_trimmed(self) -> None:
        entry = ModelMetadataEntry.model_validate(
            {
                "supported_reasoning_levels": [" low ", "max"],
                "default_reasoning_level": " max ",
            }
        )
        assert entry.supported_reasoning_levels == ["low", "max"]
        assert entry.default_reasoning_level == "max"

    @pytest.mark.parametrize("level", ["", "   "], ids=["empty", "blank"])
    def test_blank_supported_reasoning_level_is_rejected(self, level: str) -> None:
        with pytest.raises(ValidationError, match="must be non-empty"):
            ModelMetadataEntry.model_validate({"supported_reasoning_levels": [level]})

    def test_duplicate_supported_reasoning_level_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must be unique"):
            ModelMetadataEntry.model_validate(
                {"supported_reasoning_levels": ["low", " low "]}
            )

    def test_overlong_supported_reasoning_level_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at most 32 characters"):
            ModelMetadataEntry.model_validate(
                {"supported_reasoning_levels": ["x" * 33]}
            )

    @pytest.mark.parametrize("level", ["", "   "], ids=["empty", "blank"])
    def test_blank_default_reasoning_level_is_rejected(self, level: str) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            ModelMetadataEntry.model_validate({"default_reasoning_level": level})

    def test_default_reasoning_level_must_be_supported(self) -> None:
        with pytest.raises(ValidationError, match="must be one of"):
            ModelMetadataEntry.model_validate(
                {
                    "supported_reasoning_levels": ["low", "max"],
                    "default_reasoning_level": "high",
                }
            )

    def test_default_reasoning_level_without_supported_list_is_allowed(self) -> None:
        entry = ModelMetadataEntry.model_validate({"default_reasoning_level": "max"})
        assert entry.default_reasoning_level == "max"

    def test_input_modalities_are_trimmed(self) -> None:
        entry = ModelMetadataEntry.model_validate(
            {"input_modalities": [" text ", "image"]}
        )
        assert entry.input_modalities == ["text", "image"]

    def test_empty_input_modalities_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least 1 item"):
            ModelMetadataEntry.model_validate({"input_modalities": []})

    @pytest.mark.parametrize("item", ["", "   "], ids=["empty", "blank"])
    def test_blank_input_modality_is_rejected(self, item: str) -> None:
        with pytest.raises(ValidationError, match="must be non-empty"):
            ModelMetadataEntry.model_validate({"input_modalities": [item]})

    def test_duplicate_input_modality_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must be unique"):
            ModelMetadataEntry.model_validate({"input_modalities": ["text", " text "]})

    def test_unknown_input_modality_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ModelMetadataEntry.model_validate(
                {"input_modalities": ["text", "hologram"]}
            )


@pytest.mark.parametrize(
    "template",
    [
        "mgmt-static",
        "{hostname}-{hostname}",
        "mgmt-{other}",
        "mgmt-{hostname!r}",
        "mgmt-{hostname:>10}",
        "https://mgmt-{hostname}",
        "mgmt-{hostname}:443",
        "mgmt-{hostname}/redfish",
        "mgmt-{hostname}?target=other",
        "mgmt-{hostname}#fragment",
        "mgmt-{hostname",
    ],
)
def test_bmc_host_template_validation_matrix_rejects_unsafe(
    template: str,
) -> None:
    with pytest.raises(ValidationError, match="bmc_host_template"):
        RedfishSettings(bmc_host_template=template)


@pytest.mark.parametrize(
    "template",
    [
        "mgmt-{hostname}",
        "bmc-{hostname}.lab.example.com",
        "{hostname}.bmc.example.com",
    ],
)
def test_bmc_host_template_validation_matrix_accepts_plain_hostname(
    template: str,
) -> None:
    assert RedfishSettings(bmc_host_template=template).bmc_host_template == template


class TestRedfishSettingsIsNotBaseSettings:
    def test_redfish_settings_is_base_model_not_base_settings(self) -> None:
        assert not issubclass(RedfishSettings, BaseSettings)
        assert issubclass(RedfishSettings, BaseModel)


class TestSettingsIsBaseSettings:
    def test_settings_is_base_settings(self) -> None:
        assert issubclass(Settings, BaseSettings)


class TestHuggingFaceSettings:
    def test_cache_dir_required(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("INFERENCE_PROXY_HUGGINGFACE__CACHE_DIR", raising=False)
        with pytest.raises(ValidationError, match="huggingface"):
            Settings(_env_file=None)

    def test_api_token_optional(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_HUGGINGFACE__CACHE_DIR", "/data/hf")
        monkeypatch.delenv("INFERENCE_PROXY_HUGGINGFACE__API_TOKEN", raising=False)
        settings = Settings(_env_file=None)
        assert settings.huggingface.api_token is None

    def test_nfs_export_optional_for_proxy_only_deployment(self) -> None:
        settings = HuggingFaceSettings(cache_dir="/data/huggingface")

        assert settings.nfs_export is None
        assert settings.shared_root is None

    def test_cache_paths_resolve_to_same_export(self) -> None:
        settings = Settings(
            admin=AdminSettings(
                username="operator", password=SecretStr("admin-secret")
            ),
            huggingface=HuggingFaceSettings(
                cache_dir="/data/huggingface/hub",
                nfs_export="storage.example:/exports/huggingface",
                shared_root="/data/huggingface",
            ),
            provisioning=ProvisioningSettings(nfs_mount_point="/srv/hf-cache"),
        )

        assert settings.huggingface.cache_dir == "/data/huggingface/hub"
        assert settings.huggingface.shared_root == "/data/huggingface"
        assert settings.provisioning.nfs_mount_point == "/srv/hf-cache"
        assert settings.huggingface.nfs_export == (
            "storage.example:/exports/huggingface"
        )

    @pytest.mark.parametrize("value", ["", "   "])
    def test_explicit_empty_nfs_export_rejected(self, value: str) -> None:
        with pytest.raises(ValidationError, match="nfs_export must not be empty"):
            HuggingFaceSettings(cache_dir="/data/huggingface", nfs_export=value)

    @pytest.mark.parametrize("value", ["", "   "])
    def test_explicit_empty_shared_root_rejected(self, value: str) -> None:
        with pytest.raises(ValidationError, match="shared_root must not be empty"):
            HuggingFaceSettings(cache_dir="/data/huggingface", shared_root=value)

    def test_shared_root_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_HUGGINGFACE__CACHE_DIR", "/data/hf/hub")
        monkeypatch.setenv("INFERENCE_PROXY_HUGGINGFACE__SHARED_ROOT", "/data/hf")

        settings = Settings(_env_file=None)

        assert settings.huggingface.shared_root == "/data/hf"

    def test_api_token_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_HUGGINGFACE__CACHE_DIR", "/data/hf")
        monkeypatch.setenv("INFERENCE_PROXY_HUGGINGFACE__API_TOKEN", "hf_test123")
        settings = Settings(_env_file=None)
        assert settings.huggingface.api_token is not None
        assert settings.huggingface.api_token.get_secret_value() == "hf_test123"


class TestHuggingFaceSettingsIsNotBaseSettings:
    def test_huggingface_settings_is_base_model_not_base_settings(self) -> None:
        assert not issubclass(HuggingFaceSettings, BaseSettings)
        assert issubclass(HuggingFaceSettings, BaseModel)


def test_env_example_covers_every_application_setting_exactly_once() -> None:
    """Keep the shipped environment inventory synchronized with Settings."""
    expected: set[str] = set()
    for group_name, group_field in Settings.model_fields.items():
        model = group_field.annotation
        assert isinstance(model, type)
        assert issubclass(model, BaseModel)
        expected.update(
            f"INFERENCE_PROXY_{group_name.upper()}__{field_name.upper()}"
            for field_name in model.model_fields
        )

    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    occurrences = re.findall(
        r"(?m)^\s*#?\s*(INFERENCE_PROXY_[A-Z0-9_]+)=",
        env_example.read_text(),
    )

    assert len(occurrences) == len(set(occurrences)), "duplicate .env.example entry"
    assert set(occurrences) == expected


class TestOAuthSettings:
    def test_defaults_to_disabled(self) -> None:
        oauth = OAuthSettings()

        assert oauth.enabled is False
        assert oauth.allowed_domains == []
        assert oauth.client_id is None

    def test_enabled_requires_full_credential_triple(self) -> None:
        oauth = OAuthSettings(
            client_id="123.apps.googleusercontent.com",
            client_secret=SecretStr("secret"),
            redirect_uri="https://proxy.example.com/auth/callback",
        )

        assert oauth.enabled is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"client_id": "abc"},
            {"client_secret": SecretStr("s")},
            {"redirect_uri": "https://host/auth/callback"},
            {
                "client_id": "abc",
                "client_secret": SecretStr("s"),
            },
            {
                "client_id": "abc",
                "redirect_uri": "https://host/auth/callback",
            },
            {
                "client_secret": SecretStr("s"),
                "redirect_uri": "https://host/auth/callback",
            },
        ],
    )
    def test_partial_credentials_rejected(self, kwargs: dict[str, str]) -> None:
        with pytest.raises(ValidationError, match="configured together"):
            OAuthSettings(**kwargs)

    def test_blank_client_id_treated_as_unset(self) -> None:
        oauth = OAuthSettings(client_id="   ")

        assert oauth.client_id is None
        assert oauth.enabled is False

    def test_blank_client_secret_treated_as_unset(self) -> None:
        oauth = OAuthSettings(client_secret=SecretStr(""))
        blank_secret = OAuthSettings(client_secret=SecretStr("   "))

        assert oauth.client_secret is None
        assert oauth.enabled is False
        assert blank_secret.client_secret is None
        assert blank_secret.enabled is False

    @pytest.mark.parametrize("value", ["", "   "])
    def test_blank_client_secret_str_treated_as_unset(self, value: str) -> None:
        oauth = OAuthSettings(client_secret=value)

        assert oauth.client_secret is None
        assert oauth.enabled is False

    def test_blank_secret_with_other_credentials_rejected(self) -> None:
        with pytest.raises(ValidationError, match="configured together"):
            OAuthSettings(
                client_id="abc",
                client_secret=SecretStr("  "),
                redirect_uri="https://host/auth/callback",
            )

    @pytest.mark.parametrize(
        "bad_uri",
        [
            "ftp://host/auth/callback",
            "https://user:pass@host/auth/callback",
            "https://host/auth/callback#frag",
            "/relative",
            "https://",
            "https://host/\x07",
        ],
    )
    def test_redirect_uri_must_be_clean_http_url(self, bad_uri: str) -> None:
        with pytest.raises(ValidationError, match="redirect_uri"):
            OAuthSettings(
                client_id="abc",
                client_secret=SecretStr("s"),
                redirect_uri=bad_uri,
            )

    def test_allowed_domains_load_from_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_OAUTH__ALLOWED_DOMAINS", '["example.com"]')

        settings = Settings(_env_file=None)

        assert settings.oauth.allowed_domains == ["example.com"]


class TestAuthSettings:
    def test_defaults(self) -> None:
        auth = AuthSettings()

        assert auth.enforce_api_tokens is False
        assert auth.require_email_verification is True
        assert auth.session_secret is None
        assert auth.session_cookie == "qiip_session"
        assert auth.session_ttl_seconds == 43_200
        assert auth.db_path == Path("data/qiip.db")
        assert auth.sso_whitelist_url is None
        assert auth.enforce_sso_whitelist is False
        assert auth.sso_whitelist_poll_interval == "hourly"
        assert auth.sso_whitelist_poll_time is None
        assert auth.sso_whitelist_cache_file is None
        assert auth.sso_whitelist_extra_users == []
        assert auth.sso_whitelist_extra_domains == []

    def test_invalid_session_cookie_name_rejected(self) -> None:
        with pytest.raises(ValidationError, match="session_cookie"):
            AuthSettings(session_cookie="bad cookie name;x")

    def test_session_secret_is_masked(self) -> None:
        auth = AuthSettings(session_secret=SecretStr("hush"))

        assert "hush" not in repr(auth)
        assert auth.model_dump()["session_secret"] != "hush"

    def test_sso_whitelist_url_must_be_https(self) -> None:
        with pytest.raises(ValidationError, match="HTTPS"):
            AuthSettings(sso_whitelist_url="http://allowlist.example.com/users.json")

        with pytest.raises(ValidationError, match="HTTPS"):
            AuthSettings(sso_whitelist_url="ftp://host/list.json")

    def test_sso_whitelist_url_rejects_credentials_and_fragment(self) -> None:
        with pytest.raises(ValidationError, match="credentials"):
            AuthSettings(sso_whitelist_url="https://user:pass@host/list.json")

        with pytest.raises(ValidationError, match="fragment"):
            AuthSettings(sso_whitelist_url="https://host/list.json#frag")

    def test_sso_whitelist_url_rejects_non_public_ip_host(self) -> None:
        for url in (
            "https://127.0.0.1/list.json",
            "https://10.0.0.5/list.json",
            "https://169.254.169.254/list.json",
        ):
            with pytest.raises(ValidationError, match="private"):
                AuthSettings(sso_whitelist_url=url)

        for url in (
            "https://localhost/list.json",
            "https://svc.localhost/list.json",
        ):
            with pytest.raises(ValidationError, match="localhost"):
                AuthSettings(sso_whitelist_url=url)

        assert (
            AuthSettings(
                sso_whitelist_url="https://allowlist.example.com/list.json"
            ).sso_whitelist_url
            == "https://allowlist.example.com/list.json"
        )

    def test_sso_whitelist_poll_time_validated(self) -> None:
        with pytest.raises(ValidationError, match="HH:MM"):
            AuthSettings(sso_whitelist_poll_time="25:00")
        with pytest.raises(ValidationError, match="HH:MM"):
            AuthSettings(sso_whitelist_poll_time="5am")

        assert (
            AuthSettings(
                sso_whitelist_poll_interval="daily",
                sso_whitelist_poll_time="05:00",
            ).sso_whitelist_poll_time
            == "05:00"
        )

    def test_sso_whitelist_daily_requires_time(self) -> None:
        with pytest.raises(ValidationError, match="poll_time"):
            AuthSettings(sso_whitelist_poll_interval="daily")

    def test_sso_whitelist_hourly_rejects_time(self) -> None:
        with pytest.raises(ValidationError, match="daily"):
            AuthSettings(
                sso_whitelist_poll_interval="hourly",
                sso_whitelist_poll_time="05:00",
            )

    def test_sso_whitelist_extra_users_must_be_emails(self) -> None:
        with pytest.raises(ValidationError, match="emails"):
            AuthSettings(sso_whitelist_extra_users=["not-an-email"])
        with pytest.raises(ValidationError, match="emails"):
            AuthSettings(sso_whitelist_extra_users=["a @b.com"])

        auth = AuthSettings(
            sso_whitelist_extra_users=[" Alice@example.com ", "bob@other.com"]
        )
        assert auth.sso_whitelist_extra_users == ["alice@example.com", "bob@other.com"]

    def test_sso_whitelist_extra_domains_must_be_plain(self) -> None:
        with pytest.raises(ValidationError, match="domains"):
            AuthSettings(sso_whitelist_extra_domains=["user@example.com"])
        with pytest.raises(ValidationError, match="domains"):
            AuthSettings(sso_whitelist_extra_domains=["  "])
        with pytest.raises(ValidationError, match="domains"):
            AuthSettings(sso_whitelist_extra_domains=["exa mple.com"])

        auth = AuthSettings(sso_whitelist_extra_domains=[" Example.com "])
        assert auth.sso_whitelist_extra_domains == ["Example.com"]


class TestSSOWhitelistRootValidators:
    def test_enforce_requires_url(self) -> None:
        settings = Settings(
            admin=AdminSettings(username="u", password=SecretStr("p")),
            huggingface=HuggingFaceSettings(cache_dir="/tmp/hf"),
        )
        enforced = settings.model_copy(
            deep=True,
            update={
                "auth": settings.auth.model_copy(update={"enforce_sso_whitelist": True})
            },
        )

        with pytest.raises(ValidationError, match="sso_whitelist_url"):
            Settings(
                admin=settings.admin,
                huggingface=settings.huggingface,
                auth=enforced.auth,
            )

    def test_url_requires_enforcement(self) -> None:
        settings = Settings(
            admin=AdminSettings(username="u", password=SecretStr("p")),
            huggingface=HuggingFaceSettings(cache_dir="/tmp/hf"),
        )
        with_url = settings.model_copy(
            deep=True,
            update={
                "auth": settings.auth.model_copy(
                    update={
                        "sso_whitelist_url": "https://host/list.json",
                    }
                )
            },
        )

        with pytest.raises(ValidationError, match="enforce_sso_whitelist"):
            Settings(
                admin=settings.admin,
                huggingface=settings.huggingface,
                auth=with_url.auth,
            )

    def test_paired_settings_valid(self) -> None:
        settings = Settings(
            admin=AdminSettings(username="u", password=SecretStr("p")),
            huggingface=HuggingFaceSettings(cache_dir="/tmp/hf"),
            auth=AuthSettings(
                session_secret=SecretStr("cookie-secret"),
                sso_whitelist_url="https://host/list.json",
                enforce_sso_whitelist=True,
            ),
        )

        assert settings.auth.enforce_sso_whitelist is True


class TestAuthRootValidators:
    _OAUTH_ENV = {
        "INFERENCE_PROXY_OAUTH__CLIENT_ID": "123.apps.googleusercontent.com",
        "INFERENCE_PROXY_OAUTH__CLIENT_SECRET": "s3cret",
        "INFERENCE_PROXY_OAUTH__REDIRECT_URI": "https://proxy.example.com/auth/callback",
    }

    def test_oauth_requires_session_secret(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for key, value in self._OAUTH_ENV.items():
            monkeypatch.setenv(key, value)

        with pytest.raises(ValidationError, match="session_secret"):
            Settings(_env_file=None)

    def test_oauth_and_session_secret_is_valid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for key, value in self._OAUTH_ENV.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("INFERENCE_PROXY_AUTH__SESSION_SECRET", "cookie-secret")

        settings = Settings(_env_file=None)

        assert settings.oauth.enabled is True
        assert settings.auth.session_secret is not None

    def test_enforce_api_tokens_requires_oauth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_AUTH__ENFORCE_API_TOKENS", "true")

        with pytest.raises(ValidationError, match="enforce_api_tokens"):
            Settings(_env_file=None)

    def test_enforce_api_tokens_valid_with_oauth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for key, value in self._OAUTH_ENV.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("INFERENCE_PROXY_AUTH__SESSION_SECRET", "cookie-secret")
        monkeypatch.setenv("INFERENCE_PROXY_AUTH__ENFORCE_API_TOKENS", "true")

        settings = Settings(_env_file=None)

        assert settings.auth.enforce_api_tokens is True


class TestAdminFullAccessSetting:
    """admin_only_tokens_full_access validation (RFE #107)."""

    def test_valid_emails_accepted_and_stripped(self) -> None:
        auth = AuthSettings(
            admin_only_tokens_full_access=[" Ops@example.com ", "alice@example.com"]
        )
        assert auth.admin_only_tokens_full_access == [
            "ops@example.com",
            "alice@example.com",
        ]

    def test_invalid_entries_rejected(self) -> None:
        for bad in ("not-an-email", "a @b.com", ""):
            with pytest.raises(ValidationError, match="full_access"):
                AuthSettings(admin_only_tokens_full_access=[bad])

    def test_default_is_empty(self) -> None:
        assert AuthSettings().admin_only_tokens_full_access == []


class TestAdminFullAccessByIssuerSetting:
    """admin_only_tokens_full_access_by_issuer validation (review #231)."""

    def test_default_is_empty(self) -> None:
        assert AuthSettings().admin_only_tokens_full_access_by_issuer == {}

    def test_issuer_and_emails_normalized(self) -> None:
        auth = AuthSettings(
            admin_only_tokens_full_access_by_issuer={
                " https://local.oidc/ ": [" Ops@example.com ", "alice@example.com"],
            }
        )
        assert auth.admin_only_tokens_full_access_by_issuer == {
            "https://local.oidc/": ["ops@example.com", "alice@example.com"],
        }

    def test_bad_issuer_keys_rejected(self) -> None:
        for bad in ("", "  ", "not a url", "example.com", "ftp://example.com"):
            with pytest.raises(ValidationError, match="issuer"):
                AuthSettings(admin_only_tokens_full_access_by_issuer={bad: ["a@b.com"]})

    def test_bad_emails_rejected(self) -> None:
        with pytest.raises(ValidationError, match="full_access"):
            AuthSettings(
                admin_only_tokens_full_access_by_issuer={
                    "https://local.oidc/": ["not-an-email"],
                }
            )


class TestSSOWhitelistDefaultDomain:
    """sso_whitelist_default_domain validation (RFE)."""

    def test_valid_domain_normalized(self) -> None:
        auth = AuthSettings(sso_whitelist_default_domain=" Example.COM ")
        assert auth.sso_whitelist_default_domain == "example.com"

    def test_unset_by_default(self) -> None:
        assert AuthSettings().sso_whitelist_default_domain is None

    def test_rejects_email_and_url_and_blank(self) -> None:
        for bad in ("a@b.com", "https://example.com", " ", ""):
            with pytest.raises(ValidationError, match="default_domain"):
                AuthSettings(sso_whitelist_default_domain=bad)


class TestPricingSettings:
    """Premium rate settings for token budget estimates (RFE #113)."""

    def test_defaults_match_sonnet_class_rates(self) -> None:
        pricing = PricingSettings()
        assert pricing.input_rate_per_mtok == 2.0
        assert pricing.output_rate_per_mtok == 10.0
        assert pricing.model_label == "claude-sonnet-5"

    def test_registered_on_root_settings(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.pricing.input_rate_per_mtok == 2.0
        assert settings.pricing.output_rate_per_mtok == 10.0

    def test_env_var_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_PROXY_PRICING__INPUT_RATE_PER_MTOK", "8.5")
        monkeypatch.setenv("INFERENCE_PROXY_PRICING__OUTPUT_RATE_PER_MTOK", "42.0")
        monkeypatch.setenv("INFERENCE_PROXY_PRICING__MODEL_LABEL", "gpt-neo-test")

        settings = Settings(_env_file=None)

        assert settings.pricing.input_rate_per_mtok == 8.5
        assert settings.pricing.output_rate_per_mtok == 42.0
        assert settings.pricing.model_label == "gpt-neo-test"

    def test_non_positive_rates_rejected(self) -> None:
        with pytest.raises(ValidationError, match="input_rate_per_mtok"):
            PricingSettings(input_rate_per_mtok=0)
        with pytest.raises(ValidationError, match="output_rate_per_mtok"):
            PricingSettings(output_rate_per_mtok=-1)

    def test_blank_model_label_rejected(self) -> None:
        with pytest.raises(ValidationError, match="model_label"):
            PricingSettings(model_label="  ")

    def test_is_base_model_not_base_settings(self) -> None:
        assert not issubclass(PricingSettings, BaseSettings)


@pytest.mark.parametrize(
    ("override", "expected"), [(None, True), ("false", False), ("true", True)]
)
def test_automatic_placement_default_and_environment_opt_out(
    monkeypatch: pytest.MonkeyPatch, override: str | None, expected: bool
) -> None:
    monkeypatch.delenv("INFERENCE_PROXY_PLACEMENT", raising=False)
    monkeypatch.delenv("INFERENCE_PROXY_PLACEMENT__ENABLED", raising=False)
    if override is not None:
        monkeypatch.setenv("INFERENCE_PROXY_PLACEMENT__ENABLED", override)

    settings = Settings(_env_file=None)

    assert settings.placement.enabled is expected
