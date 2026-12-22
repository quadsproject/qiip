"""Application settings via pydantic-settings.

Sub-models inherit from BaseModel (not BaseSettings) to ensure
nested env var resolution works correctly through the root Settings class.
Only the root Settings class inherits from BaseSettings.

Configuration sources (highest precedence first): init arguments,
``INFERENCE_PROXY_*`` environment variables, the modular YAML conf directory
(``INFERENCE_PROXY_CONF_DIR``, default ``conf/`` relative to the working
directory, mirroring the CWD-relative ``.env``), ``.env``, and the secrets
directory. YAML files are merged in sorted filename order.
"""

import ipaddress
import os
import re
from pathlib import Path
from string import Formatter
from typing import Literal, Self
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from inference_proxy.models.endpoint import (
    EndpointPolicy,
    EndpointValidationError,
    parse_endpoint,
)

DEFAULT_CONF_DIR = "conf"


class _MappingYamlConfigSettingsSource(YamlConfigSettingsSource):
    """YAML source that names a bad file and treats ``null`` as unset.

    ``null`` is deliberately not a value: dropping it lets the environment,
    ``.env``, or the built-in default still apply (YAML sits above ``.env``,
    so an explicit null would otherwise silently clobber a secret a host
    keeps in ``.env``). Applied recursively, so nested per-plugin config
    mappings and section values left as ``null`` behave as unset too.
    """

    def _strip_nulls(self, value: object) -> object:
        if isinstance(value, dict):
            return {
                key: self._strip_nulls(item)
                for key, item in value.items()
                if item is not None
            }
        return value

    def _read_file(self, file_path: Path) -> dict[str, object]:
        data = super()._read_file(file_path)
        if not isinstance(data, dict):
            raise ValueError(
                f"{file_path} must contain a YAML mapping at the top level"
            )
        stripped = self._strip_nulls(data)
        assert isinstance(stripped, dict)
        return stripped


def yaml_conf_files() -> list[Path]:
    """Return the sorted YAML files of the configured config directory.

    The directory comes from ``INFERENCE_PROXY_CONF_DIR`` (default ``conf/``
    relative to the working directory, mirroring QUADS' ``QUADS_CONF_DIR``).
    A missing directory is not an error: settings fall back to
    environment/defaults.
    """
    conf_dir = Path(os.environ.get("INFERENCE_PROXY_CONF_DIR") or DEFAULT_CONF_DIR)
    if not conf_dir.is_dir():
        return []
    return sorted(
        path
        for path in conf_dir.iterdir()
        if path.is_file() and path.suffix in {".yml", ".yaml"}
    )


DEFAULT_NVIDIA_DRIVER_VERSION = "580.126.09"
DEFAULT_NVIDIA_DRIVER_SHA256 = (
    "4cac53e48f8adff661d47c8788ed24059a248c9fd8098ceafd088a498986ec26"
)
DEFAULT_LLMFIT_VERSION = "1.1.6"
DEFAULT_LLMFIT_SHA256 = (
    "1e09232a128455596a2d348ab5893741d04b94aa6d924f1253462dc13304f7c6"
)
DEFAULT_LLAMACPP_VERSION = "v0.4.1"
DEFAULT_LLAMACPP_SHA256 = (
    "ef3d5b1907a391500ae11b5e61a8e2022e0deaac9790899cad9c4e02f03bfb9a"
)
DEFAULT_LLAMACPP_SOURCE_URL = (
    "https://github.com/ggml-org/llama.cpp/archive/refs/tags/{version}.tar.gz"
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
# Minimum node engine-log tail budget so the leading ``qiip_fit_plan:`` line
# (printed first by start-llamacpp.sh) survives raw-tail rotation and runtime
# verification succeeds.
_ENGINE_LOG_TAIL_MIN_BYTES = 262_144


def _validate_sha256(value: str, *, setting: str) -> str:
    normalized = value.strip().lower()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(f"{setting} must be exactly 64 hexadecimal characters")
    return normalized


def _clean_emails(value: list[str], setting: str) -> list[str]:
    """Strip, lowercase, and validate a configured email list."""
    cleaned: list[str] = []
    for item in value:
        normalized = item.strip().lower()
        if not normalized or any(
            ord(char) < 32 or char.isspace() for char in normalized
        ):
            raise ValueError(f"{setting} entries must be emails")
        if normalized.count("@") != 1:
            raise ValueError(f"{setting} entries must be emails")
        cleaned.append(normalized)
    return cleaned


class EtcdSettings(BaseModel):
    """etcd service discovery configuration."""

    endpoints: list[str] = ["http://localhost:2379"]
    node_prefix: str = "/nodes/"
    node_lease_ttl: int = Field(
        default=600,
        gt=300,
        description=(
            "Managed-node lease TTL in seconds; must outlive the documented "
            "five-minute gateway restart budget"
        ),
    )

    @field_validator("endpoints")
    @classmethod
    def endpoints_must_be_non_empty(cls, v: list[str]) -> list[str]:
        """Ensure at least one etcd endpoint is configured."""
        if not v:
            raise ValueError("At least one etcd endpoint must be configured")
        return v


class RoutingSettings(BaseModel):
    """Request routing and load balancing configuration."""

    max_attempts: int = Field(default=3, ge=1)
    timeout: int = 30
    allowed_endpoint_hosts: list[str] = Field(default_factory=lambda: ["localhost"])
    allowed_endpoint_networks: list[str] = Field(
        default_factory=lambda: ["127.0.0.0/8", "::1/128"]
    )
    allowed_endpoint_ports: list[int] = Field(default_factory=lambda: [8000])

    @model_validator(mode="after")
    def endpoint_allowlist_is_valid(self) -> Self:
        """Reject malformed endpoint trust rules during settings loading."""
        self.endpoint_policy()
        return self

    def endpoint_policy(self) -> EndpointPolicy:
        """Build the immutable endpoint policy used by discovery."""
        return EndpointPolicy.from_values(
            allowed_hosts=self.allowed_endpoint_hosts,
            allowed_networks=self.allowed_endpoint_networks,
            allowed_ports=self.allowed_endpoint_ports,
        )


class ProxySettings(BaseModel):
    """Proxy client configuration for httpx.AsyncClient.

    Timeouts are tuned for LLM inference: ``read_timeout`` defaults to
    120 s because first-token latency on large prompts can exceed 30 s.
    """

    connect_timeout: float = 5.0
    read_timeout: float = 120.0
    write_timeout: float = 10.0
    pool_timeout: float = 10.0
    max_connections: int = 100
    max_keepalive_connections: int = 20
    keepalive_expiry: int = 30


class ResilienceSettings(BaseModel):
    """Resilience configuration for circuit breakers and health checking.

    ``circuit_breaker_threshold``: consecutive failures before a circuit
    breaker trips to OPEN (per D-06, default 3).

    ``health_check_failure_threshold``: consecutive probe failures before
    marking a node UNHEALTHY (per D-03, default 3).

    ``health_check_interval``: seconds between health check probe cycles
    (default 30).
    """

    circuit_breaker_threshold: int = 3
    health_check_failure_threshold: int = 3
    health_check_interval: int = 30


class LoggingSettings(BaseModel):
    """Logging configuration."""

    json_output: bool = False
    level: str = "INFO"

    @field_validator("level", mode="before")
    @classmethod
    def level_is_supported(cls, value: object) -> str:
        """Reject unknown levels instead of silently falling back to INFO."""
        if not isinstance(value, str):
            raise ValueError("logging.level must be a string")
        normalized = value.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(
                "logging.level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL"
            )
        return normalized


class AdminSettings(BaseModel):
    """Required shared credentials for the administrative surface."""

    username: str = Field(min_length=1)
    password: SecretStr

    @field_validator("username")
    @classmethod
    def username_has_no_surrounding_whitespace(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("admin.username must not contain surrounding whitespace")
        return value

    @field_validator("password")
    @classmethod
    def password_is_not_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("admin.password must not be empty")
        return value


class DashboardSettings(BaseModel):
    """Dashboard UI configuration."""

    poll_interval: int = Field(default=10, ge=1)


class PricingSettings(BaseModel):
    """Premium frontier-model rates for token budget estimates (RFE #113).

    The estimates are equivalence figures: what the recorded prompt and
    completion token mix would cost at this per-million-token rate. The
    defaults track the published Anthropic Claude Sonnet MSRP (Sonnet 5,
    1M context at standard pricing: input $2/MTok, output $10/MTok);
    deployments can override when the reference model changes.
    """

    input_rate_per_mtok: float = Field(default=2.0, gt=0)
    output_rate_per_mtok: float = Field(default=10.0, gt=0)
    model_label: str = Field(default="claude-sonnet-5", min_length=1)

    @field_validator("model_label")
    @classmethod
    def model_label_is_plain(cls, value: str) -> str:
        """Reject blank or whitespace-padded reference-model labels."""
        if value != value.strip():
            raise ValueError("pricing.model_label must not have surrounding whitespace")
        return value


class ModelMetadataEntry(BaseModel):
    """Operator-supplied metadata for one served model id (RFE #307).

    Every field is optional: an entry may fill a single gap (e.g. only
    ``input_modalities`` for a vision model) or override the values the
    gateway derives from runtime state. Explicit configuration always wins
    over derived values so an operator can correct an observed number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    display_name: str | None = Field(default=None, min_length=1, max_length=256)
    max_model_len: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
    input_modalities: list[Literal["text", "image", "audio", "video"]] | None = Field(
        default=None, min_length=1
    )
    reasoning: bool | None = None
    supported_reasoning_levels: list[str] | None = Field(
        default=None, min_length=1, max_length=16
    )
    default_reasoning_level: str | None = Field(default=None, max_length=32)

    @field_validator("input_modalities", mode="before")
    @classmethod
    def input_modalities_are_trimmed_and_unique(cls, value: object) -> object:
        """Require non-empty trimmed modality names without duplicates."""
        if value is None or not isinstance(value, list):
            return value
        cleaned: list[object] = []
        for item in value:
            if isinstance(item, str):
                item = item.strip()
                if not item:
                    raise ValueError(
                        "model_metadata input_modalities entries must be non-empty"
                    )
            if item in cleaned:
                raise ValueError(
                    "model_metadata input_modalities entries must be unique "
                    "after trimming whitespace"
                )
            cleaned.append(item)
        return cleaned

    @field_validator("supported_reasoning_levels")
    @classmethod
    def reasoning_levels_are_trimmed_and_unique(
        cls, value: list[str] | None
    ) -> list[str] | None:
        """Require non-empty trimmed level names without duplicates."""
        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            level = item.strip()
            if not level:
                raise ValueError(
                    "model_metadata supported_reasoning_levels entries must "
                    "be non-empty"
                )
            if len(level) > 32:
                raise ValueError(
                    "model_metadata supported_reasoning_levels entries must "
                    "be at most 32 characters"
                )
            if level in cleaned:
                raise ValueError(
                    "model_metadata supported_reasoning_levels entries must "
                    "be unique after trimming whitespace"
                )
            cleaned.append(level)
        return cleaned

    @field_validator("default_reasoning_level")
    @classmethod
    def default_reasoning_level_is_trimmed(cls, value: str | None) -> str | None:
        """Reject blank values and strip surrounding whitespace."""
        if value is None:
            return None
        level = value.strip()
        if not level:
            raise ValueError("model_metadata default_reasoning_level must not be empty")
        return level

    @model_validator(mode="after")
    def default_reasoning_level_is_supported(self) -> Self:
        """A configured default must appear in a configured supported list."""
        if (
            self.default_reasoning_level is not None
            and self.supported_reasoning_levels is not None
            and self.default_reasoning_level not in self.supported_reasoning_levels
        ):
            raise ValueError(
                "model_metadata default_reasoning_level must be one of "
                "supported_reasoning_levels"
            )
        return self


class ModelMetadataSettings(BaseModel):
    """Per-model static metadata advertised on ``/v1/models`` (RFE #307).

    Keyed by served model id; values merge into the model rows after the
    gateway's own derivation, overriding them field by field. The map stays
    empty by default: a deployment only describes what the gateway cannot
    observe on its own.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: dict[str, ModelMetadataEntry] = Field(default_factory=dict)

    @field_validator("models", mode="after")
    @classmethod
    def keys_are_normalized(
        cls, value: dict[str, ModelMetadataEntry]
    ) -> dict[str, ModelMetadataEntry]:
        """Strip surrounding whitespace and reject keys that can never match.

        Model ids are case-sensitive, so only surrounding whitespace is
        folded (unlike ``redfish.bmc_credentials``, which lowercases host
        names). A key that strips to empty can never match a served id, and
        keys that differ only by surrounding whitespace would silently shadow
        the last one; both are startup errors instead of quiet misses.
        """
        normalized: dict[str, ModelMetadataEntry] = {}
        for key, entry in value.items():
            cleaned = key.strip()
            if not cleaned:
                raise ValueError("model_metadata.models keys must not be empty")
            if cleaned in normalized:
                raise ValueError(
                    f"model_metadata.models key {key!r} duplicates "
                    f"{cleaned!r} after trimming whitespace"
                )
            normalized[cleaned] = entry
        return normalized


class SSHSettings(BaseModel):
    """SSH connection configuration (D-16).

    All hosts use the same key and username per D-01, D-02.
    """

    key_path: Path = Path("~/.ssh/id_rsa").expanduser()  # D-01
    username: str = "root"  # D-02
    connect_timeout: int = 10  # D-04
    streaming_command_timeout: float = Field(default=3600.0, gt=0)
    streaming_inactivity_timeout: float = Field(default=900.0, gt=0)

    @field_validator("key_path", mode="before")
    @classmethod
    def expand_key_path(cls, value: str | Path) -> Path:
        """Expand user-relative paths after environment settings are loaded."""
        return Path(value).expanduser()


class ProvisioningSettings(BaseModel):
    """Node provisioning configuration.

    Controls health polling after vLLM startup.
    """

    health_poll_timeout: int = 600  # 10 minutes for large model loading
    health_poll_interval: int = 10
    vllm_port: int = 8000
    min_disk_gb: int = 20
    drain_timeout: int = 30
    scripts_dir: Path = Path("auto-vllm")
    generation_root: Path = Path("/opt/qiip")
    boot_wait_timeout: int = 300  # D-05: 5 minutes for cold boot
    boot_wait_interval: int = 10
    max_concurrent_provisions: int = Field(default=32, ge=1)
    log_max_entries_per_host: int = Field(default=1_000, ge=1)
    log_max_bytes_per_host: int = Field(default=1_048_576, ge=1)
    log_max_entry_bytes: int = Field(default=16_384, ge=16)
    log_max_completed_hosts: int = Field(default=64, ge=1)
    log_db_path: Path = Path("data/provisioning-logs.sqlite3")
    log_retention_days: float = Field(default=30, gt=0)
    log_storage_max_bytes: int = Field(default=268_435_456, ge=65_536)
    log_attempt_max_bytes: int = Field(default=33_554_432, ge=16_384)
    log_max_attempts: int = Field(default=1000, ge=1)
    log_remote_root: str = "/var/lib/qiip/provisioning-logs"
    log_remote_retention_days: float = Field(default=7, gt=0)
    log_remote_max_bytes: int = Field(default=134_217_728, ge=65_536)
    log_remote_attempt_max_bytes: int = Field(default=16_777_216, ge=16_384)
    log_remote_max_attempts: int = Field(default=32, ge=1)
    log_reconnect_attempts: int = Field(default=3, ge=0, le=20)
    log_poll_interval: float = Field(default=1, gt=0)
    diagnostics_source_timeout: float = Field(default=3, gt=0, le=60)
    diagnostics_timeout: float = Field(default=25, gt=0, le=300)
    diagnostics_source_max_bytes: int = Field(default=16_384, ge=256, le=65_536)
    nfs_mount_point: str = "/srv/hf-cache"
    nvidia_driver_version: str = DEFAULT_NVIDIA_DRIVER_VERSION
    nvidia_driver_sha256: str = DEFAULT_NVIDIA_DRIVER_SHA256
    llamacpp_version: str = DEFAULT_LLAMACPP_VERSION
    llamacpp_sha256: str = DEFAULT_LLAMACPP_SHA256
    llamacpp_source_url: str = DEFAULT_LLAMACPP_SOURCE_URL
    llamacpp_artifact_catalog_url: str = ""
    llamacpp_artifact_catalog_sha256: str = ""
    llamacpp_allow_source_build: bool = True
    llamacpp_build_jobs: int = Field(default=0, ge=0)
    llamacpp_setup_timeout: float = Field(default=7200.0, gt=0)
    llamacpp_fit_target_mib: int = Field(default=512, ge=1)
    # Bounded total automatic-mode vLLM launch attempts (initial plan plus
    # retries). Attempt zero is the initial memory-aware plan; each retry
    # applies one logged adjustment from the ordered policy.
    vllm_memory_retry_max_attempts: int = Field(default=4, ge=1, le=5)
    # Issue #134: a provisioned vLLM node is only routable after the server
    # proves its identity and answers one bounded inference request. These
    # bounds apply after /health succeeds, so they are short compared to the
    # model-loading poll above.
    vllm_verify_timeout: float = Field(default=30.0, gt=0, le=300)
    vllm_inference_probe_timeout: float = Field(default=120.0, gt=0, le=600)
    vllm_inference_probe_max_tokens: int = Field(default=1, ge=1, le=16)
    # The process is created after ``launch_started_at`` is recorded, so its
    # ``ps etimes`` is smaller than the observed launch duration. This slack
    # covers etimes rounding and a backward step of the gateway clock.
    vllm_process_start_slack: float = Field(default=30.0, ge=0, le=3600)
    # Issue #133: stage-specific total deadline for the vLLM setup phase
    # (package download, dependency resolution, and virtualenv sync). llama.cpp
    # keeps its longer build deadline in ``llamacpp_setup_timeout``.
    vllm_setup_timeout: float = Field(default=3600.0, gt=0)
    # Bounded automatic retry of recognized transient setup failures
    # (download/repository/SSH). Configuration, unsupported-hardware, and
    # maintenance failures are never retried automatically.
    stage_retry_max_attempts: int = Field(default=3, ge=1, le=6)
    stage_retry_base_delay: float = Field(default=5.0, gt=0, le=600)
    stage_retry_max_delay: float = Field(default=120.0, gt=0, le=3600)
    stage_retry_jitter: float = Field(default=0.25, ge=0, lt=1)

    @field_validator("generation_root")
    @classmethod
    def generation_root_is_absolute(cls, value: Path) -> Path:
        if not value.is_absolute() or len(value.parts) < 2 or ".." in value.parts:
            raise ValueError("generation_root must be a dedicated absolute directory")
        if any(ord(c) < 32 for c in str(value)):
            raise ValueError("generation_root must not contain control characters")
        return value

    @field_validator("log_remote_root")
    @classmethod
    def log_root_is_absolute(cls, value: str) -> str:
        if (
            not value.startswith("/")
            or len(Path(value).parts) < 2
            or ".." in Path(value).parts
            or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(
                "provisioning.log_remote_root must be a dedicated absolute directory without traversal"
            )
        return value.rstrip("/") or "/"

    @model_validator(mode="after")
    def log_budgets_cover_one_attempt(self) -> Self:
        if self.log_attempt_max_bytes > self.log_storage_max_bytes:
            raise ValueError("log_storage_max_bytes must be >= log_attempt_max_bytes")
        if self.log_remote_attempt_max_bytes > self.log_remote_max_bytes // 2:
            raise ValueError(
                "log_remote_max_bytes must be >= 2 * log_remote_attempt_max_bytes"
            )
        # The node engine-log tail is capped at the smaller of the per-attempt
        # budget and max_bytes // (2 * max_attempts). Verification cats that raw
        # tail for the leading qiip_fit_plan line, so the budget must be large
        # enough for the line to survive rotation.
        if self.log_remote_attempt_max_bytes < _ENGINE_LOG_TAIL_MIN_BYTES:
            raise ValueError(
                "log_remote_attempt_max_bytes must be >= "
                f"{_ENGINE_LOG_TAIL_MIN_BYTES} so the node engine-log tail can "
                "keep the leading fit_plan line"
            )
        if self.log_remote_max_bytes < (
            2 * self.log_remote_max_attempts * _ENGINE_LOG_TAIL_MIN_BYTES
        ):
            raise ValueError(
                "log_remote_max_bytes must be >= 2 * log_remote_max_attempts * "
                f"{_ENGINE_LOG_TAIL_MIN_BYTES} so every attempt's engine-log tail "
                "can keep the fit_plan line"
            )
        return self

    @field_validator("nvidia_driver_sha256")
    @classmethod
    def nvidia_driver_digest_is_sha256(cls, value: str) -> str:
        """Require a complete digest before remote driver installation."""
        return _validate_sha256(value, setting="provisioning.nvidia_driver_sha256")

    @field_validator("llamacpp_version")
    @classmethod
    def llamacpp_version_is_upstream_tag(cls, value: str) -> str:
        """Accept upstream ``v<major>.<minor>.<patch>`` and ``b<number>`` tags only."""
        if re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+|b[1-9][0-9]*", value) is None:
            raise ValueError(
                "provisioning.llamacpp_version must use the v<major>.<minor>.<patch> "
                "release-tag or b<number> build-tag format"
            )
        return value

    @field_validator("llamacpp_sha256")
    @classmethod
    def llamacpp_digest_is_sha256(cls, value: str) -> str:
        """Require a complete digest before compiling upstream source."""
        return _validate_sha256(value, setting="provisioning.llamacpp_sha256")

    @field_validator("llamacpp_source_url")
    @classmethod
    def llamacpp_source_url_is_safe_template(cls, value: str) -> str:
        """Allow one safely rendered HTTP(S) source-archive URL template."""
        if any(ord(character) < 32 for character in value):
            raise ValueError(
                "provisioning.llamacpp_source_url must not contain control characters"
            )
        try:
            parsed_fields = list(Formatter().parse(value))
        except ValueError as exc:
            raise ValueError("provisioning.llamacpp_source_url is malformed") from exc
        fields = [
            (field_name, format_spec, conversion)
            for _literal, field_name, format_spec, conversion in parsed_fields
            if field_name is not None
        ]
        if fields != [("version", "", None)]:
            raise ValueError(
                "provisioning.llamacpp_source_url must contain exactly one plain "
                "{version} field"
            )

        parsed = urlsplit(value.format(version=DEFAULT_LLAMACPP_VERSION))
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise ValueError(
                "provisioning.llamacpp_source_url must be an HTTP(S) URL with a host"
            )
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(
                "provisioning.llamacpp_source_url must not contain credentials"
            )
        if parsed.fragment:
            raise ValueError(
                "provisioning.llamacpp_source_url must not contain a fragment"
            )
        return value

    def llamacpp_source_download_url(self) -> str:
        """Render the validated source URL for the selected upstream tag."""
        return self.llamacpp_source_url.format(version=self.llamacpp_version)

    @model_validator(mode="after")
    def llamacpp_artifact_catalog_is_pinned(self) -> Self:
        url = self.llamacpp_artifact_catalog_url
        checksum = self.llamacpp_artifact_catalog_sha256
        if bool(url) != bool(checksum):
            raise ValueError("llamacpp artifact catalog requires both URL and SHA-256")
        if url:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.fragment
                or any(ord(character) < 32 for character in url)
            ):
                raise ValueError(
                    "llamacpp artifact catalog URL must be a plain HTTP(S) URL"
                )
            self.llamacpp_artifact_catalog_sha256 = _validate_sha256(
                checksum, setting="provisioning.llamacpp_artifact_catalog_sha256"
            )
        return self

    @model_validator(mode="after")
    def log_entry_limit_fits_host_budget(self) -> Self:
        """A single retained line cannot exceed the host-wide byte budget."""
        if self.log_max_entry_bytes > self.log_max_bytes_per_host:
            raise ValueError(
                "provisioning.log_max_entry_bytes must not exceed "
                "provisioning.log_max_bytes_per_host"
            )
        return self

    @model_validator(mode="after")
    def custom_driver_version_has_explicit_digest(self) -> Self:
        """Keep the committed default version and digest as one upgrade unit."""
        if (
            self.nvidia_driver_version != DEFAULT_NVIDIA_DRIVER_VERSION
            and "nvidia_driver_sha256" not in self.model_fields_set
        ):
            raise ValueError(
                "provisioning.nvidia_driver_sha256 must be configured when "
                "nvidia_driver_version differs from the built-in default"
            )
        return self

    @model_validator(mode="after")
    def custom_llamacpp_version_has_explicit_digest(self) -> Self:
        """Keep the committed llama.cpp version and digest as one upgrade unit."""
        if (
            self.llamacpp_version != DEFAULT_LLAMACPP_VERSION
            and "llamacpp_sha256" not in self.model_fields_set
        ):
            raise ValueError(
                "provisioning.llamacpp_sha256 must be configured when "
                "llamacpp_version differs from the built-in default"
            )
        return self


class QUADSSettings(BaseModel):
    """QUADS API configuration.

    When ``base_url`` is ``None`` (the default), QUADS features are
    disabled (D-10).  Setting it via ``INFERENCE_PROXY_QUADS__BASE_URL``
    activates the QUADS integration.
    """

    base_url: str | None = None
    server_timezone: str | None = None
    timeout: float = 10.0
    poll_interval: int = Field(default=300, ge=1)
    verify_ssl: bool = True
    # The schedule enforcer sleeps this long between checks, like the poller.
    schedule_check_interval: int = Field(default=300, ge=1)
    # Placement, manual setup and the schedule enforcer all require a host to
    # be free for this whole window, so a value below an hour narrows it to
    # nothing.
    schedule_lookahead_hours: int = Field(default=24, ge=1)
    # Placement makes no decision from an inventory snapshot older than this.
    # Settings requires at least twice poll_interval where placement runs: the
    # bound is headroom over the poll cadence, not a guarantee about missed
    # polls, since request time and failed polls also age the snapshot.
    stale_after_seconds: int = Field(default=900, ge=60)

    @model_validator(mode="after")
    def server_timezone_matches_quads_clock(self) -> Self:
        """Require the IANA timezone used by QUADS' naive date parser."""
        if self.base_url is not None and self.server_timezone is None:
            raise ValueError(
                "quads.server_timezone is required when quads.base_url is set"
            )
        if self.server_timezone is not None:
            try:
                ZoneInfo(self.server_timezone)
            except (ValueError, ZoneInfoNotFoundError) as exc:
                raise ValueError(
                    f"quads.server_timezone is not a known IANA timezone: "
                    f"{self.server_timezone!r}"
                ) from exc
        return self


class PlacementSettings(BaseModel):
    """Automatic fixed-ratio placement of catalog profiles on free GPUs.

    Enabled by default. It needs QUADS, because a host is only
    placed while QUADS shows it free for the whole scheduling window.
    ``ratios`` maps a catalog profile id to a relative weight; profiles left
    out, or given zero, are never placed automatically.
    """

    enabled: bool = True
    interval_seconds: int = Field(default=300, ge=30)
    # 60% Qwen3.8-27B; the other 40% split equally three ways.
    ratios: dict[str, int] = {
        "qwen3.8-27b-24g": 9,
        "qwen3.6-35b-a3b-24g": 2,
        "muse-glimmer-30b-24g": 2,
        "gemma-4-31b-24g": 2,
    }
    # Free VRAM kept beyond a profile's own measured requirement, both before
    # the launch and after the model has loaded.
    reserve_mib: int = Field(default=256, ge=1)
    # Attempts since the last successful provision, the one in flight included.
    max_attempts: int = Field(default=3, ge=1, le=20)
    # Base retry backoff. Also how long an unclaimed host whose launch was
    # blocked by remote work is left out of planning.
    retry_backoff_seconds: int = Field(default=900, ge=30)
    # A provisioning claim whose holder stopped refreshing it for this long is
    # treated as abandoned (for example after a gateway restart).
    claim_stale_seconds: int = Field(default=300, ge=60)
    max_concurrent: int = Field(default=2, ge=1, le=32)
    # Place a profile only on GPU products it has been run on for real.
    require_qualified_gpu: bool = True
    # Hosts automatic placement never touches, even when they are eligible.
    exclude_hosts: list[str] = []
    # When not empty, the only hosts automatic placement may touch. For staged
    # rollout: unlike an exclusion list, it also keeps out hosts that join later.
    only_hosts: list[str] = []

    @field_validator("ratios")
    @classmethod
    def ratios_are_usable(cls, value: dict[str, int]) -> dict[str, int]:
        from inference_proxy.placement.catalog import BUILTIN_PROFILES

        known = {profile.profile_id for profile in BUILTIN_PROFILES}
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(
                f"placement.ratios names unknown catalog profiles: {unknown}; "
                f"known: {sorted(known)}"
            )
        if any(weight < 0 for weight in value.values()):
            raise ValueError("placement.ratios weights must not be negative")
        if not any(weight > 0 for weight in value.values()):
            raise ValueError("placement.ratios needs at least one positive weight")
        return value

    @field_validator("exclude_hosts", "only_hosts")
    @classmethod
    def exclude_hosts_are_canonical(cls, value: list[str]) -> list[str]:
        return sorted({host.strip().lower().rstrip(".") for host in value if host})


class LLMFitSettings(BaseModel):
    """LLMFit remote execution configuration."""

    binary_path: str = "/usr/local/bin/llmfit"
    timeout: float = 60.0
    allowed_providers: list[str] = []
    version: str = DEFAULT_LLMFIT_VERSION
    sha256: str = DEFAULT_LLMFIT_SHA256
    install_url: str = "https://github.com/AlexsJones/llmfit/releases/download/v{version}/llmfit-v{version}-x86_64-unknown-linux-musl.tar.gz"

    @field_validator("sha256")
    @classmethod
    def digest_is_sha256(cls, value: str) -> str:
        """Require a complete digest before remote binary installation."""
        return _validate_sha256(value, setting="llmfit.sha256")

    @field_validator("install_url")
    @classmethod
    def install_url_is_safe_template(cls, value: str) -> str:
        """Allow a safely-rendered HTTP(S) release URL template."""
        if any(ord(character) < 32 for character in value):
            raise ValueError("llmfit.install_url must not contain control characters")
        try:
            parsed_fields = list(Formatter().parse(value))
        except ValueError as exc:
            raise ValueError("llmfit.install_url is malformed") from exc
        fields = [
            (field_name, format_spec, conversion)
            for _literal, field_name, format_spec, conversion in parsed_fields
            if field_name is not None
        ]
        if not fields or any(
            field_name != "version" or format_spec or conversion
            for field_name, format_spec, conversion in fields
        ):
            raise ValueError(
                "llmfit.install_url must contain only plain {version} fields"
            )

        parsed = urlsplit(value.format(version="1.2.3"))
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise ValueError("llmfit.install_url must be an HTTP(S) URL with a host")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("llmfit.install_url must not contain credentials")
        if parsed.fragment:
            raise ValueError("llmfit.install_url must not contain a fragment")
        return value

    @model_validator(mode="after")
    def custom_version_has_explicit_digest(self) -> Self:
        """Keep the committed default version and digest as one upgrade unit."""
        if (
            self.version != DEFAULT_LLMFIT_VERSION
            and "sha256" not in self.model_fields_set
        ):
            raise ValueError(
                "llmfit.sha256 must be configured when version differs from the "
                "built-in default"
            )
        return self


class HuggingFaceSettings(BaseModel):
    """HuggingFace cache and authentication configuration."""

    cache_dir: str  # Required -- gateway won't start without it
    nfs_export: str | None = None
    shared_root: str | None = None
    api_token: SecretStr | None = None

    @field_validator("nfs_export")
    @classmethod
    def nfs_export_is_not_empty(cls, value: str | None) -> str | None:
        """Reject an explicitly configured empty export."""
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("huggingface.nfs_export must not be empty")
        return normalized

    @field_validator("shared_root")
    @classmethod
    def shared_root_is_not_empty(cls, value: str | None) -> str | None:
        """Reject an explicitly configured empty shared-export root."""
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("huggingface.shared_root must not be empty")
        return normalized


class OAuthSettings(BaseModel):
    """Google OAuth (OpenID Connect) configuration.

    Enabled only when ``client_id``, ``client_secret``, and
    ``redirect_uri`` are all set; any partial configuration is rejected so
    a half-configured deployment fails closed instead of half-enabling a
    login surface. When disabled, /auth endpoints are inert (404) and the
    inference API remains purely anonymous unless tokens are provisioned
    out of band.

    ``allowed_domains`` optionally restricts sign-in to Google Workspace
    hosted domains (the OIDC ``hd`` claim); when empty, any Google
    account is accepted.

    ``allowed_redirect_hosts`` lists additional hostnames (multi-name
    deployments) that may start an OAuth flow; the callback then returns
    to the same hostname the user started from. Hosts outside the list
    fall back to ``redirect_uri``. When empty, only the ``redirect_uri``
    host is accepted, so single-name deployments are unchanged.
    """

    client_id: str | None = None
    client_secret: SecretStr | None = None
    redirect_uri: str | None = None
    allowed_domains: list[str] = Field(default_factory=list)
    allowed_redirect_hosts: list[str] = Field(default_factory=list)

    @property
    def enabled(self) -> bool:
        """Return True when the full OAuth credential triple is set."""
        return (
            self.client_id is not None
            and self.client_secret is not None
            and self.redirect_uri is not None
        )

    @field_validator("client_id", mode="before")
    @classmethod
    def blank_client_id_is_none(cls, value: object) -> object:
        """Treat empty strings as unset so provisioning stays predictable."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("client_secret", mode="before")
    @classmethod
    def blank_client_secret_is_none(cls, value: object) -> object:
        """Treat empty/whitespace secrets as unset so provisioning stays predictable."""
        if isinstance(value, SecretStr):
            if not value.get_secret_value().strip():
                return None
            return value
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("redirect_uri", mode="after")
    @classmethod
    def redirect_uri_is_http_url(cls, value: str | None) -> str | None:
        """Require an absolute HTTP(S) callback URL when provided."""
        if value is None:
            return None
        if any(ord(character) < 32 for character in value):
            raise ValueError("oauth.redirect_uri must not contain control characters")
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise ValueError("oauth.redirect_uri must be an absolute HTTP(S) URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("oauth.redirect_uri must not contain credentials")
        if parsed.fragment:
            raise ValueError("oauth.redirect_uri must not contain a fragment")
        return value

    @model_validator(mode="after")
    def credentials_are_all_or_none(self) -> Self:
        """Reject partial OAuth configuration instead of failing at runtime."""
        present = {
            field
            for field in ("client_id", "client_secret", "redirect_uri")
            if getattr(self, field) is not None
        }
        if present and len(present) != 3:
            raise ValueError(
                "oauth.client_id, oauth.client_secret, and oauth.redirect_uri "
                "must be configured together"
            )
        return self


class AuthSettings(BaseModel):
    """User identity, session, and API-token configuration.

    ``db_path`` is the SQLite database backing the user/token/usage store
    (AUTH-01). ``session_secret`` signs the browser session cookie and is
    required before OAuth (which needs server-side state) can be enabled.

    ``enforce_api_tokens`` gates whether /v1 inference requests must carry
    a valid bearer token (AUTH-03). When False (the default) tokens are
    still validated whenever presented, but anonymous inference keeps
    working so existing public deployments are not broken.
    """

    db_path: Path = Path("data/qiip.db")
    session_secret: SecretStr | None = None
    session_cookie: str = "qiip_session"
    session_ttl_seconds: int = Field(default=43_200, ge=300, le=7 * 86_400)
    enforce_api_tokens: bool = False
    require_email_verification: bool = True
    sso_whitelist_url: str | None = None
    sso_whitelist_default_domain: str | None = None
    enforce_sso_whitelist: bool = False
    sso_whitelist_poll_interval: Literal["hourly", "daily"] = "hourly"
    sso_whitelist_poll_time: str | None = None
    sso_whitelist_cache_file: Path | None = None
    sso_whitelist_extra_users: list[str] = Field(default_factory=list)
    sso_whitelist_extra_domains: list[str] = Field(default_factory=list)
    admin_only_tokens_full_access: list[str] = Field(default_factory=list)
    admin_only_tokens_full_access_by_issuer: dict[str, list[str]] = Field(
        default_factory=dict
    )

    @field_validator("admin_only_tokens_full_access")
    @classmethod
    def admin_only_tokens_full_access_are_emails(cls, value: list[str]) -> list[str]:
        """Require valid email addresses for the Google full-access list."""
        return _clean_emails(value, "auth.admin_only_tokens_full_access")

    @field_validator("admin_only_tokens_full_access_by_issuer")
    @classmethod
    def admin_only_tokens_full_access_by_issuer_are_emails(
        cls, value: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        """Scope full-access email lists to specific OIDC issuers.

        The plain ``admin_only_tokens_full_access`` list keeps its
        pre-local-OIDC meaning (Google accounts only), so a local identity
        asserting a listed email gains no scope. Other issuers (e.g. the
        local OIDC provider) must be granted explicitly here by their
        ``iss`` URL, which must be an absolute http(s) URL (RFC 8414).
        """
        cleaned: dict[str, list[str]] = {}
        for issuer, emails in value.items():
            normalized = issuer.strip()
            if not normalized or any(
                ord(char) < 32 or char.isspace() for char in normalized
            ):
                raise ValueError(
                    "auth.admin_only_tokens_full_access_by_issuer "
                    "keys must be OIDC issuer URLs"
                )
            parsed = urlsplit(normalized)
            if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
                raise ValueError(
                    "auth.admin_only_tokens_full_access_by_issuer "
                    "keys must be absolute http(s) issuer URLs"
                )
            cleaned[normalized] = _clean_emails(
                emails, "auth.admin_only_tokens_full_access_by_issuer"
            )
        return cleaned

    @field_validator("sso_whitelist_extra_users")
    @classmethod
    def sso_whitelist_extra_users_are_emails(cls, value: list[str]) -> list[str]:
        """Require valid email addresses for local user grants."""
        return _clean_emails(value, "auth.sso_whitelist_extra_users")

    @field_validator("sso_whitelist_default_domain")
    @classmethod
    def sso_whitelist_default_domain_is_plain(cls, value: str | None) -> str | None:
        """Require a plain domain for resolving bare usernames in the list."""
        if value is None:
            return None
        normalized = value.strip().lower()
        if (
            not normalized
            or any(ord(char) < 32 or char.isspace() for char in normalized)
            or "@" in value
            or "/" in value
        ):
            raise ValueError(
                "auth.sso_whitelist_default_domain must be a plain domain name"
            )
        return normalized

    @field_validator("sso_whitelist_extra_domains")
    @classmethod
    def sso_whitelist_extra_domains_are_plain(cls, value: list[str]) -> list[str]:
        """Require plain domain names for local domain grants."""
        for item in value:
            normalized = item.strip()
            if (
                not normalized
                or any(ord(char) < 32 or char.isspace() for char in normalized)
                or "@" in item
            ):
                raise ValueError(
                    "auth.sso_whitelist_extra_domains entries must be domains"
                )
        return [item.strip() for item in value]

    @field_validator("sso_whitelist_poll_time")
    @classmethod
    def sso_whitelist_poll_time_is_hhmm(cls, value: str | None) -> str | None:
        """Require an HH:MM wall-clock time when a daily schedule is used."""
        if value is None:
            return value
        if re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value) is None:
            raise ValueError(
                "auth.sso_whitelist_poll_time must be an HH:MM wall-clock time"
            )
        return value

    @model_validator(mode="after")
    def sso_whitelist_poll_time_pairs_with_interval(self) -> Self:
        """Daily polling needs a time; hourly never uses one."""
        if (
            self.sso_whitelist_poll_interval == "daily"
            and self.sso_whitelist_poll_time is None
        ):
            raise ValueError(
                "auth.sso_whitelist_poll_time is required when "
                "auth.sso_whitelist_poll_interval is daily"
            )
        if (
            self.sso_whitelist_poll_interval == "hourly"
            and self.sso_whitelist_poll_time is not None
        ):
            raise ValueError(
                "auth.sso_whitelist_poll_time is only used with a daily poll interval"
            )
        return self

    @field_validator("sso_whitelist_url", mode="after")
    @classmethod
    def sso_whitelist_url_is_https(cls, value: str | None) -> str | None:
        """Require an absolute HTTPS URL so the list cannot be tampered with."""
        if value is None:
            return None
        if any(ord(character) < 32 for character in value):
            raise ValueError(
                "auth.sso_whitelist_url must not contain control characters"
            )
        parsed = urlsplit(value)
        if parsed.scheme != "https" or parsed.hostname is None:
            raise ValueError("auth.sso_whitelist_url must be an absolute HTTPS URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("auth.sso_whitelist_url must not contain credentials")
        if parsed.fragment:
            raise ValueError("auth.sso_whitelist_url must not contain a fragment")
        hostname = parsed.hostname.lower()
        if hostname == "localhost" or hostname.endswith(".localhost"):
            raise ValueError(
                "auth.sso_whitelist_url must not point at a localhost host"
            )
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise ValueError(
                "auth.sso_whitelist_url must not point at a private, "
                "loopback, or link-local host"
            )
        return value

    @field_validator("session_cookie", mode="after")
    @classmethod
    def session_cookie_is_safe_name(cls, value: str) -> str:
        """Keep the cookie name within the HTTP token-token/\"__Host-\" rules."""
        if any(character in value for character in ' \t\r\n()<>@,;:\\"/[]?={}'):
            raise ValueError("auth.session_cookie contains invalid characters")
        return value


class BmcCredential(BaseModel):
    """A single BMC username/password pair."""

    username: str
    password: SecretStr


class BmcCredentials(BaseModel):
    """Per-lab and per-host BMC credential overrides.

    ``labs`` maps a hostname identifier, a dotted FQDN segment such as
    ``rdu2.scalelab``, to its credentials. ``hosts`` maps a full node FQDN (not
    the BMC hostname that ``bmc_host_template`` renders, such as ``mgmt-...``)
    to an exact override that wins over any lab. A hostname matching nothing
    here falls back to ``redfish.bmc_username`` / ``bmc_password``.
    """

    labs: dict[str, BmcCredential] = Field(
        default_factory=dict,
        description="Hostname identifier -> BMC credentials.",
    )
    hosts: dict[str, BmcCredential] = Field(
        default_factory=dict,
        description="Full node FQDN -> BMC credentials (highest precedence).",
    )

    @model_validator(mode="after")
    def keys_are_normalized(self) -> Self:
        """Normalize keys and reject keys that can never match a hostname.

        Matching is done against a lowercased hostname on dot boundaries, so
        surrounding whitespace and case are folded here. A key that strips to
        empty, starts with a dot, or (for ``labs``) ends with one can never
        match, and keys that differ only by case or whitespace silently shadow
        the last one; all of these are startup errors instead of quiet misses.
        """
        self.labs = _normalized_keys(self.labs, section="labs", trailing_dot=False)
        self.hosts = _normalized_keys(self.hosts, section="hosts", trailing_dot=True)
        return self


def _normalized_keys(
    values: dict[str, BmcCredential],
    *,
    section: str,
    trailing_dot: bool,
) -> dict[str, BmcCredential]:
    normalized: dict[str, BmcCredential] = {}
    for key, credential in values.items():
        cleaned = key.strip()
        if not cleaned:
            raise ValueError(
                f"redfish.bmc_credentials.{section} keys must not be empty"
            )
        if cleaned.startswith("."):
            raise ValueError(
                f"redfish.bmc_credentials.{section} key {key!r} starts with a dot "
                "and can never match a hostname"
            )
        if not trailing_dot and cleaned.endswith("."):
            raise ValueError(
                f"redfish.bmc_credentials.{section} key {key!r} ends with a dot "
                "and can never match a hostname"
            )
        folded = cleaned.lower().rstrip(".") if trailing_dot else cleaned.lower()
        if folded in normalized:
            raise ValueError(
                f"redfish.bmc_credentials.{section} key {key!r} duplicates "
                f"{folded!r} after normalization"
            )
        normalized[folded] = credential
    return normalized


class RedfishSettings(BaseModel):
    """Redfish BMC configuration.

    Redfish is disabled when both credentials are absent. Username and
    password must be configured together to activate the integration.
    """

    bmc_username: str | None = None
    bmc_password: SecretStr | None = None
    bmc_host_template: str = "mgmt-{hostname}"  # D-01, D-02
    system_id: str = "1"
    connect_timeout: float = 10.0
    read_timeout: float = 60.0
    power_poll_timeout: float = 60.0
    power_poll_interval: float = 5.0
    verify_ssl: bool = False  # D-05: always False for self-signed BMC certs
    bmc_credentials: BmcCredentials = Field(default_factory=BmcCredentials)

    @field_validator("bmc_host_template")
    @classmethod
    def bmc_template_is_plain_hostname(cls, value: str) -> str:
        """Require one safe hostname placeholder and no URL components."""
        try:
            parsed_fields = list(Formatter().parse(value))
        except ValueError as exc:
            raise ValueError("bmc_host_template is malformed") from exc

        fields = [
            (field_name, format_spec, conversion)
            for _literal, field_name, format_spec, conversion in parsed_fields
            if field_name is not None
        ]
        if fields != [("hostname", "", None)]:
            raise ValueError(
                "bmc_host_template must contain exactly one plain {hostname} field"
            )

        rendered = value.format(hostname="node.example")
        try:
            endpoint = parse_endpoint(f"https://{rendered}:443")
        except EndpointValidationError as exc:
            raise ValueError(
                "bmc_host_template must render a plain hostname without a "
                "scheme, port, path, query, or fragment"
            ) from exc
        if endpoint.host != rendered.lower().rstrip("."):
            raise ValueError("bmc_host_template must render a plain hostname")
        return value

    @model_validator(mode="after")
    def credentials_are_paired(self) -> Self:
        """Require both BMC credentials or neither of them."""
        if self.bmc_username is None and self.bmc_password is not None:
            raise ValueError(
                "redfish.bmc_username must be configured with bmc_password"
            )
        if self.bmc_username is not None and self.bmc_password is None:
            raise ValueError(
                "redfish.bmc_password must be configured with bmc_username"
            )
        return self

    @model_validator(mode="after")
    def credentials_require_default(self) -> Self:
        """Per-lab/host overrides need the default pair they fall back to."""
        overrides = self.bmc_credentials.labs or self.bmc_credentials.hosts
        if overrides and self.bmc_username is None:
            raise ValueError(
                "redfish.bmc_credentials requires bmc_username and bmc_password, "
                "the default used when no host or lab matches"
            )
        return self


class PluginSettings(BaseModel):
    """Plugin loading configuration.

    ``external_dir`` mirrors QUADS ``/opt/quads/plugins`` and is opt-in
    (``None`` disables external scanning). External plugin modules execute
    arbitrary code at startup as the service user, so only point this at a
    directory you own or root owns that is not group/world-writable.
    ``disabled`` holds fully-qualified plugin names (e.g. ``auth.google``)
    that are never loaded. ``config`` maps a plugin name to its own config
    dict (env JSON), e.g. ``{"myplugin": {"api_key": "..."}}``.
    """

    external_dir: Path | None = Field(
        default=None,
        description="Optional directory scanned for external plugins.",
    )
    disabled: list[str] = Field(
        default_factory=list,
        description="Fully-qualified plugin names that are never loaded.",
    )
    config: dict[str, dict[str, object]] = Field(
        default_factory=dict,
        description="Per-plugin configuration keyed by plugin name.",
    )


class ServerSettings(BaseModel):
    """ASGI worker farm tuning (used by ``python -m inference_proxy.serve``).

    One worker is the safe default: the gateway runs per-process daemon
    threads (etcd watcher, health and QUADS pollers, schedule enforcer) and
    keeps its registry in memory, so values above 1 are unsupported.
    """

    host: str = "0.0.0.0"
    port: int = Field(default=5000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1)
    limit_concurrency: int = Field(default=150, ge=1)
    max_requests: int | None = Field(default=None, ge=1)
    max_requests_jitter: int = Field(default=500, ge=0)
    log_level: Literal["critical", "error", "warning", "info", "debug", "trace"] = (
        "info"
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        """Accept any case; uvicorn lowercases it anyway."""
        return value.lower() if isinstance(value, str) else value


class Settings(BaseSettings):
    """Root application settings.

    Loads configuration from environment variables with the prefix
    ``INFERENCE_PROXY_`` and nested delimiter ``__``.

    Example env var: ``INFERENCE_PROXY_ROUTING__MAX_ATTEMPTS=4``
    """

    model_config = SettingsConfigDict(
        env_prefix="INFERENCE_PROXY_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Load modular YAML conf while keeping environment on top.

        Precedence (highest first): init arguments, environment variables,
        YAML conf directory, ``.env``, secrets directory. Environment wins so
        secrets can stay out of files and existing deployments keep working;
        YAML wins over ``.env`` so a migrated host is driven by the conf
        files, not a stale dotfile.
        """
        conf_files = yaml_conf_files()
        yaml_source = _MappingYamlConfigSettingsSource(
            settings_cls,
            yaml_file=conf_files,
            deep_merge=True,
        )
        return (
            init_settings,
            env_settings,
            yaml_source,
            dotenv_settings,
            file_secret_settings,
        )

    etcd: EtcdSettings = EtcdSettings()
    routing: RoutingSettings = RoutingSettings()
    proxy: ProxySettings = ProxySettings()
    resilience: ResilienceSettings = ResilienceSettings()
    logging: LoggingSettings = LoggingSettings()
    server: ServerSettings = ServerSettings()
    admin: AdminSettings
    dashboard: DashboardSettings = DashboardSettings()
    pricing: PricingSettings = PricingSettings()
    model_metadata: ModelMetadataSettings = ModelMetadataSettings()
    ssh: SSHSettings = SSHSettings()
    provisioning: ProvisioningSettings = ProvisioningSettings()
    quads: QUADSSettings = QUADSSettings()
    placement: PlacementSettings = PlacementSettings()
    redfish: RedfishSettings = RedfishSettings()
    llmfit: LLMFitSettings = LLMFitSettings()
    huggingface: HuggingFaceSettings
    auth: AuthSettings = AuthSettings()
    oauth: OAuthSettings = OAuthSettings()
    plugins: PluginSettings = PluginSettings()

    @model_validator(mode="after")
    def oauth_requires_session_secret(self) -> Self:
        """OAuth state rides the signed session cookie (AUTH-02)."""
        if self.oauth.enabled and self.auth.session_secret is None:
            raise ValueError("auth.session_secret is required when oauth is enabled")
        return self

    @model_validator(mode="after")
    def token_enforcement_requires_user_provisioning(self) -> Self:
        """Do not lock the inference API without a way to mint tokens."""
        if self.auth.enforce_api_tokens and not self.oauth.enabled:
            raise ValueError(
                "auth.enforce_api_tokens requires oauth to be enabled so "
                "users can create tokens"
            )
        return self

    @model_validator(mode="after")
    def sso_whitelist_is_all_or_none(self) -> Self:
        """Whitelist settings are paired: never a silently dead allowlist.

        ``enforce_sso_whitelist`` without a URL would deny everyone at the
        first gate; a URL without enforcement would run a dead whitelist.
        Both directions fail fast.
        """
        has_url = self.auth.sso_whitelist_url is not None
        if self.auth.enforce_sso_whitelist and not has_url:
            raise ValueError(
                "auth.sso_whitelist_url is required when "
                "auth.enforce_sso_whitelist is enabled"
            )
        if has_url and not self.auth.enforce_sso_whitelist:
            raise ValueError(
                "auth.enforce_sso_whitelist is required when "
                "auth.sso_whitelist_url is set"
            )
        return self

    @model_validator(mode="after")
    def provisioned_port_is_allowed(self) -> Self:
        """Fail fast when provisioned nodes would be rejected by discovery."""
        if self.provisioning.vllm_port not in self.routing.allowed_endpoint_ports:
            raise ValueError(
                "provisioning.vllm_port must be included in "
                "routing.allowed_endpoint_ports"
            )
        return self

    @model_validator(mode="after")
    def node_lease_outlives_health_cycles(self) -> Self:
        """Leave enough lease headroom for three complete probe intervals."""
        minimum_ttl = 3 * self.resilience.health_check_interval
        if self.etcd.node_lease_ttl <= minimum_ttl:
            raise ValueError(
                "etcd.node_lease_ttl must be greater than three times "
                "resilience.health_check_interval"
            )
        return self

    @model_validator(mode="after")
    def stale_bound_outlasts_the_poll_cadence(self) -> Self:
        """Refuse a stale bound at or too close to the poll cadence.

        Only placement reads the bound, and only through the poller's
        ``last_sync``, so the rule applies where placement can run: QUADS
        configured and placement enabled. A deployment without QUADS, or with
        placement opted out, may tune the poll interval on its own.

        The poller sleeps ``poll_interval`` after each poll finishes and only a
        successful poll refreshes ``last_sync``, so a bound at or below one
        interval reads a healthy poller as stale whenever a pass lands late in
        the cycle. Twice the interval is minimum headroom, not a promise about
        how many failed polls are tolerated: request time ages the snapshot too.
        """
        if not self.placement.enabled or self.quads.base_url is None:
            return self
        if self.quads.stale_after_seconds < 2 * self.quads.poll_interval:
            raise ValueError(
                "quads.stale_after_seconds must be at least twice "
                f"quads.poll_interval ({2 * self.quads.poll_interval}s for a "
                f"{self.quads.poll_interval}s poll interval), got "
                f"{self.quads.stale_after_seconds}s"
            )
        return self
