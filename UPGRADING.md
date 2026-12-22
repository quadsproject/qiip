# Upgrading QIIP After the Reliability Campaign

This guide is for deployments upgrading from a build that predates the reliability and security campaign. The campaign changed gateway startup, routing semantics, the administrative security boundary, node provisioning, etcd registration lifetime, and several client-visible API behaviors. Read this guide before replacing a running gateway.

The guide separates three kinds of change:

- **Operator migrations** require configuration, launcher, node, or runbook changes.
- **Client compatibility changes** affect callers of the inference or administrative APIs.
- **Correctness fixes** restore intended behavior, but may still affect clients that implemented workarounds for the old behavior.

## Contents

- [Recommended upgrade sequence](#recommended-upgrade-sequence)
- [Required operator migrations](#required-operator-migrations)
- [Durable provisioning attempt logs](#26-durable-provisioning-attempt-logs)
- [Self-service onboarding](#27-self-service-onboarding-moves-normal-users-to-start)
- [Catalog profiles and automatic placement](#28-catalog-profiles-and-automatic-model-placement)
- [Node command transport and CUDA build identity](#29-node-command-transport-and-cuda-build-identity)
- [Reuse verified llama.cpp artifacts](#30-reuse-verified-llamacpp-artifacts-and-bound-source-builds)
- [Size managed vLLM launches from available memory](#31-size-managed-vllm-launches-from-available-memory)
- [Setup resume and bounded transient retries](#32-setup-resume-and-bounded-transient-retries)
- [The chat playground requires a signed-in viewer](#33-the-chat-playground-requires-a-signed-in-viewer)
- [Managed vLLM nodes prove identity before registration](#34-managed-vllm-nodes-prove-identity-before-registration)
- [Artifact sources and mirror policy](#artifact-sources-and-mirror-policy)
- [Client-visible compatibility changes](#client-visible-compatibility-changes)
- [RPM install migration](#rpm-install-migration)
- [Operational runbooks](#operational-runbooks)
- [Verification checklist](#verification-checklist)

## Recommended Upgrade Sequence

1. Save the current gateway environment, launcher command, and service definition.
2. Record every current `/nodes/` etcd value and whether the proxy should manage that node's lifecycle.
3. Update the launcher, required credentials, endpoint allowlist, and any QUADS configuration before starting the new gateway.
4. Review the node package versions, artifact digests, NFS export, and retired node environment variables before provisioning another host.
5. Review the client-visible changes, especially streaming HTTP statuses, `failover_exhausted`, verbatim 4xx responses, and the `max_attempts` budget.
6. Start the gateway and complete the verification checklist at the end of this guide.

Do not treat a successful process start as sufficient verification. A loopback-only endpoint allowlist can produce a healthy gateway with an empty registry, and an expired managed-node lease can leave vLLM running on a host that the gateway no longer knows about.

## Required Operator Migrations

### 1. Launch the FastAPI application as a factory

The import-time `inference_proxy.main:app` object no longer exists. Launch Uvicorn with the application factory:

```bash
uv run uvicorn inference_proxy.main:create_app \
  --factory \
  --host 0.0.0.0 \
  --port 5000
```

Update systemd units, containers, shell wrappers, probes, and development commands that still name `inference_proxy.main:app`.

### 2. Move server ownership to Uvicorn

`INFERENCE_PROXY_GATEWAY__HOST` and `INFERENCE_PROXY_GATEWAY__PORT` never
controlled the listening socket and have been removed. They are silently
ignored. Configure the bind address and port with Uvicorn's `--host` and
`--port` launcher options shown above, then remove the obsolete environment
variables.

`INFERENCE_PROXY_GATEWAY__GRACEFUL_SHUTDOWN_TIMEOUT` has been removed and is silently ignored. Uvicorn stops accepting requests and drains in-flight work before application lifespan cleanup begins, so configure its server-owned option instead:

```bash
uv run uvicorn inference_proxy.main:create_app \
  --factory \
  --timeout-graceful-shutdown 60
```

Remove the obsolete environment variable after migrating the launcher. Leaving it set does not configure either QIIP or Uvicorn.

### 3. Configure administrative credentials

The gateway now requires both of these values at startup:

```dotenv
INFERENCE_PROXY_ADMIN__USERNAME=operator
INFERENCE_PROXY_ADMIN__PASSWORD=replace-me
```

HTTP Basic authentication protects `/admin/*` and `/dashboard*`. The inference endpoints and `/health` remain public; the chat playground requires a signed-in viewer (section 33). HTTP Basic sends a reusable base64-encoded credential on every request. Plain HTTP is an accepted deployment choice on a trusted work LAN; use a TLS terminator whenever the network path is not trusted.

State-changing admin endpoints accept JSON only. Cross-origin JSON and DELETE requests require a browser preflight, which is part of the current CSRF boundary. Do not add form-encoded, multipart, or plain-text state-changing admin endpoints without adding explicit CSRF protection.

### 4. Configure the backend endpoint allowlist before startup

The secure default permits only `localhost`, loopback networks, and port 8000. Existing non-loopback nodes are rejected during discovery and omitted from `/admin/nodes` until the deployment declares its trust boundary:

```dotenv
INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_HOSTS=["*.inference.example.com"]
INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_NETWORKS=["10.0.1.0/24"]
INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_PORTS=[8000]
```

DNS endpoints must match an exact name or `*.suffix` rule. IP literals match CIDRs, not hostname rules. Backend origins must use HTTP or HTTPS and include an explicit port. Bracket IPv6 literals, for example `http://[2001:db8::10]:8000`.

The configured provisioning vLLM port must be in the allowed-port list. Setup validates the hostname-derived endpoint before taking a host lease, opening SSH, or changing power state.

### 5. Rename `max_retries` and recalculate the attempt budget

`INFERENCE_PROXY_ROUTING__MAX_RETRIES` has been removed and is silently ignored. Replace it with `INFERENCE_PROXY_ROUTING__MAX_ATTEMPTS`, whose value is **total attempts including the first request**. The minimum is 1.

| Previous `MAX_RETRIES` value | Previous maximum attempts | Same `MAX_ATTEMPTS` value | `MAX_ATTEMPTS` value preserving the old budget |
|---:|---:|---:|---:|
| 1 | 2 | 1 | 2 |
| 2 | 3 | 2 | 3 |
| 3 | 4 | 3 | 4 |

Copying an existing value of 3 therefore loses one backend attempt unless it is changed to 4. The same total-attempt budget applies to non-streaming requests and the pre-response streaming handshake.

`INFERENCE_PROXY_ROUTING__STRATEGY` was also accepted but never changed
routing; QIIP has always used least-connections selection. The inert setting
has been removed and is silently ignored. There is no replacement unless
another routing strategy is implemented.

### 6. Mark externally registered nodes as managed explicitly

An etcd node record with no `managed` field now defaults to `false`. This is the safe ownership direction: the proxy will route to the node but will not assume permission to tear it down through QUADS schedule enforcement.

External registrants must write `"managed": true` only when QIIP should own the node's lifecycle. `SetupRequest.managed` still defaults to true, so nodes created through the administrative setup workflow remain proxy-managed unless the caller opts out.

### 7. Use fully qualified etcd endpoint URLs

Every value in `INFERENCE_PROXY_ETCD__ENDPOINTS` must include an `http://` or `https://` scheme and a hostname. A schemeless value such as `etcd.internal:2379` now fails startup instead of being parsed ambiguously.

The setting remains a JSON list for compatibility, but the current client uses only the first endpoint and logs the ignored values. Do not mistake multiple configured entries for etcd-client failover.

### 8. Plan for lease-backed managed registrations

Healthy proxy-managed `/nodes/` keys now carry an etcd lease with a default 600-second TTL. The health checker refreshes a lease only after valid health evidence. Existing managed keys without a lease are adopted after a successful probe. Unmanaged external registrations are never adopted; their registrant remains responsible for their lifetime.

Clean gateway shutdown deliberately does not revoke node leases. If no gateway refreshes a proxy-managed lease before its TTL expires, etcd deletes the key. The discovery watcher drains the node and the health-cycle sweeper removes the idle registry entry.

This is an operational contract, not merely a setting:

- A gateway outage longer than 600 seconds can expire every proxy-managed registration even while vLLM continues running on the nodes.
- Recovery after expiry is reprovisioning or another explicit registration workflow; restarting the gateway cannot rediscover a key that etcd deleted.
- Before a planned maintenance window longer than the active leases' TTL, either keep a gateway lease maintainer running or plan to reprovision the managed nodes afterward.
- `INFERENCE_PROXY_ETCD__NODE_LEASE_TTL` must be greater than 300 seconds and greater than three complete health-check intervals. Changing the configured value affects newly granted leases; do not assume it retroactively changes every existing etcd lease.

Configure the active probe cadence with `INFERENCE_PROXY_RESILIENCE__HEALTH_CHECK_INTERVAL`. The removed `INFERENCE_PROXY_ROUTING__HEALTH_CHECK_INTERVAL` name is silently ignored and does not affect lease maintenance.

### 9. Configure the QUADS server timezone

When `INFERENCE_PROXY_QUADS__BASE_URL` is set, `INFERENCE_PROXY_QUADS__SERVER_TIMEZONE` is also required and must be a valid IANA timezone:

```dotenv
INFERENCE_PROXY_QUADS__BASE_URL=http://quads.example.com
INFERENCE_PROXY_QUADS__SERVER_TIMEZONE=America/New_York
```

The QUADS availability API verified during implementation parses timezone-naive `YYYY-MM-DDTHH:MM` values. QIIP therefore converts its UTC deadline to the configured QUADS server timezone before formatting the query. This contract was checked against QUADS commit `bbada78`.

Because the external API is timezone-naive, a deadline in the repeated hour during a daylight-saving fall-back cannot identify which occurrence was intended. An availability window can be ambiguous by one hour during that transition.

Setup now checks the complete `QUADS__SCHEDULE_LOOKAHEAD_HOURS` window, not only whether a host is free at the current instant. A host with an upcoming assignment inside the window returns 400 before provisioning starts. Schedule-enforcer teardown retries use capped exponential backoff and emit `schedule_enforcer_teardown_requires_operator` when repeated failures reach the one-hour ceiling.

### 10. Declare the HuggingFace NFS export for provisioning

`INFERENCE_PROXY_PROVISIONING__NFS_SERVER` has been removed and is silently ignored. Configure the single backing export instead:

```dotenv
INFERENCE_PROXY_HUGGINGFACE__CACHE_DIR=/data/huggingface
INFERENCE_PROXY_HUGGINGFACE__NFS_EXPORT=storage.example.com:/exports/huggingface
INFERENCE_PROXY_PROVISIONING__NFS_MOUNT_POINT=/srv/hf-cache
```

The gateway cache path and node mount path may differ; `NFS_EXPORT` is the declared mapping between them. Proxy-only deployments may omit the export. A node setup without it returns 400 before acquiring a lease or doing remote work. Managed llama.cpp also requires the gateway-local export root described in section 22 so its native Hub snapshot path can be translated to the node mount.

### 11. Rename node launch overrides to `AUTOVLLM_*`

The setup and launch scripts no longer use their private inputs in vLLM's reserved `VLLM_*` namespace. Rename these values:

| Retired name | Replacement |
|---|---|
| `VLLM_TENSOR_PARALLEL` | `AUTOVLLM_TENSOR_PARALLEL` |
| `VLLM_GPU_MEM_UTIL` | `AUTOVLLM_GPU_MEM_UTIL` |
| `VLLM_MAX_MODEL_LEN` | `AUTOVLLM_MAX_MODEL_LEN` |
| `VLLM_MAX_BATCHED_TOKENS` | `AUTOVLLM_MAX_BATCHED_TOKENS` |
| `VLLM_EXTRA_ARGS` | `AUTOVLLM_EXTRA_ARGS` |

The removed names are silently ignored. The launcher also strips all seven old gateway inputs from the child environment so they cannot be reinterpreted by vLLM itself. `VLLM_PORT` is not a supported API-port override; use `AUTOVLLM_API_PORT` when invoking the scripts directly or `INFERENCE_PROXY_PROVISIONING__VLLM_PORT` through the gateway.

### 12. Move the LLMFit version to its single settings group

`INFERENCE_PROXY_PROVISIONING__LLMFIT_VERSION` has been removed and is silently ignored. Move its value to:

```dotenv
INFERENCE_PROXY_LLMFIT__VERSION=1.1.6
INFERENCE_PROXY_LLMFIT__SHA256=1e09232a128455596a2d348ab5893741d04b94aa6d924f1253462dc13304f7c6
```

Changing the version requires explicitly supplying the matching digest. The gateway does not silently retain the built-in digest for a custom version.

### 13. Prepare for strict driver and cache checks

Setup probes the host before preparing its runtime. An installed driver can be reused when its version satisfies the selected profile and a compiled CUDA kernel executes successfully on every visible CUDA device. `nvidia-smi` alone does not establish readiness. CUDA 13.0 profiles accept drivers from 580.65.06 onward; the CUDA 12.9 Volta profile requires at least 575.57.08 and caps the driver branch at R580, the last branch supporting Volta. These limits follow NVIDIA's [CUDA 13 compatibility contract](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/) and [CUDA 12.9 release requirements](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-toolkit-release-notes/). The configured `INFERENCE_PROXY_PROVISIONING__NVIDIA_DRIVER_VERSION` now identifies the replacement artifact, rather than an exact version required on working nodes.

Ordinary setup installs only absent prerequisites. Both engines need the profile toolkit and its host compiler; vLLM additionally needs Python 3.12 and `python3.12-devel` for Triton's runtime helper compilation, while llama.cpp needs CMake and Make for its source build. Setup no longer runs a broad OS package update or requires kernel-devel/kernel-headers on a working stack. An active, trained Fabric Manager matching the installed driver is reused without a restart. Exact running-kernel build dependencies are installed only for driver installation or module rebuilding. A present unloaded NVIDIA module is loaded first; a compatible RPM or runfile/DKMS stack with a missing module can be rebuilt before falling back to replacement. If the broken stack prevents hardware measurements, setup restores a potentially compatible module or the pinned bootstrap driver first and then selects the measured profile before installing the toolkit or engine. For llama.cpp recovery before measurements, the driver must satisfy the Volta limits (575.57.08 through R580); the measured profile's limits apply afterward.

The CUDA proof preserves `AUTOVLLM_GPU_DEVICES` or the caller's `CUDA_VISIBLE_DEVICES` selection and compiles for the selected profile's architecture. Busy or unsupported cards outside that selection do not enter the execution probe. Driver replacement still requires idleness across the whole NVIDIA stack because the driver is shared by all cards.

Before rebuilding or replacing a driver, setup downloads and verifies the fallback installer and checks both compute-process inventory and NVIDIA GPU device users, including DRM nodes identified by their PCI vendor. Other vendors' DRM clients, such as BMC consoles, do not block repair. It checks idleness again after installing build dependencies. Active GPU clients, unavailable matching headers, or unprovable idleness stop setup with `resume_state: maintenance_required`. Known leaf modules such as `nvidia_peermem` are unloaded first. If a module still cannot unload, setup reports its holders as maintenance rather than requesting repeated reboots. RPM removal covers installed NVIDIA driver, kmod/akmod, and Xorg driver packages even without the `nvidia-driver-cuda` subpackage. No GPU client is killed to make replacement possible. A CUDA execution failure on an otherwise compatible version also requires maintenance; setup does not blindly reinstall that driver.

Driver activation or CUDA execution that needs another boot stops setup with `resume_state: reboot_required`. The failed task retains the reason and remains eligible for a setup retry; no engine is launched or registered healthy. Setup records the current boot ID in `/var/lib/qiip/setup/driver-reboot` (standalone scripts can set `AUTOVLLM_DRIVER_STATE_DIR`). A retry on the same boot stops before repeating the installer. After the operator reboots and retries setup, profile selection, driver compatibility, Fabric Manager readiness, and CUDA execution run again. The marker is removed only after successful CUDA execution. Setup never reboots the node itself. Compilation and installer failures remain ordinary failures with their diagnostics.

For either resume state, drain the node and inspect the logged reason. Stop GPU services and clients before required replacement, supply matching kernel dependencies when missing, or reboot when requested. Then use the normal setup retry with the original engine/model selection. Do not clear the reboot marker to bypass revalidation. The additive `resume_state` field is exposed by `/admin/provisioning/tasks` and `/admin/nodes`; `current_step` and node status remain `failed` so existing retry clients continue to work.

The committed default pair is NVIDIA driver 580.126.09 with SHA-256 `4cac53e48f8adff661d47c8788ed24059a248c9fd8098ceafd088a498986ec26`. Changing that version requires an explicit `INFERENCE_PROXY_PROVISIONING__NVIDIA_DRIVER_SHA256`. Downloaded driver and LLMFit artifacts are verified before any privileged installer consumes them.

The node HuggingFace cache target must be a mount point or a replaceable symlink. Setup refuses to replace an existing real cache directory because doing so could destroy locally downloaded models. Move or reconcile that directory before provisioning.

### 14. Move node Python installation to the locked `uv` bundle

Node provisioning no longer invokes pip. It bootstraps a pinned, checksum-verified `uv`, then synchronizes a frozen, wheel-only Python 3.12 environment from `auto-vllm/uv.lock`. Reprovisioning prunes packages absent from the lock instead of accumulating environment drift.

The current node bundle installs:

- vLLM 0.26.0
- FlashInfer Python and AOT cubins 0.6.14
- uv 0.12.17
- CPython 3.12 on Linux x86_64, targeting `manylinux_2_34`

The upgrade therefore changes the node runtime versions as well as the package tool. Review vLLM release compatibility and model behavior before rolling the bundle across the fleet.

`FLASHINFER_INDEX_URL` is retired and causes setup to fail. Package sources belong to the frozen project and lock; a custom FlashInfer or Python index requires regenerating and reviewing the complete `auto-vllm` bundle.

### 15. Account for model catalog verification

The model catalog lists full vLLM models only when HuggingFace's local-only resolution verifies a complete snapshot with a tree manifest. Native GGUF discovery is independent: a valid standalone file or complete split family can appear in `gguf_artifacts` even when its repository increments one of these counts:

- `incomplete_count`: a manifest exists but required files are missing.
- `unverifiable_count`: the legacy cache entry has no tree manifest, so completeness cannot be proven.

When either count is nonzero, `/admin/models/catalog` returns `X-Inference-Proxy-Data-Degraded: model-catalog`, and the dashboard explains that some cache entries are hidden. A pre-manifest cache can therefore hide a vLLM model even while exposing its valid GGUF files. Re-download or otherwise migrate those snapshots so the current HuggingFace tooling creates verifiable metadata.

Duplicate download requests now return 200 with the existing status; a newly started download returns 202. The download worker limit remains two concurrent downloads.

### 16. Correct invalid log levels before upgrading

Logging levels are validated at startup. Supported values are `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`, case-insensitively. An unknown value now fails configuration instead of silently falling back to INFO.

### 17. Account for provisioning admission and log retention

At most `INFERENCE_PROXY_PROVISIONING__MAX_CONCURRENT_PROVISIONS` setup tasks run at once; the default is 32. Further setup requests return 429 with the active count and limit. Teardown remains admissible while provisioning capacity is full.

Provisioning logs are bounded by four settings:

| Setting | Default |
|---|---:|
| `PROVISIONING__LOG_MAX_ENTRIES_PER_HOST` | 1,000 |
| `PROVISIONING__LOG_MAX_BYTES_PER_HOST` | 1,048,576 |
| `PROVISIONING__LOG_MAX_ENTRY_BYTES` | 16,384 |
| `PROVISIONING__LOG_MAX_COMPLETED_HOSTS` | 64 |

Oversized messages carry a visible truncation suffix. A slow SSE reader receives a synthetic warning identifying how many earlier entries were evicted. Completed-host buffers are evicted oldest first; active buffers are not removed to make room.

### 18. Account for bounded SSH command execution

Streaming SSH commands now have both a one-hour total deadline and a 15-minute inactivity deadline:

```dotenv
INFERENCE_PROXY_SSH__STREAMING_COMMAND_TIMEOUT=3600
INFERENCE_PROXY_SSH__STREAMING_INACTIVITY_TIMEOUT=900
```

Any stdout or stderr resets the inactivity deadline. A command that exceeds either bound fails with structured provisioning state instead of holding the per-host lifecycle lease forever.

### 19. Validate Redfish configuration and destinations

Redfish is disabled only when both BMC credentials are absent. Configuring only one credential now fails startup. The BMC host template must contain exactly one plain `{hostname}` placeholder and no scheme, port, path, query, fragment, conversion, or format specifier.

Power endpoints accept DNS hostnames that pass the routing hostname allowlist; IP literals are rejected for BMC template expansion. Credentials are attached per request only after both the input hostname and rendered BMC destination validate. `REDFISH__VERIFY_SSL=false` remains the default for self-signed BMC certificates.

### 20. Prepare managed llama.cpp nodes for verified CUDA source builds

QIIP no longer attempts to download a Linux CUDA archive that upstream does not
publish. Managed llama.cpp setup downloads the pinned tag source, verifies its
SHA-256 before extraction, and builds CUDA-enabled `llama-server` and
`llama-quantize` binaries on the node. The default setup deadline for this path
is two hours:

```dotenv
INFERENCE_PROXY_PROVISIONING__LLAMACPP_VERSION=v0.4.1
INFERENCE_PROXY_PROVISIONING__LLAMACPP_SHA256=ef3d5b1907a391500ae11b5e61a8e2022e0deaac9790899cad9c4e02f03bfb9a
INFERENCE_PROXY_PROVISIONING__LLAMACPP_SETUP_TIMEOUT=7200
```

Upstream now publishes `v<major>.<minor>.<patch>` release tags and marks the
older `b<number>` build tags as nightly prereleases. The version setting accepts
both formats; the default follows the release tags. Deployments that pin a
`b<number>` tag with its own digest keep working unchanged, while deployments on
the previous default rebuild llama.cpp at the next managed setup because the
version is part of the immutable build identity.

Changing the version requires an explicitly configured matching digest. A
custom source mirror is selected through the validated
`INFERENCE_PROXY_PROVISIONING__LLAMACPP_SOURCE_URL` template. Ensure managed
nodes can reach the selected source and NVIDIA package repositories and have
enough local space for a CUDA build.

Managed setup and launch now require a verified NVIDIA GPU and never fall back
to CPU inference. Direct use of the scripts retains the existing standalone CPU
branch, but it is outside QIIP's managed-node support boundary. Validate a
disposable node from each GPU family before fleet rollout because the build is
specialized for the attached CUDA architecture. The supporting CPU backend is
built with `GGML_NATIVE=ON`; its producer CPU feature requirements are part of
the immutable build identity, and consumers must support those features. See §30
for artifact compatibility and rebuilding earlier profiles.

### 21. Use exact immutable GGUF artifacts

The short-lived `allow_patterns` field on `POST /admin/models/download` has
been removed. It could select multiple unrelated files and could not identify
one loadable split GGUF generation. Unknown request fields are now rejected,
so callers still sending `allow_patterns` receive 422 rather than a silently
different download.

For llama.cpp, send `engine: "llama_cpp"` plus an exact `gguf` object containing
the ordered repository-relative files and the entrypoint. Download status now
includes a stable `download_id`, the requested revision, the resolved commit
SHA, and the exact artifact identity. Setup requires that artifact's 64-character
`artifact_id`; a missing, unknown, or invalid artifact is rejected before a
host lease, QUADS lookup, SSH, driver installation, or CUDA source build.

`AUTOLLAMACPP_MODEL` and `AUTOLLAMACPP_QUANTIZATION` no longer select files.
Standalone launchers must provide `AUTOLLAMACPP_GGUF_PATH` and
`AUTOLLAMACPP_MODEL_ALIAS`. The path is relative to the mounted shared-export
root and must resolve beneath the configured NFS mount.

Artifact identity uses the resolved commit SHA, exact ordered file set,
entrypoint, and alias. Re-downloading a moving branch therefore creates a new
immutable generation instead of replacing the old one. QIIP deliberately does
not prune backing HuggingFace snapshots; coordinate retention only after
confirming no running or restartable node depends on them.

### 22. Map native GGUF snapshots from the shared export

The short-lived `<CACHE_DIR>/gguf/<artifact-id>/` publication tree is no longer
read or written. QIIP discovers standalone GGUF files and complete llama.cpp
split families directly from native Hugging Face snapshot directories. Existing
cache files therefore become selectable without republishing or moving model
data.

Before managed llama.cpp setup, configure the gateway-local root of the same
export mounted on each node:

```dotenv
INFERENCE_PROXY_HUGGINGFACE__SHARED_ROOT=/mnt/scratch
INFERENCE_PROXY_HUGGINGFACE__CACHE_DIR=/mnt/scratch/hub
INFERENCE_PROXY_HUGGINGFACE__NFS_EXPORT=storage.example.com:/exports/hf-cache
INFERENCE_PROXY_PROVISIONING__NFS_MOUNT_POINT=/srv/hf-cache
```

`CACHE_DIR` must resolve beneath `SHARED_ROOT`. In this example QIIP sends a
node-relative path beginning with `hub/models--.../snapshots/...`, which the
node resolves under `/srv/hf-cache`. Proxy-only and vLLM-only deployments may
omit `SHARED_ROOT`; a llama.cpp setup without a valid mapping returns 400 before
reserving the host or starting SSH work.

Artifact IDs remain identical for R2-compatible single-file artifacts and
complete split families whose files were already ordered from shard 1 through
N with shard 1 as the entrypoint, because their identity tuple is unchanged.
An older artifact containing several unrelated files, a noncanonical shard
order, or an arbitrary entrypoint is intentionally not reconstructible. Remove
any abandoned `<CACHE_DIR>/gguf` tree only after confirming that no out-of-tree
tooling depends on it; QIIP does not use it.

Deleting or partially pruning the backing snapshot makes its persisted
`artifact_id` unresolvable. GGUF discovery is independent of Hugging Face tree
manifest health, so a valid generation can appear in `gguf_artifacts` while the
same repository still increments `incomplete_count` or `unverifiable_count`.
Treat those counters as cache-health signals instead of assuming a visible GGUF
suppresses them. The dashboard also no longer chooses the first artifact: select
the exact entrypoint or quantization explicitly.

### 23. Let managed llama.cpp fit context and concurrency to available VRAM

Managed llama.cpp no longer assigns context, GPU layers, parallel slots, or
batch size from GPU-name heuristics. It invokes the pinned `llama-fit-params`
memory estimator and configures only the resulting plan. Set the free-memory
target:

```dotenv
INFERENCE_PROXY_PROVISIONING__LLAMACPP_FIT_TARGET_MIB=1024
```

The value is a positive MiB margin per GPU. The planner first maximizes the
guaranteed context per request up to the model's trained length, reducing it in
256-token steps only when one full-length request cannot fit. It then maximizes
parallel slots up to llama.cpp's 256-sequence limit. The unified KV pool is
sized to at least `context_per_slot * slots`, so the selected concurrency can
serve every slot at the guaranteed context rather than sharing a single
model-length pool.

The build profile changes from `cuda-portable-cpu-v1` to
`cuda-portable-cpu-v2-fit-concurrency` because managed nodes now install
`llama-fit-params` and expose unified-KV estimation in its pinned CLI. The first
setup after upgrade performs one new source build per existing GPU/build
identity; later setup remains idempotent. The exact CLI transformation digest
is recorded in `BUILD-INFO` and participates in that identity. Setup also
smoke-tests every planner flag against the built helper before publishing it.

QIIP still enforces its CUDA-only boundary: managed launch explicitly requests
all GPU layers and disables a second server fitting pass. After `/health`
succeeds, QIIP rejects the launch unless the runtime matches the plan, the KV
cache is unified, every model layer was offloaded, and post-load free VRAM meets
the configured target. Failed verification runs `stop-llamacpp.sh` before
provisioning is marked failed.

QIIP sets `AUTOLLAMACPP_MANAGED=1`. In that mode the launcher rejects
`AUTOLLAMACPP_CTX_SIZE`, `AUTOLLAMACPP_GPU_LAYERS`,
`AUTOLLAMACPP_PARALLEL`, `AUTOLLAMACPP_BATCH_SIZE`, and
`AUTOLLAMACPP_EXTRA_ARGS`; remove those variables from managed hosts before
retrying. Standalone script use retains them. Ambient `LLAMA_ARG_*` variables,
including `LLAMA_ARG_CTX_SIZE`, continue to be cleared before launch.

The gateway now has a separate typed channel for an exact managed policy. It
sets dedicated `AUTOLLAMACPP_MANAGED_*` values on the SSH command line rather
than accepting ambient host configuration. A complete custom policy supplies
context per slot, slot count, one matching F16 or Q8_0 K/V type, and the
per-GPU free-memory target. The launcher independently validates the 256-token
alignment, 1-256 slot bound, model training-context ceiling, and llama.cpp
aggregate-context limit, then runs one exact estimate before launch. This
partially supersedes the earlier statement that managed sizing cannot be
specified: gateway-authorized typed sizing is supported, while the five
standalone overrides and ambient `LLAMA_ARG_*` values remain rejected.

Fresh setup remains automatic and uses the global fit target. An implicit retry
of a registered llama.cpp node inherits its complete persisted request under
the lifecycle lease. Automatic retry recomputes effective sizing from current
free VRAM; custom retry replays the exact requested context, slots, cache type,
and reserve and fails closed if they no longer fit.

The provisioning log records `context_per_slot`, `slot_context_limit`, `slots`,
`aggregate_context`, `kv_unified`, `gpu_layers`, the configured fit target, and
post-load GPU memory from the node. Do not assume four slots: concurrency is now
a property of the selected model, quantization, GPU topology, and free-memory
target. `context_per_slot` is QIIP's simultaneous-capacity guarantee;
`slot_context_limit` is llama.cpp's maximum for one request; and
`aggregate_context` is the total unified KV pool. When the aggregate exceeds
the model training context, llama.cpp's `possible training context overflow` and
slot-capping warnings are expected and validated. A fitter-failure warning is
still fatal.

Managed servers run at llama.cpp verbosity 4 for their entire lifetime because
the pinned build exposes fit and offload evidence at the trace threshold. This
can evict older setup messages sooner from the bounded dashboard log while QIIP
tails startup, but the tail stops after `/health`, so later request traffic does
not change that retained provisioning record. Increase
`INFERENCE_PROXY_PROVISIONING__LOG_MAX_ENTRIES_PER_HOST` or
`INFERENCE_PROXY_PROVISIONING__LOG_MAX_BYTES_PER_HOST` if measurement shows the
default 1,000 entries or 1 MiB is insufficient. Runtime trace continues to
accumulate in `/var/log/llamacpp-serve.log`; include it in the node's log-rotation
policy.

### 24. Allow Q8 KV rescue while retaining a configurable reserve

The managed llama.cpp fit target remains configurable, but its default changes
from 1,024 MiB to 512 MiB per GPU:

```dotenv
INFERENCE_PROXY_PROVISIONING__LLAMACPP_FIT_TARGET_MIB=512
```

An explicitly configured value is unchanged during upgrade. Keep or raise the
old 1,024 MiB value when GPUs are shared or other CUDA allocations need the
additional headroom. The planner still fails closed when actual post-load free
VRAM is below the configured value.

Managed planning now prefers F16 K/V cache storage, as before, but retries the
entire plan with Q8_0 for both K and V when F16 cannot fully offload one request
at the 4,096-token floor. The Q8_0 attempt explicitly enables Flash Attention
in both estimation and serving. QIIP does not fall back to Q4, mixed K/V types,
or CPU layer spill. Models that cannot meet the minimum Q8_0 plan still fail
setup. Q8_0 can change generation relative to F16; inspect the emitted cache
types when comparing output across nodes.

The startup record now includes `cache_type_k`, `cache_type_v`, and
`flash_attn`. Post-health verification reads llama.cpp's allocated KV-cache
record and rejects a runtime whose cache types differ from the plan.

Pure recurrent-state models (Mamba- and RWKV-family architectures) allocate
fixed F32 recurrent state, ignore the requested cache types, and emit no
KV-cache record, so this verification rejects them after health. Such models
are unsupported by managed llama.cpp provisioning.

### 25. Move gateway configuration to YAML (optional)

Gateway settings can now live in modular YAML files instead of environment
variables: `conf/qiip.yml`, `conf/auth.yml`, and `conf/plugins.yml`, loaded
from `INFERENCE_PROXY_CONF_DIR` (default `conf/` relative to the working
directory). The checked-in `conf/*.yml.example` files are the reference; copy
them and edit. This migration is optional: environment variables keep working
and still override the YAML values, so nothing breaks until you move values.

Load precedence, highest first: app/constructor arguments, `INFERENCE_PROXY_*`
environment variables, YAML conf files (merged in filename order), `.env`,
built-in defaults. `INFERENCE_PROXY_CONF_DIR` must be visible to the process
that starts the gateway (shell export, wrapper script, or service unit
`Environment=`); it is only read from the environment, not from the YAML files.

A one-time migration script (`qiip-env-to-conf.py`, shipped with the
corresponding pull request, not in the repository) converts an existing
`.env` into the matching YAML file(s). It converts well-formed
`INFERENCE_PROXY_GROUP__FIELD` keys only, skips retired groups (for example
the removed `GATEWAY__*` keys) with a warning, writes the conf directory
`0700` and the files `0600`, refuses to overwrite existing files without
`--force`, leaves `.env` untouched, and reports any `INFERENCE_PROXY_*`
variables still exported in the process environment (those keep winning over
YAML by design). After reviewing the generated files, restart the gateway
(`sudo systemctl restart inference-proxy` when deployed with the packaged
`systemd/inference-proxy.service`, otherwise restart whatever supervises the
uvicorn process) and remove the migrated keys from `.env` when the YAML is
trusted. Keep the `.env` file present even when it is empty: the packaged unit
uses `EnvironmentFile=/opt/inference-proxy/.env`, and a missing file fails the
unit at start.

Secrets (admin password, OAuth client secret, session secret, HuggingFace
token, BMC password) can remain in the environment or `.env`; the YAML
examples keep them as `null`, and `null` means unset, so the environment,
`.env`, or defaults still apply and a copied example never clobbers a secret.
The examples set the admin password to an empty value so an unedited copy
fails startup instead of enabling a known credential.

One validation relaxation: `INFERENCE_PROXY_LLMFIT__INSTALL_URL` now accepts
repeated `{version}` placeholders, matching the shipped default release URL
(which uses the version in both the path and the asset name). Setting that
option to the default value previously failed validation; mirrors and custom
URLs with a single `{version}` keep working.

### 26. Durable provisioning attempt logs

Provisioning now stores evidence in `data/provisioning-logs.sqlite3` by default.
Place this file on a persistent local volume writable by the gateway service;
include it in backups. The existing in-memory log settings still bound live
buffers. The `provisioning.log_*` keys in `conf/qiip.yml.example` configure durable
retention, node/gateway byte budgets, and retrieval intervals; matching
`INFERENCE_PROXY_PROVISIONING__LOG_*` environment variables remain supported.
The gateway fails startup if the database is not writable. Its payload budget
must cover one attempt; the node total must cover twice its per-attempt record
budget because half is reserved for raw tails. The node log root must be a
dedicated absolute directory, not `/`.

New setup attempts upload the node recorder and require node Python 3.9+ with
SQLite. The SSH account needs access to `/var/lib/qiip/provisioning-logs` and the
relevant service journals. Missing journals are reported in the attempt manifest.
Pre-upgrade logs are not imported and no backfill is performed.
Gateway shutdown leaves detached node commands running; only explicit teardown
cancellation sends the node a cancel request. After restart, use
**Provisioning history → Retrieve from node** to recover missed evidence; the
operation remains marked interrupted until an operator assesses its outcome.

Managed engine starts now retain a bounded, attempt-specific raw engine tail in
the node log directory. Startup validation reads that same file. Direct script
invocations retain their usual `/var/log/*-serve.log` destinations. Downloaded
bundles contain a JSONL manifest followed by records and may include sensitive
model/tool output; they remain behind the existing administrative authorization.

### 27. Self-service onboarding moves normal users to `/start`

This changes what signed-in non-admin users see and how they get tokens. No
configuration is required; read it before upgrading a gateway that already has
Google users.

- **One page for normal users.** After sign-in they land on `/start`, and
  `/dashboard`, node detail pages, `/models`, `/profile`, and the
  token and admin pages all redirect them there. The read-only fleet and node
  views they had before are gone. Admin-role users and the local admin keep
  every page and are redirected away from `/start`. Users on the
  `auth.admin_only_tokens_full_access` trust list are sent to `/profile`
  instead, where they keep minting pinned and unscoped tokens; the `/start`
  flow refuses them because its mint would revoke those tokens.
- **Admins keep the leaderboard.** `/leaderboard` renders the non-admin
  ranking for admin-role users and the local-admin session; admin rows are
  excluded by default (an admin viewer can opt in with the **Include admin
  users** checkbox, RFE #271), and the token manager half of the page stays
  with normal users (admins manage tokens on `/profile`). The HTTP Basic
  admin has no session for the page's own requests and is redirected to
  `/dashboard`. The ranking endpoint (`GET /onboarding/leaderboard`)
  answers every authenticated viewer.
- **`POST /profile/tokens` is admin-only** (admin role or the full-access
  trust list). Other normal users get `403`, including
  for `name: agent-config`. Scripts that minted tokens as a normal user must
  move to `/start`, or the user needs the admin role.
- **Existing tokens keep working until the user mints a new one.** A user who
  already has tokens sees the newest one on `/start`, labelled as able to use
  every model and read-only. Creating a token there revokes **all** of that
  user's older tokens at once (pinned tokens and the agent-config key
  included), so tools configured with them must be set up again. Tell users
  before they click through.
- **New tokens are model-scoped.** Requests for a model outside the token's
  list are refused with `403 model_not_permitted`, and `/v1/models` narrows to
  the token's models when a scoped token is presented. Anonymous listing and
  unscoped tokens behave as before.
- **Scope needs token enforcement to mean anything.** With
  `auth.enforce_api_tokens=false` (the default) a client can drop the bearer
  token and use any public model anonymously. Set it to `true` if model scope
  is meant as a restriction rather than a convenience.
- **Database migration is automatic.** On first start the auth database
  (`auth.db_path`) gains `tokens.model_scope`, `tokens.derive_nonce`, a
  `setup_links` table, and a unique index allowing one active onboarding token
  per user. Existing rows are untouched. Back the file up first; a downgraded
  build ignores the new columns.
- **Set `oauth.redirect_uri` to the public HTTPS callback URL.** Setup links
  and the configs they write use exactly its scheme, hostname, and port, such as
  `https://qiip.example` from `https://qiip.example/auth/callback`. Host and
  forwarded headers cannot select a different origin, including when a client
  reaches the gateway directly. Alternate `oauth.allowed_redirect_hosts` names
  still work for OAuth callbacks, but setup always uses the configured origin.
  Ensure that origin is reachable by every setup client. When the setting is
  absent, setup-link creation and downloads of valid links return `503` without
  exporting credentials or widening token scope. Old links cannot bypass this
  requirement. The OAuth credential triple must still be configured together.
- **Treat proxy access logs as sensitive.** `/s/{id}` links are credentials
  for 15 minutes. The gateway redacts them in its own request log, and the
  launchers turn off uvicorn's access log (`python -m inference_proxy.serve`,
  and `--no-access-log` in `systemd/inference-proxy.service`); add
  `--no-access-log` to any other uvicorn command line. The bundled
  `nginx/nginx.conf` redacts them through a `map` on `$request`. An
  `/etc/nginx/nginx.conf` that was edited by hand is never replaced, so copy
  that `map` and the `log_format` change into it.
- **Setup scripts leave configs they cannot merge untouched.** A JSON config
  with comments or trailing commas (OpenCode accepts JSONC), or a Codex
  `config.toml` that would not parse after the merge, is left as it was and
  the script exits `1` with a message. A hand-written
  `[model_providers.qiip]` table (the manual Codex setup in the README) is
  replaced by the managed one.
- **`auth.session_secret` now protects tokens too.** Onboarding tokens are
  derived from it, so the secret plus the auth database is enough to recover
  them. Rotating it keeps existing tokens valid on `/v1` but blocks
  re-exporting them; users are then asked to create a new token.

### 28. Catalog profiles and automatic model placement

`placement.enabled` now defaults to `true`. With QUADS configured and the
approved artifacts present, eligible free hosts are provisioned automatically
using only the catalog models and their pinned configurations. Set
`placement.enabled: false` before upgrading to opt out. Existing explicit
`false` settings remain effective.

- **Node records gain two fields.** `/nodes/<host>` values now carry `gpus`
  (the node's own `nvidia-smi` inventory) and `placement` (set only on nodes
  automatic placement provisioned). Existing records load unchanged. A
  gateway without profile support cannot read profile node records; see
  [Rollback](#rollback).
- **Manual teardown suspends automatic placement for the host.** Teardown,
  force teardown, and cancellation through `DELETE /admin/nodes/{host}` now
  persist an opt-out before starting teardown. It survives node deletion and
  gateway restarts, including when placement is disabled or QUADS is absent.
  If suspension cannot be saved, teardown returns `503` without cancelling an
  active provisioning task. The handler inspects the operation first, saves
  suspension, then cancels only that inspected operation; if it was replaced,
  the request returns `409` without cancelling its replacement.
  If cancellation or subsequent lease acquisition fails, the response explains
  that automatic placement remains suspended: retry teardown or resume it.
  A `503` can therefore leave a visible suspension even when teardown did not
  run. If another admin resumes placement during cancellation, the handler
  checks suspension under the teardown lease and returns `409` without stopping
  the node or recreating the suspension. Failed teardown also keeps suspension.
  Scheduled teardown and automatic recovery do not create suspensions.
- **Resume from Admin > Automatic Model Placement > Suspended hosts**, or use
  `DELETE /admin/placement/suspensions/{host}`. The host becomes eligible on a
  subsequent placement pass; GPU qualification, availability, ownership,
  exclusions, and retry limits still apply. Resume returns `409` during a host
  lifecycle operation. Manual setup and claim reset do not implicitly resume
  automation. `GET /admin/placement` includes `suspended_hosts` even with
  placement disabled or QUADS absent.
- **Back up `/placement/suspensions/` alongside `/placement/claims/` and `/nodes/`.**
  Suspension keys are persistent and unleased. Their presence blocks placement
  even if the stored value cannot be parsed.
- **A new etcd prefix, `/placement/claims/`.** Claims are persistent, unleased
  keys. Back them up with `/nodes/`. Deleting a claim by hand releases its host
  to the next placement pass; prefer `DELETE /admin/placement/claims/{host}`.
- **Managed llama.cpp nodes need a rebuild-free setup pass.** `setup.sh` now
  also checks that `llama-server` accepts the profile options (`q4_0` KV,
  `--spec-type`, draft cache types). The pinned v0.4.1 build passes; a custom
  older pin fails at setup with "does not accept the catalog profile CLI".
- **New llama.cpp sizing policy `profile`.** `auto` and `custom` behave as
  before, still restricted to f16 and q8_0 KV. To override a profile on one
  node, assign it an owner first, then use
  `POST /admin/nodes/{host}/llamacpp/relaunch`. Taking ownership removes it
  from automatic placement. A successful relaunch replaces the profile with
  the requested policy; a failed relaunch restores the verified profile.
  Nodes still controlled by automatic placement refuse custom relaunch with `409`.
- **`PATCH /admin/nodes/{host}/owner` can now answer `409`.** It reserves the
  host like every other lifecycle operation, on all nodes and not only on
  automatic placements. While setup, relaunch, teardown or an automatic
  placement holds the host, the request is refused at once with a message
  naming the cause, and nothing is written. Repeat it when the operation
  finishes. Scripts that assumed this call always succeeds on a registered
  node need to handle `409`.
- **QUADS GPU matching uses the product name.** A host is an L4 when its
  QUADS GPU model contains `AD104GL [L4]`, and an A30 when it contains
  `GA100GL [A30`. The chip code alone also matched other cards (for example
  the RTX 4000 Ada). Check `GET /admin/placement` after upgrading: hosts whose
  inventory string lacks the bracketed name are no longer candidates.
- **Placement reads the host's node record from etcd before a launch.** A
  record the in-memory registry has not loaded yet (for example right after
  starting while etcd was down) or cannot parse blocks the host, reported as
  `blocked: ...` under skipped hosts, instead of being treated as free.
- **A placed node that fails later is retried.** An active claim whose node
  became `failed` (for example after a failed teardown and a resume) turns
  into a failed claim with a fresh attempt budget and is retried after
  `placement.retry_backoff_seconds`.
- **`GET /admin/placement` no longer answers `503`** when suspensions cannot
  be read. It returns the rest of the status with the problem in `error` and
  an empty `suspended_hosts`.
- **`placement.max_attempts` counts attempts since the last success.** An
  attempt interrupted by a gateway restart is counted, a limit lowered between
  restarts applies to existing claims, and a successful provision resets the
  count. Every launch, including the first on a host and the first after a
  claim reset, asks the host for running setup or start commands first.
- **Placement waits for a pending QUADS move.** When an assignment ends,
  QUADS reports the host available at once but runs the move back to its
  default cloud minutes later, and that move powers the host off. Placement
  now reads `GET /api/v3/moves` on every pass and again at launch, and a host
  with a pending move is skipped as "QUADS has a pending move for the host":
  no attempt spent, claim and error untouched, reconsidered on the next pass.
  A host already listed in the pass snapshot is skipped before any probe; one
  that only starts moving after the pass planned is refused at the launch.
  Manual managed setup (`POST /admin/nodes/setup`) answers `409` for such a
  host and `503` when the moves cannot be read. The gateway needs read access
  to `/api/v3/moves` (served by QUADS 3.0.2); a pass whose moves read fails
  places nothing, also skips claim settling and teardown bookkeeping for that
  pass (the schedule enforcer is unaffected) and reports it in `error`, and a
  QUADS without the endpoint leaves placement idle until it is upgraded.
- **New `quads.stale_after_seconds` (default 900).** A pass makes no decision
  from a QUADS inventory snapshot older than this. A pass that is already
  stale reports the snapshot age in `error`; a launch refused because the
  snapshot aged during the pass reports the same age under that host in
  `skipped_hosts`. The poller keeps its last good data through an outage, and
  the default leaves room for roughly two missed polls at the default
  interval; request time and failed polls age the snapshot too, so this is
  headroom, not a fixed tolerance. `quads.poll_interval`,
  `quads.schedule_check_interval` and `quads.schedule_lookahead_hours` must
  each be at least 1, and the bound must be at least 60 and at least twice
  the interval, checked at startup where placement runs (QUADS configured and
  `placement.enabled`); a deployment with placement off, or without QUADS, is
  unaffected by the interlock. The 900 default is checked too, so a
  deployment that already sets `quads.poll_interval` above 450 must raise
  `stale_after_seconds` to twice the interval, or lower the interval, before
  restarting.
- **Before upgrading with placement enabled:** configure QUADS, download each profile's files
  with `POST /admin/models/download` at the revisions the catalog pins, check
  `GET /admin/placement` shows every profile's files as present, list any host
  that must stay out in `placement.exclude_hosts`, and leave
  `placement.require_qualified_gpu` on so a profile only lands on GPU products
  it has been validated on.

### 29. Node command transport and CUDA build identity

Managed node commands now travel through SSH and recorder stdin. Environment
values, including `HF_TOKEN`, no longer appear in the launching shell's process
arguments. Manual script environment variables and managed relaunch settings are
unchanged, and provisioning log redaction still applies.

llama.cpp `BUILD-INFO` now records `cuda_toolkit`, the full version reported by the
resolved `nvcc`. That full version is part of each source-built installation's
identity, so a source fallback produces a different installation when it changes,
including a toolkit patch update. Compatible selected-profile packages can be
reused across local toolkit patch updates as described in §30. Existing
installations without this marker need a new package on their next setup. A
source fallback requires a readable compiler version before compiling.

### 30. Reuse verified llama.cpp artifacts and bound source builds

New llama.cpp setups use the `cuda-native-cpu-v4-artifact` profile and schema 4.
Its sealed package includes all three tools, a CUDA execution probe, native CPU
settings, bundled CUDA/compiler libraries, and source/transformation/compiler/OS
identity. Every consumer CPU must support all recorded producer CPU features;
source builds require uniform CPU features on the producer. Executables embed
`$ORIGIN/../lib` as their RPATH so direct tools and diagnostics load bundled
libraries without a toolkit or `LD_LIBRARY_PATH`.
Older installations remain available for rollback; their next setup needs a new
package. Compatible local packages are reused without downloading a catalog or
installing a toolchain. A selected-profile package no longer rebuilds solely
because a local compiler or CUDA toolkit patch version changes.

To distribute builds between nodes, publish packages on representative GPU
producers and configure both `LLAMACPP_ARTIFACT_CATALOG_URL` and
`LLAMACPP_ARTIFACT_CATALOG_SHA256` under `INFERENCE_PROXY_PROVISIONING__`.
`LLAMACPP_ALLOW_SOURCE_BUILD=false` requires a verified matching local or remote
artifact; the default remains `true`. Catalog updates require a new pinned
digest. See the [producer workflow](auto-llamacpp/README.md#produce-and-distribute-a-catalog).

Source fallback now reserves 2 GiB of available RAM and budgets 4 GiB per job,
with `LLAMACPP_BUILD_JOBS` as an optional ceiling (`0` means automatic). The
defaults require at least 6 GiB available RAM, 12 GiB of build space, and 4 GiB
of installation space. Requirements add when both paths share a filesystem.
Setup can choose alternate scratch storage for both the CUDA probe and the
engine build, and proves CUDA execution before compiling the engine.
Source/archive checksums and transactional activation
remain mandatory. Check artifact hit/miss, fallback reason, resource and timing
markers in attempt logs before fleet rollout.

### 31. Size managed vLLM launches from available memory

Managed vLLM setup now sizes the launch on the gateway from the selected
devices' free VRAM, the model's weights and quantization, the KV cache, and a
per-profile runtime overhead. The planner chooses context, batching, tensor
parallelism, dtype, and attention backend consistently with the selected
runtime profile, records its estimate and reserve, and emits a
`qiip_vllm_plan` record. When the operator requests no model, the largest
catalog model the budget supports is selected and the selection policy is
recorded; an explicitly requested model is never replaced. A value the operator
set explicitly — context, tensor-parallel size, utilization, or dtype — is never
silently rewritten: if it does not fit, provisioning stops with a reason.

Automatic utilization is capped to the measured free VRAM so the plan pre-empts
vLLM's own free-memory refusal instead of tripping it. Recognized memory
failures during an automatic launch are retried under a bounded, logged policy
that stops the failed engine, recomputes the plan from current memory, and
records each adjustment. The attempt budget is
`INFERENCE_PROXY_PROVISIONING__VLLM_MEMORY_RETRY_MAX_ATTEMPTS` (total attempts,
default 4; 1 disables retries). A fully explicit configuration yields no
adjustments and is never retried. The requested and effective settings, the
adjustment reasons, and the memory estimate are persisted with the node as
`vllm_runtime` and shown on the node-detail dashboard. Hosts whose GPU memory
cannot be measured fall back to the previous single-attempt launch and record
no runtime state, but they still run the serving gate described in section 34;
that evidence lands in the durable attempt log instead.

### 32. Setup resume and bounded transient retries

Setup now persists its plan inputs, per-stage checkpoints, attempt
relationships, and retry history in the durable attempt database instead of
re-running every stage after an interruption. Each attempt derives a plan id
from a canonical digest of the inputs that change what setup does: the engine,
model and artifact, NFS export, the content digest of the uploaded script
bundle, and the API port. A later attempt resumes only stages whose recorded
checkpoint carries the same plan id and whose stage-specific verifier still
passes on the node. Changing any input invalidates every checkpoint, so the
affected stages run again. `generation_activate` is always re-run and never
resumed because it is the cheap step that makes a freshly separated engine
upload live.

The vLLM sync and the llama.cpp source build are now resumed rather than
repeated: each verifier re-derives the sealed runtime from the same marker and
republishes the runtime selection the way a fresh install would. The CUDA probe
(`cuda_proof`) intentionally re-runs every attempt because it must reflect the
current driver and device state before a reboot decision. For llama.cpp the
proof is deferred to the installer, so the `llamacpp_install` verifier re-runs
it before the stage can be skipped; a proof failure re-runs the stage and
reaches the same reboot handling.

Only recognized transient download, repository, and SSH transport failures are
retried automatically, under bounded exponential backoff with jitter
(`STAGE_RETRY_MAX_ATTEMPTS`, `STAGE_RETRY_BASE_DELAY`, `STAGE_RETRY_MAX_DELAY`,
`STAGE_RETRY_JITTER`). The gateway reconciles remote ownership and stops a
failed engine before each retry. Invalid configuration (bad credentials,
missing immutable artifacts, untrusted certificates), unsupported hardware,
and explicit maintenance boundaries are never retried automatically. Setup now
runs under an engine-specific total deadline — `LLAMACPP_SETUP_TIMEOUT` or the
new `VLLM_SETUP_TIMEOUT` — and a run that exhausts its own deadline is terminal
rather than being mistaken for a socket timeout and retried.

Operators see the attempt number, retry count, current stage, the percent of
ordered setup stages passed, and the next operator action on the provisioning
history and node-detail views. The stage-progress percentage uses pipeline
position per engine, so a host that legitimately skips an optional stage still
reaches 100% when the terminal stage completes.

### 33. The chat playground requires a signed-in viewer

This changes who can use the browser playground at `/chat` and how its requests
are authenticated. No configuration is required.

- **The playground is no longer public.** An anonymous visitor gets the
  sign-in page instead of the chat shell.
- **A signed-in normal user chats with their own token.** The page reveals it
  through `POST /onboarding/token/reveal` (the endpoint the token Copy action
  already uses) before every turn, so a token replaced in another `/start` tab
  is followed, and sends it as a bearer token plus `X-Qiip-Require-Token: 1` on
  every `/v1` call. Each turn is recorded against that token (AUTH-04) with the
  usage the backend reports for the stream (`stream_options.include_usage`),
  the model selector lists only the models that token may use, and node
  selection resolves to the user's non-admin scope. Under
  `auth.enforce_api_tokens=true` the playground authenticates like any other
  client instead of failing with `401`.
- **A credential that no longer resolves is refused, never anonymized.** The
  strict-auth request header asks the gateway to reject an absent or
  unresolvable token with `401 invalid_api_key` even while anonymous access is
  enabled, so a token revoked between the reveal and the turn can never be
  served as an anonymous, unrecorded request. Ordinary clients keep the
  documented enforcement-off fallback exactly as before.
- **Admins keep the anonymous playground.** The page shell tells the script
  that an admin viewer (admin role, the full-access trust list, or the local
  admin) chats anonymously, so it never asks for a token: their calls carry no
  credential and are not attributed, exactly as before. The reveal endpoint
  refuses those viewers anyway (`403` for an admin role or a full-access user,
  `401` for the local admin, which has no user row).
- **A failed reveal disables the playground instead of falling back to
  anonymous calls.** Without a personal token, or with a pre-onboarding token
  whose value cannot be re-derived, the model selector stays disabled and shows
  the reveal endpoint's message with a link to `/start`.
- **Admin-only servers stay out of the playground.** Anonymous calls (the admin
  playground included) and a signed-in normal user's token both resolve to a
  non-admin node scope, so a model served only by an admin-only node is neither
  listed nor routed to.

### 34. Managed vLLM nodes prove identity before registration

A managed vLLM setup that reaches `/health` is no longer registered as healthy
on the strength of the health endpoint alone. Before registration, the gateway
requires evidence that belongs to the current launch:

- The process listening on the configured API port must be a `vllm serve`
  process, report the requested model, run the selected runtime path when one
  was published, and be young enough to belong to this launch.
- `/version` must report a runtime version; `/v1/models` must report the
  expected model. When the model card reports `max_model_len`, it must match
  the planned value.
- One bounded chat or completion request must produce a real completion. The
  completion fallback is intentional: a model without a chat template can be
  certified through `/v1/completions`.

Any failure after `/health` is terminal. The gateway stops the engine, does not
register the node, and does not hand the failure to the memory-retry policy,
because a wrong process or model is not repaired by shrinking the context. On
planned hosts the verified model, runtime version, revision, generation, and
process id are persisted under `vllm_runtime.serving`; plan-less hosts keep the
legacy runtime shape and record the same evidence in the attempt log. A node
that was verified before this change keeps its stored state; a newly verified
node adds `serving` and exposes it on the node-detail dashboard.

Four settings bound the gate under
`INFERENCE_PROXY_PROVISIONING__`:

- `VLLM_VERIFY_TIMEOUT` (default 30 seconds) is the total deadline for each
  `/version` and `/v1/models` identity request.
- `VLLM_INFERENCE_PROBE_TIMEOUT` (default 120 seconds) is the per-request
  deadline for the bounded inference probe. A rejected chat probe gets a fresh
  budget for the completion fallback.
- `VLLM_INFERENCE_PROBE_MAX_TOKENS` (default 1) is the token budget for that
  probe.
- `VLLM_PROCESS_START_SLACK` (default 30 seconds) is the tolerance when
  comparing process age to the launch duration; it covers `etimes` rounding and
  a backward gateway clock step.

If the first managed setup after upgrading fails at this gate, inspect the
attempt log for the rejected endpoint, the serving model, or the stale-listener
reason before changing the model or the memory plan.

## Artifact Sources and Mirror Policy

There is no single global mirror switch. Each source has a different trust and configuration boundary.

| Artifact source | How it is selected | Integrity boundary | Mirror procedure |
|---|---|---|---|
| NVIDIA `.run` installer used by `setup.sh` | Node-side `NVIDIA_DRIVER_URL`; the gateway does not forward a URL setting | `AUTOVLLM_NVIDIA_DRIVER_SHA256`, normally populated from `PROVISIONING__NVIDIA_DRIVER_SHA256` | Point the node-side variable at a mirror serving byte-identical content, or configure the matching custom digest with the custom version. |
| LLMFit archive used by `setup.sh` | Node-side `LLMFIT_URL`; the gateway forwards version and digest but not this URL | `AUTOVLLM_LLMFIT_SHA256`, normally populated from `LLMFIT__SHA256` | Point the node-side variable at byte-identical mirrored content. When invoking setup through QIIP, arrange the variable in the node's SSH environment or customize the shipped bundle. |
| On-demand LLMFit runner install | `INFERENCE_PROXY_LLMFIT__INSTALL_URL` | `INFERENCE_PROXY_LLMFIT__SHA256` | Set the validated HTTP(S) `{version}` URL template and matching digest. Configure this separately from the setup-script URL. |
| llama.cpp source archive | `INFERENCE_PROXY_PROVISIONING__LLAMACPP_SOURCE_URL` with the pinned `LLAMACPP_VERSION` | `INFERENCE_PROXY_PROVISIONING__LLAMACPP_SHA256`; verification happens before extraction or build | Point the validated `{version}` URL template at a mirror serving byte-identical tag archives, or configure the matching digest with a custom version. Source fallback compiles CUDA-enabled binaries when allowed and no compatible artifact is available. |
| llama.cpp build catalog and packages | `INFERENCE_PROXY_PROVISIONING__LLAMACPP_ARTIFACT_CATALOG_URL` | The catalog SHA-256 pins package URLs, archive digests, sizes and source/profile/ABI identities; setup validates the complete package and CUDA execution | Publish verified packages to the mirror first, then atomically publish its catalog and update the gateway's catalog digest. |
| HuggingFace model snapshots and GGUF files | Repository ID, optional requested revision, and exact GGUF file set in the administrative download request | Download status records the resolved immutable commit; native discovery binds that commit to one standalone GGUF or complete split family and an exact entrypoint | Pre-seed the standard HuggingFace cache on the declared NFS export. QIIP does not provide a separate model-hub mirror URL. A resolved commit records reproducibility but is not an independently configured content digest. |
| uv bootstrap binary | Pinned GitHub release in `setup.sh` and `auto-vllm/.uv-version` | Vendored checksum from Astral's release assets | Air-gapped nodes may preinstall the exact pinned uv version at the expected path. Changing the download source requires a reviewed bundle change. |
| vLLM, FlashInfer, and Python dependencies | `auto-vllm/pyproject.toml` plus `auto-vllm/uv.lock` | Registry artifact hashes for the full installable closure; source builds are refused | Regenerate and review the node project and lock for a custom index. Runtime `FLASHINFER_INDEX_URL` overrides are rejected. A pre-seeded uv cache may be used only when it satisfies the frozen lock. |
| DNF and CUDA RPM packages | Node repository configuration; setup also enables NVIDIA's RHEL 9 CUDA repository | Repository metadata and RPM signatures | Manage mirrors through node repository policy or a reviewed setup-bundle customization. QIIP has no gateway-level DNF mirror setting. |

The node-only `NVIDIA_DRIVER_URL` and `LLMFIT_URL` variables are intentionally documented as node-local controls rather than application settings. A mirror serving different bytes must never be accepted under the committed default digest.

## Client-Visible Compatibility Changes

### Inference API

| Classification | Change | Client action |
|---|---|---|
| **New surface** | Retry-loop exhaustion sets OpenAI error `code` to `failover_exhausted` and adds `X-Inference-Proxy-Failover: exhausted` plus `X-Inference-Proxy-Attempts: <n>`. The HTTP status is the last attempted upstream status; transport failures without an upstream response map to 502, and timeouts map to 504. | Treat the marker as “the configured attempt loop ended after at least one backend failure,” not as proof every fleet node was tried. Preserve handling for the accompanying HTTP status. |
| **Behavioral break** | `ROUTING__MAX_RETRIES` was replaced by `ROUTING__MAX_ATTEMPTS`, which counts total attempts including the first request. The removed name is silently ignored. | Rename the variable and increase existing values by one when preserving the old maximum attempt budget. |
| **Behavioral break** | Streaming no longer commits HTTP 200 before contacting an upstream. Pre-stream failures can return 502, 503, 504, or a preserved upstream 5xx response. | Ensure streaming callers handle non-200 responses before parsing SSE. |
| **Behavioral break** | Streaming response headers wait for a successful upstream handshake. The complete retry phase is bounded by `ROUTING__TIMEOUT`, so header latency can be as high as that total deadline. | Set client header timeouts above the configured routing timeout plus expected network overhead. |
| **Correctness fix** | Retryable non-streaming 5xx and transport failures now fail over to another eligible node and count against the circuit breaker. | Remove workarounds that manually retried every 5xx without considering the proxy's attempt budget. |
| **Correctness fix** | Upstream 4xx responses pass through verbatim, are not retried, and do not carry the exhaustion marker. A 4xx is neutral circuit-breaker evidence: it neither increments failures nor clears earlier failures. | Expect upstream `error.type`, `error.code`, `param`, and other fields to survive unchanged. Remove wrapper-specific parsing workarounds. |
| **Correctness fix** | Chat messages preserve tool calls, `content: null`, multimodal content parts, and additional OpenAI-compatible fields. Completion prompts preserve string, string-array, token-ID, and nested token-ID forms. | Remove client-side transformations that existed only to prevent the proxy from stripping these fields; retaining them can cause duplicate handling. |
| **Behavioral break** | `/v1/models[].owned_by` now reports the registered node's engine (`vllm` or `llama_cpp`) instead of always reporting `vllm`. | Treat `owned_by` as backend metadata rather than a constant. Do not filter otherwise valid models solely because the value is not `vllm`. |
| **New surface** | `GET /v1/models` rows carry additive per-model metadata (RFE #307): derived `max_model_len` and `display_name` plus optional `model_metadata` configuration (`display_name`, `max_model_len`, `max_output_tokens`, `input_modalities`, `reasoning`, `supported_reasoning_levels`, `default_reasoning_level`), each mirrored as JSON text under `metadata`. Fields are absent when neither derived nor configured, and `display_name` can expose an operator-set node name on this unauthenticated endpoint. | No action required; optionally configure `INFERENCE_PROXY_MODEL_METADATA__MODELS` or `model_metadata:` in `conf/qiip.yml` for facts the gateway cannot observe. |
| **Defined boundary** | After a streaming response has started, an upstream failure is not retried. The proxy emits an OpenAI-format error event followed by `[DONE]`. | Treat a mid-stream error as terminal and do not concatenate a second backend's output onto the partial response. |
| **New surface** | `POST /v1/messages` and `POST /v1/messages/count_tokens` (Anthropic Messages API, used by Claude Code) and `POST /v1/responses` (OpenAI Responses API, used by Codex) are forwarded to nodes serving the requested model, with the same token authentication, routing, failover, and usage tracking as chat completions. `/v1/messages` also accepts the token as `x-api-key`, which still authenticates when a bearer token sent with it does not resolve. | Point Claude Code at the gateway root and Codex at `/v1` with `wire_api = "responses"`. An adopted server that does not implement these APIs returns its own 404. |
| **New surface** | On `/v1/messages`, qiip's own errors (401, 403, 404, 503, failover exhaustion) use Anthropic's `{"type": "error", "error": {...}}` envelope, with the qiip code in `error.code`. A mid-stream failure is an `event: error` frame on `/v1/messages` and an `event: response.failed` frame on `/v1/responses`; neither format ends with `[DONE]`. | Anthropic and OpenAI SDKs read these natively. Custom clients should not wait for `[DONE]` on these routes. |
| **New surface** | Streamed SSE events keep their `event:` names. Chat and text completion streams carry none, so their bytes are unchanged. | None for OpenAI-compatible clients. |
| **Defined boundary** | On `/v1/messages` and `/v1/responses`, system and developer messages that come before the conversation join the system prompt (`instructions` for Responses). Later ones reach the model as user messages at the same position, wrapped in `<system-reminder>` tags, so strict chat templates accept them without defeating the backend's prompt cache. | Send instructions that must stay system-level before the first user message. |
| **Defined boundary** | The Responses API is served statelessly. `previous_response_id` and stored-response retrieval are not supported. | Send the whole conversation each turn, as Codex does with `store: false`. |

No failover marker is added when no backend attempt occurred, such as when no node serves the requested model. A non-retryable error returned after one attempt is also not marked as exhausted.

Node records now accept and ignore unknown additive fields during
deserialization. This permits mixed-version gateways to read records written by
a newer peer without discarding the node. Records now include nullable
`artifact_id`: older gateways ignore this additive field, while records written
before it existed load with `artifact_id: null`. The `engine` value itself
remains a closed enum: an unrecognized engine string makes the record invalid
and the watcher excludes it, so introduce new engine values only with an
ordered gateway rollout. Do not rely on artifact identity until every gateway
that may provision or display the node understands the field.

Records also include nullable `llamacpp_runtime` after a successful managed
llama.cpp setup. It contains the requested sizing policy, verified effective
configuration, per-GPU post-load memory, and an ISO-8601 UTC observation time.
Older gateways ignore this additive field, and records created before this
change load with `llamacpp_runtime: null`. Do not rely on the runtime snapshot
until every gateway that may provision or display the node understands it.

### Administrative API and browser interfaces

| Classification | Change | Client action |
|---|---|---|
| **Security break** | `/admin/*` and `/dashboard*` require HTTP Basic authentication. | Configure the shared credentials in scripts, monitoring, and browser sessions. |
| **Security break** | State-changing POST, PUT, and PATCH endpoints require `Content-Type: application/json`; unsupported content returns 415. | Send JSON rather than form, multipart, or plain-text bodies. |
| **New surface** | Setup returns 429 when the configurable provisioning limit is full, including the active count and limit in `detail`. | Retry after another setup completes; teardown remains available and should not be blocked behind setup retries. |
| **Behavioral break** | `POST /admin/nodes/pool` self-setup adoption distinguishes a missing `/health` endpoint (HTTP 404/405/501) from an explicit unhealthy response. An authoritative unhealthy `/health` (such as 503) now refuses adoption rather than registering a HEALTHY node. A custom `port` is rejected for a plain pool registration unless `self_setup` is true, because that node is later provisioned on the configured default port. | Adopt a server only when `/health` is 200 or genuinely unavailable; an explicitly unhealthy server is not admitted. Send a custom `port` only with `"self_setup": true`. |
| **Correctness fix** | The background health checker treats a missing `/health` endpoint as optional for a self-setup node, falling back to `/v1/models`; an authoritative unhealthy `/health` response is still a failure. Managed nodes keep requiring a healthy `/health`. | Expect a self-setup node whose `/health` is 404/405/501 to remain routable as long as `/v1/models` responds; it is still demoted when `/v1/models` stops answering or `/health` returns an explicit unhealthy status. |
| **New surface** | `/admin/nodes` and `/admin/models/catalog` can return `X-Inference-Proxy-Data-Degraded` with `provisioning-tasks` or `model-catalog`. | Surface the degraded state instead of treating missing task fields or an empty catalog as authoritative. |
| **Correctness fix** | A duplicate model-download POST returns 200 with the existing status; a newly accepted download returns 202. | Accept both success codes and inspect the returned download state. |
| **Behavioral break** | Model downloads reject the removed `allow_patterns` field. llama.cpp downloads require an exact `gguf.files` and `gguf.entrypoint`; setup requires the resulting `artifact_id`. | Update direct administrative clients to the exact-artifact contract and handle 422 for obsolete request bodies. |
| **New surface** | Download status records `download_id`, requested and resolved revisions, and exact artifacts. The catalog returns validated GGUF generations in `gguf_artifacts`, separate from full vLLM `models`. | Persist the resolved SHA and artifact ID when reproducibility matters. Keep the backing native snapshot while any node depends on that ID. |
| **Behavioral break** | GGUF artifacts are discovered from native Hugging Face snapshots instead of the removed `<CACHE_DIR>/gguf` publication tree. Valid GGUFs remain visible even when their repository is incomplete or unverifiable, and the dashboard does not select the first artifact automatically. | Configure `HUGGINGFACE__SHARED_ROOT` before managed llama.cpp setup, preserve native snapshots referenced by nodes, inspect cache-health counters separately from `gguf_artifacts`, and select the exact GGUF entrypoint explicitly. |
| **Behavioral break** | Managed llama.cpp setup uses the pinned estimator to maximize per-request context and then concurrency, sizes unified KV for every selected slot, and rejects manual context, GPU-layer, parallel, batch, and extra-argument overrides. A healthy endpoint is not registered until the runtime matches the plan, retains the configured VRAM margin, uses unified KV, and fully offloads the model. | Remove managed-host `AUTOLLAMACPP_*` sizing overrides, tune only `PROVISIONING__LLAMACPP_FIT_TARGET_MIB`, and use the emitted context, aggregate-context, and slot values when setting workload limits. |
| **Behavioral break** | The managed llama.cpp free-VRAM target defaults to 512 MiB instead of 1,024 MiB. When F16 K/V cannot meet the minimum full-offload plan, QIIP retries with matching Q8_0 K/V and Flash Attention; it never falls below Q8_0 automatically. | Keep an explicit 1,024 MiB or larger target for shared GPUs. Monitor the emitted cache types and post-load free memory; select a smaller model when the Q8_0 minimum still fails. |
| **Behavioral break** | `/admin/nodes[].engine` is now nullable. Registered nodes report `vllm` or `llama_cpp`; QUADS-only hosts report `null` instead of the previous fabricated `vllm` value. | Treat `null` as “not provisioned or no registered engine identity,” not as vLLM. Update clients whose schema requires a string. |
| **New surface** | `/admin/nodes[]` now includes nullable `artifact_id`. Managed llama.cpp nodes report the exact discovered GGUF generation selected at setup; vLLM, older, manual, and QUADS-only records can report `null`. | Preserve the field when correlating a node with the GGUF catalog, but continue to handle `null` during rolling upgrades and for non-artifact-backed nodes. |
| **New surface** | `/admin/nodes[]` now includes nullable `llamacpp_runtime`. Successful managed llama.cpp setup records requested sizing, verified effective context/concurrency/cache/offload values, per-GPU post-load memory, and an ISO-8601 UTC observation time. The node-detail dashboard renders the same state as a read-only card. | Treat the GPU values as a timestamped post-load snapshot, not live telemetry. Handle `null` for older records, vLLM nodes, QUADS-only hosts, and llama.cpp nodes that have not completed setup on the new version. |
| **New surface** | `llamacpp_runtime.requested` can represent either automatic sizing or a complete gateway-authorized custom policy with `context_per_slot`, `slots`, and `cache_type`. Identity-preserving llama.cpp retries inherit the persisted policy: automatic policy recomputes, while custom policy replays exact values and revalidates fit. Host-ambient sizing overrides remain rejected. | Continue to omit selection fields for an identity-preserving retry. Preserve the complete `requested` object in clients and do not treat gateway-authorized sizing as permission to set ambient `AUTOLLAMACPP_*` or `LLAMA_ARG_*` overrides. |
| **New surface** | `/admin/nodes[]` now includes nullable `vllm_runtime`. Successful managed vLLM setup records the requested overrides, the effective context/batching/tensor-parallel/dtype/attention values, the memory estimate and reserve, per-adjustment reasons, the model-selection policy, and an ISO-8601 UTC observation time. The node-detail dashboard renders the same state as a read-only card. | Handle `null` for older records, llama.cpp nodes, QUADS-only hosts, and hosts whose GPU memory could not be measured. Treat `approximate: true` as a name-derived estimate rather than a measured checkpoint. |
| **Behavioral break** | Managed vLLM setup now plans context, batching, tensor parallelism, dtype, attention backend, and utilization from measured free VRAM and a per-profile overhead, and retries recognized automatic-mode memory failures up to `PROVISIONING__VLLM_MEMORY_RETRY_MAX_ATTEMPTS` total attempts (default 4). Automatic utilization is capped to available free memory. Explicit context, tensor-parallel size, utilization, or dtype are never silently changed; a non-fitting explicit configuration fails with a reason. | Review the persisted `vllm_runtime.effective` and its adjustment reasons before pinning workload limits. Lower the retry budget to 1 to disable automatic retries, and provide an explicit model or tensor-parallel size to keep the previous fixed-settings behavior. |
| **New surface** | `POST /admin/nodes/{hostname}/llamacpp/relaunch` accepts a strict typed automatic or custom policy for a healthy managed llama.cpp node. It drains traffic, performs a verified background relaunch, and rolls back to the previous requested policy on failure. New lifecycle states are `relaunching` and teardown-only `relaunch_failed`; both are excluded from routing and model listing. | Require 202 handling and follow the existing provisioning task and log endpoints. Treat 409 as an ineligible or busy node, 422 as an invalid policy, 429 as lifecycle capacity exhaustion, and 503 as unavailable connection tracking. Never route to either relaunch lifecycle state. |
| **New surface** | The node-detail llama.cpp runtime card supersedes its read-only form with a typed automatic/custom policy editor. It seeds the persisted requested reserve and custom tuple, validates fixed limits before submission, confirms downtime, and follows relaunch task and log progress. Dirty forms become stale rather than being overwritten when another session changes the verified runtime. | Use Reset to adopt the latest persisted policy before submitting stale edits. Treat the aggregate context preview as arithmetic, not a fit guarantee; server-side estimator and post-load verification remain authoritative. |
| **New surface** | Custom llama.cpp sizing can persist `allow_estimator_overrun=true`, exposed as **Attempt launch if estimate exceeds target** in the node-detail editor. It bypasses only a valid estimator non-fit result; estimator failures, static limits, full GPU offload, and the actual post-load free-VRAM target remain fail-closed. Automatic sizing cannot enable it. | Use this only to calibrate a known-conservative estimator on an otherwise dedicated GPU. A failed attempt invokes transactional rollback. Preserve the field when replaying a previously verified custom policy, and use `effective.estimator_overrun_used` to distinguish permission from an overrun that was actually needed. |
| **Behavioral break** | Recommendation `runtime` values are normalized to `vllm`, `llama_cpp`, `mlx`, or `unknown` instead of preserving LLMFit spellings such as `vLLM` and `llama.cpp`. | Compare against the canonical values. Treat this recommendation vocabulary as distinct from the provisionable `InferenceEngine` enum: `mlx` and `unknown` cannot be selected for setup. |
| **New surface** | Recommendations can include typed `gguf_sources` entries with `repo` and `provider`. The dashboard joins `gguf_sources[].repo` to catalog `gguf_artifacts[].repo_id` exactly and case-sensitively. | Preserve the additive source list. Do not infer an exact GGUF download from it because LLMFit does not supply the required files, shard grouping, or entrypoint. |
| **Behavioral break** | Unhealthy nodes no longer advertise `retry` in `/admin/nodes[].actions`; setup already rejected that state. | Tear down an unhealthy registered node before starting setup instead of presenting a retry action that the API will refuse. |
| **New surface** | Dashboard setup controls choose a catalog-backed vLLM model or exact GGUF artifact, and fleet and detail tables display registered engine identity. Retrying an existing failed node leaves selection implicit so the server retains its latest identity under the lifecycle lease. Sending any one of `engine`, `model`, or `artifact_id` instead makes the entire selection explicit; omitted peers use request defaults rather than registered-node identity. | Refresh the catalog before setup and resolve degraded catalog warnings. For an identity-preserving retry, omit all three selection fields. For an override, send the complete engine-specific selection rather than relying on field-level inheritance. |
| **Correctness fix** | Setup eligibility is status-aware and serialized by a per-host lifecycle lease. Live healthy or unhealthy nodes require explicit teardown; stale provisioning, failed, unknown, or zero-connection draining records can be cleaned before retry. | Handle actionable 400/409 responses rather than assuming every repeated setup request is accepted. |
| **Correctness fix** | Recommendation targets must be registered or currently QUADS-available and must pass the endpoint allowlist. | Do not use the recommendation endpoint as an unrestricted SSH target. |
| **Correctness fix** | `GracefulRestart` and `ForceRestart` always issue a Redfish reset even when the machine is already On. Only `On` and `ForceOff` are idempotent shortcuts. Malformed or unsupported BMC power states return a structured 502. | Do not use a restart action as a state probe; expect it to restart a running machine. |
| **Security fix** | Chat Markdown is rendered through vendored Marked and DOMPurify assets. All HTML attributes are removed, so model output cannot create event handlers, remote-image loads, or navigable URLs. | Do not depend on model-generated raw HTML, image sources, or link targets surviving rendering. Update the vendored assets through their documented review process. |
| **New surface** | Admin-only token management: `GET /admin/users`, `GET /admin/tokens`, `GET /admin/users/{id}`, `DELETE /admin/tokens/{id}`, `GET /admin/billing`, plus the `/dashboard/tokens` and `/dashboard/users/{id}` pages, all behind the existing HTTP Basic admin gate. `GET /profile/usage` gains `estimated_premium_cost_usd` and `model_label`. | No action required; optional `INFERENCE_PROXY_PRICING__*` variables tune the premium-equivalent rate used for the estimate (defaults: $2/$10 per MTok, `claude-sonnet-5`). Estimates recompute from the configured rate at read time, so this default change lowers every displayed figure. |
| **Behavioral break** | The fleet dashboard no longer 401s anonymous visitors: `/dashboard`, `/models`, `/dashboard/tokens`, `/dashboard/users/{id}`, and `/dashboard/nodes/{id}` render a sign-in page (HTTP 200) with **Sign in with Local Admin** and **Sign in with Google Auth** choices instead. Local admin sign-in is an in-page username/password form that creates a session cookie (no native Basic challenge popup); HTTP Basic requests and the admin JSON API still authenticate exactly as before. The admin JSON API (`/admin/*`) still 401s without valid credentials — but the 401 no longer carries a `WWW-Authenticate: Basic` challenge, so browsers never get a native auth dialog. | Scripts and monitoring unaffected as long as they send credentials preemptively: `curl -u user:pass` sends Basic up front, while challenge-driven clients behave differently — `curl --anyauth` and `wget --user/--password` only retry after a `WWW-Authenticate` challenge, so use `wget --auth-no-challenge` (or an explicit `Authorization: Basic` header) with this release. Browser users must sign in before reaching the fleet; `auth.session_secret` is required for browser sign-in (both the local-admin form and Google OAuth store state in …
| **Behavioral break** | The admin surface now also accepts a signed-in Google user with the admin role: `require_admin_auth` (all `/admin/*` endpoints and admin-only pages) succeeds with Basic credentials **or** an admin-role session. The HTTP Basic user is the bootstrap authority and can grant/revoke roles at `POST`/`DELETE /admin/users/{id}/admin` and via the `/dashboard/tokens` page. | Existing Basic clients keep working if they send credentials preemptively (`curl -u`, `wget --auth-no-challenge`, or an explicit `Authorization: Basic` header); challenge-driven retries no longer trigger because the 401 carries no `WWW-Authenticate` header. Grant roles only to trusted Google users; a demoted user loses admin access on their next request. |
| **New surface** | Opt-in local OIDC auth: the `auth.internal_oidc` plugin and vendored toy provider turn the sign-in page's **Local Admin** form into **Local Login** (non-admin usernames are checked against the provider's user list; the external flow stays reachable via `/auth/login?provider=internal_oidc`). Off by default and the page is unchanged without it; `/auth/login` still works provider-less (first configured provider). User rows are keyed by (issuer, sub): on first startup the `users` table is rebuilt once to add the `issuer` column and replace the single-column `UNIQUE(google_sub)` key — existing rows are preserved and backfilled with `https://accounts.google.com`. External auth plugins that build `AuthIdentity` without `issuer` now default to that Google issuer. | Nothing to do unless you enable the option (see README "Local OIDC provider"). The one-time `users` rebuild is automatic; no operator step. An identity from another provider must declare its issuer (the bundled Google and local plugins do). |
| **Correctness fix** | Generated agent-config keys are now identified by an internal `purpose` marker instead of their display name. Tokens that users themselves created with the name `agent-config` (an allowed name in earlier builds) are preserved untouched — including their endpoint pins — and are no longer revoked or replaced by a config download. Only purpose-marked keys are governed by the one-active-per-user invariant. | Legacy `agent-config`-named rows keep working exactly as before (they appear in the profile token list and can be revoked like any other token). Keys generated before this build remain valid: with the same session secret the next config download reuses and marks the recognizable generated key. If the session secret changed before that migration, the old unmarked key can no longer be recognized and stays valid — revoke it explicitly, since secret rotation alone does not invalidate it. |
| **New surface** | `POST /admin/nodes/pool` accepts `"admin_only": true` (implies `"self_setup": true`) to register an admin-only inference server from an existing OpenAI-compatible URL, plus an optional operator-facing `"name"` shown in the admin fleet view. Admin-only nodes are routable only to bearer tokens of admin-role users or the full-access trust list (HTTP Basic covers UI surfaces only; `/v1` is Bearer-only), never appear in `/fleet/nodes` or public `/v1/models`, render bold with an `admin_only` badge on the admin fleet page, and are removed with the normal pool deletion endpoint. `/admin/nodes[]` gains `admin_only` and `name`. | No action unless you adopt admin-only servers; the admin-only flag and name are additive and default to false/empty for all existing records. |
| **New surface** | `GET /fleet/nodes` returns the registered-node view for signed-in non-admins: admin-only servers removed, operational actions stripped, and nodes owned by another user excluded (endpoint/model/engine/artifact/GPU identity stays private per RFE-107, matching `/v1/models` and the endpoint picker). No page consumes it any more (the fleet page and node detail are admin-only; see section 27), and admins keep `/admin/nodes`. | Signed-in non-admin users now see the fleet (unowned nodes plus their own); treat `/fleet/nodes` as org-internal inventory that never enumerates another user's private nodes. |

## RPM install migration

The qiip RPM uses a different layout from the git-checkout convention
(`/opt/inference-proxy` + uv venv):

- service unit: `/usr/lib/systemd/system/inference-proxy.service` (system
  `python3`, `WorkingDirectory=/usr/share/qiip`, `EnvironmentFile=-/etc/qiip/qiip.env`)
- node engine bundles: `/usr/share/qiip/{auto-vllm,auto-llamacpp,common}`
- config examples: `/etc/qiip/conf/*.yml.example`
- writable data: `/var/lib/qiip` (`provisioning-logs.sqlite3`, `qiip.db`)
- nginx bundle: `/usr/share/qiip/nginx/{nginx.conf,gen-cert.sh}`

To move an existing gateway to the RPM install:

1. Stop the checkout service: `sudo systemctl stop inference-proxy`.
2. `sudo dnf install qiip` (after `dnf copr enable quadsdev/qiip`). The
   package requires and starts nginx (deploys the bundled config when the
   stock file is unmodified per the nginx-core rpmdb, so an operator-edited
   `/etc/nginx/nginx.conf` is left untouched) and serves the gateway as a
   tuned uvicorn process farm; only one worker is supported, so tune the
   other `server:` settings rather than the worker count. Copy the config
   examples with
   `sudo install -m 0600 /etc/qiip/conf/qiip.yml.example /etc/qiip/conf/qiip.yml`
   (and the other `*.example` files you need).
3. Copy writable data (create the destination directories first; the
   package also creates them on install):
   `sudo mkdir -p /var/lib/qiip /etc/qiip/conf`, then
   `sudo mv /opt/inference-proxy/data/qiip.db /var/lib/qiip/` and
   `.../data/provisioning-logs.sqlite3` (new location defaults).
4. Move settings and any customized config: copy `INFERENCE_PROXY_*`
   values from `/opt/inference-proxy/.env` into `/etc/qiip/qiip.env`, and
   copy `/opt/inference-proxy/conf/*.yml` into `/etc/qiip/conf/`.
5. Remove the stale unit copy so the RPM unit wins, then enable:
   `sudo rm -f /etc/systemd/system/inference-proxy.service && sudo systemctl daemon-reload`
   and `sudo systemctl enable --now inference-proxy`.

The old `/opt/inference-proxy` checkout is no longer needed by the service;
keep it only for development.

## Operational Runbooks

### Planned gateway maintenance

1. Check the maintenance duration against the active managed-node lease TTL.
2. If the outage can exceed the TTL, keep another gateway refreshing leases or accept that managed registrations will expire.
3. After restart, inspect `/admin/nodes` and etcd before sending inference traffic.
4. If keys expired while vLLM remained alive, use the normal teardown/reprovision workflow so process ownership, GPU state, and registration converge again.

Do not recreate expired keys manually with `managed: true` unless the external writer also assumes the lifecycle contract. QIIP attaches and maintains leases only after authoritative watcher state and successful health evidence agree.

### Empty or degraded model catalog

1. Request `/admin/models/catalog` with headers and inspect `incomplete_count`, `unverifiable_count`, `invalid_artifact_count`, `cache_warning_count`, and `X-Inference-Proxy-Data-Degraded`.
2. For incomplete snapshots, restart the download and verify the download status reaches completion.
3. For unverifiable legacy snapshots, re-download with the current HuggingFace tooling so tree-manifest metadata is created.
4. For invalid GGUF candidates, preserve the backing snapshot for diagnosis and re-run the exact download rather than editing cache links manually.
5. Refresh the catalog and verify the selected GGUF remains visible. Investigate any nonzero invalid, incomplete, unverifiable, or cache-warning count independently; one valid GGUF does not suppress unrelated cache-health signals.

The catalog intentionally hides entries it cannot prove complete. Do not work around this by advertising the directory name directly; vLLM can otherwise start a long re-download or fail during model load while setup reports only a health-poll timeout.

Gateway shutdown cancels the async download wrapper without waiting indefinitely for a blocked worker thread. A shutdown during download can therefore leave a partial snapshot on the shared cache. It remains hidden by the completeness check but still consumes storage. Before deleting partial data, confirm no gateway is downloading that repository and preserve any complete snapshots referenced by the cache metadata.

### Provisioning failure or cancellation

- Setup is bounded by total and inactivity deadlines. Inspect the provisioning task's failed step and streamed log rather than waiting indefinitely.
- A launch that exits immediately prints the vLLM log tail and fails the start step. Setup verifies process identity rather than accepting any process that happens to hold the recorded PID.
- Teardown cancels and awaits an active local provision task, then verifies vLLM termination. Closing the SSH operation cannot guarantee that a remote installer backgrounded by the shell also stopped; inspect package-manager locks and node state after cancelling during driver or package installation.
- Failed teardown retains registration and PID evidence when shutdown cannot be verified. Do not delete those records merely to clear the dashboard; they are the information needed to finish cleanup safely.
- A scheduling enforcer failure backs off rather than retrying every cycle. Alert on `schedule_enforcer_teardown_requires_operator`.

### Managed llama.cpp relaunch failure

Relaunch is intentionally disruptive: validation that depends on free VRAM
runs after the old server stops. Before downtime, QIIP refreshes lifecycle
scripts, marks the node `relaunching`, removes it from routing, and requires
active requests to drain. The node's etcd lease is refreshed throughout model
load, and every lifecycle transition uses a modification-revision CAS whose put
retains the lease atomically.

If the requested policy fails, QIIP launches the previously requested policy.
An automatic policy is recomputed against current free VRAM; a custom policy is
replayed exactly. If rollback succeeds, the node returns healthy and the task
still records the requested relaunch as failed. If rollback fails, or the
gateway restarts with an orphaned `relaunching` record, the node becomes
`relaunch_failed`, its stale runtime observation is cleared, and health probes
cannot promote it. Startup reconciliation also marks the matching stale task
failed with the interrupted step so the dashboard does not show work still in
progress. Tear the node down before setup; do not rewrite the status or runtime
fields manually.

If the browser loses the relaunch POST response, the editor remains locked
until it observes a new task generation. When no new task appears, reload the
page to reconcile current node and task state before retrying. This fail-closed
behavior avoids an immediate duplicate, and the gateway lifecycle lease
rejects a concurrent relaunch if the first request was accepted.

### Recover an unregistered orphaned engine

Normal teardown no longer guesses vLLM when neither an active provisioning task
nor a registered node supplies engine identity. This closes the case where a
cancelled llama.cpp provision was incorrectly dispatched through
`stop-vllm.sh`. An unknown host now fails closed.

Use the explicit recovery parameter only when etcd has no node record but an
operator has independently verified that vLLM or llama.cpp remains on the host:

```bash
curl -X DELETE \
  -u "$INFERENCE_PROXY_ADMIN__USERNAME:$INFERENCE_PROXY_ADMIN__PASSWORD" \
  "https://gateway.example.com/admin/nodes/gpu01?force=true&recovery_engine=llama_cpp"
```

The request is rejected unless all of these conditions hold:

1. `force=true` is present and `recovery_engine` is `vllm` or `llama_cpp`.
2. The node has no registry entry before or after lifecycle-lease acquisition.
3. The hostname passes `INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_HOSTS`,
   `INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_NETWORKS`, and
   `INFERENCE_PROXY_ROUTING__ALLOWED_ENDPOINT_PORTS`.
4. No provisioning, teardown, or other lifecycle operation owns the host lease.

Recovery never cancels active provisioning. A 409 means the host became
registered or another lifecycle operation owns it; inspect current state and
retry the normal teardown path rather than overriding it. The supplied engine
selects the stop-script family, so choosing incorrectly does not probe both
engines and can leave the real process running. A 202 response means teardown
was accepted in the background; follow
`/admin/provisioning/{hostname}/logs` and confirm the process stopped before
reprovisioning.

### Rollback

There is no database migration to reverse, but rollback does not restore every previous behavior:

- Node environments synchronized from the new frozen bundle remain on the new vLLM and FlashInfer versions until another reviewed bundle converges them.
- Older gateways reject `sizing: profile` records, so their managed leases expire. Before rollback, disable placement and tear down profile nodes or take ownership and successfully relaunch them with a compatible `auto` or `custom` policy. Ownership alone is insufficient.
- A managed key already deleted by lease expiry is not recreated by installing an older gateway.
- Node records written without `managed: true` remain externally owned.
- Clients changed to understand pre-stream non-200 responses and exhaustion markers should keep that handling; it is backward-compatible with older responses.

## Verification Checklist

Validate the loaded environment before changing traffic:

```bash
uv run python -c 'from inference_proxy.config.settings import Settings; Settings(); print("configuration valid")'
```

Then verify the live deployment:

- `GET /health` succeeds.
- Authenticated `GET /admin/nodes` lists every intended backend; no allowlist warning explains a missing node.
- Every externally written node has an explicit and correct `managed` value.
- Proxy-managed healthy node keys carry leases, and the lease TTL refreshes after successful health evidence.
- `GET /admin/models/catalog` has zero incomplete and unverifiable entries, or the degradation is understood and shown to operators.
- A non-streaming request succeeds through the gateway.
- A streaming request returns valid SSE after the upstream handshake.
- A controlled backend failure produces the expected status, `failover_exhausted` marker, and attempt headers.
- A representative upstream 4xx response reaches the client unchanged.
- The dashboard and provisioning log stream work with HTTP Basic credentials.
- A setup dry run or disposable host confirms NFS, driver, uv, vLLM, FlashInfer, LLMFit, and firewall expectations before fleet rollout.

Retain the previous launcher and environment until these checks pass, but do not send the retired settings alongside the new ones indefinitely. Migration warnings are temporary compatibility aids, not permanent configuration aliases.
