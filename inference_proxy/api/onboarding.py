"""Self-service onboarding for normal (non-admin) users.

One page (``/start``) drives everything: a first-time user is walked through
naming a token, choosing a coding harness, and choosing models; a returning
user sees their single token and its models. Either way the flow ends in a
short-lived ``curl ... | bash`` link (``/s/{id}``) whose script writes the
harness config, token included.

Rules enforced here:

* a normal user owns exactly one token; minting replaces the previous one;
* the token's model scope is enforced on /v1 (see ``routes.py``);
* a setup link stores no credential: the script is rendered on fetch from a
  re-derived token, so an expired or superseded link serves nothing useful.
"""

from __future__ import annotations

import asyncio
import re
import shlex
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from inference_proxy.api.profile import enforce_mint_allowlist
from inference_proxy.api.routes import router as inference_router
from inference_proxy.api.templating import (
    leaderboard_redirect,
    signin_response,
    templates,
)
from inference_proxy.auth.allowlist import SSOAllowlist
from inference_proxy.auth.billing import premium_equivalent_cost
from inference_proxy.auth.dependencies import (
    get_auth_store,
    get_sso_allowlist,
    require_profile_user,
)
from inference_proxy.auth.models import ApiToken, LeaderboardEntry, User
from inference_proxy.auth.scopes import has_admin_access, pickable_endpoints
from inference_proxy.auth.store import AuthStore
from inference_proxy.config.dependencies import (
    get_registry,
    get_settings,
    require_fleet_viewer,
    session_user_has_full_access,
    viewer_role,
)
from inference_proxy.config.settings import Settings
from inference_proxy.discovery.registry import NodeRegistry
from inference_proxy.models.display import model_display_name
from inference_proxy.models.node import InferenceEngine, NodeStatus
from inference_proxy.onboarding.harness import HARNESSES, Harness, get_harness
from inference_proxy.onboarding.script import (
    HEREDOC_DELIMITER,
    render_expired_script,
    render_setup_script,
)
from inference_proxy.placement.catalog import BUILTIN_PROFILES

logger = structlog.get_logger()

# Leaderboard timezone picker (RFE #299). Browsers reject the non-IANA
# entries Fedora tzdata ships (localtime is a symlink, Factory a sentinel,
# posix/ and right/ are link farms), so offer only names Intl accepts.
TZ_NAMES = sorted(
    name
    for name in available_timezones()
    if name not in {"localtime", "Factory"}
    and not name.startswith(("posix/", "right/"))
    and ".." not in name
)

onboarding_router = APIRouter(tags=["onboarding"])

SETUP_LINK_TTL_SECONDS = 15 * 60
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
_LINK_ID = re.compile(r"^[a-z0-9]{8,32}$")


class TokenRequest(BaseModel):
    """Body for minting the user's token.

    ``name`` and ``models`` are optional: the dashboard flow lets the user
    pick just a model (or nothing, meaning every model online right now),
    and the server names the token when no name is given.
    """

    name: str | None = Field(default=None, max_length=60)
    models: list[str] = Field(default_factory=list, max_length=50)


class ModelsRequest(BaseModel):
    """Body for replacing the token's model scope."""

    models: list[str] = Field(min_length=1, max_length=50)


class SetupLinkRequest(BaseModel):
    """Body for creating a setup-script link."""

    harness: str
    models: list[str] = Field(min_length=1, max_length=50)


class ConfigRequest(BaseModel):
    """Body for downloading a harness config file."""

    harness: str
    models: list[str] = Field(min_length=1, max_length=50)


async def require_normal_user(
    user: Annotated[User, Depends(require_profile_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User:
    """Require a signed-in user without admin token access.

    The onboarding flow enforces one token per user by revoking every other
    token on mint. Admins and the full-access trust list keep a portfolio of
    pinned and agent-config tokens on /profile, so the flow must never run
    for them.
    """
    if has_admin_access(user.email, user.issuer, settings, is_admin=user.is_admin):
        raise HTTPException(
            status_code=403, detail="Admins manage tokens from the profile page"
        )
    return user


def public_base_url(settings: Settings) -> str:
    """Use only the operator's configured origin for credential-bearing setup."""
    configured = settings.oauth.redirect_uri
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="Setup links require oauth.redirect_uri to be configured",
            headers={"Cache-Control": "no-store"},
        )
    parts = urlsplit(configured)
    return f"{parts.scheme}://{parts.netloc}"


def _session_secret(settings: Settings) -> str:
    secret = settings.auth.session_secret
    if secret is None:  # pragma: no cover - require_profile_user already 503s
        raise HTTPException(status_code=503, detail="Sessions are not configured")
    return secret.get_secret_value()


def _available_models(
    user: User, settings: Settings, registry: NodeRegistry
) -> list[str]:
    """Model ids the user can reach right now, sorted and de-duplicated."""
    nodes = registry.get_all()
    pickable = set(
        pickable_endpoints(
            user.email, user.issuer, settings, nodes, is_admin=user.is_admin
        )
    )
    models: set[str] = set()
    for node in nodes:
        if (
            node.node_id not in pickable
            or node.status != NodeStatus.HEALTHY
            or not node.model
        ):
            continue
        if not _MODEL_ID.match(node.model) or HEREDOC_DELIMITER in node.model:
            # Still served on /v1; just not safe to template into a script.
            logger.warning(
                "model id not offered for onboarding",
                model=node.model,
                node_id=node.node_id,
            )
            continue
        models.add(node.model)
    return sorted(models)


def _served_routes() -> set[str]:
    """Paths the inference router serves (a harness needs its API route)."""
    return {getattr(route, "path", "") for route in inference_router.routes}


def _model_details(
    user: User, settings: Settings, registry: NodeRegistry, models: list[str]
) -> dict[str, dict[str, object]]:
    """Describe verified profile runtimes, never infer capabilities from a name."""
    nodes = registry.get_all()
    pickable = set(
        pickable_endpoints(
            user.email, user.issuer, settings, nodes, is_admin=user.is_admin
        )
    )
    profiles = {(p.profile_id, p.version): p for p in BUILTIN_PROFILES}
    details: dict[str, dict[str, object]] = {}
    for model in models:
        limits: list[int] = []
        for node in nodes:
            if (
                node.model != model
                or node.node_id not in pickable
                or node.status != NodeStatus.HEALTHY
            ):
                continue
            runtime = node.llamacpp_runtime
            configured = runtime.requested.profile if runtime else None
            profile = (
                profiles.get((configured.profile_id, configured.profile_version))
                if configured
                else None
            )
            # A shared alias may also route to a custom or self-setup runtime.
            # Do not present a profile's limits as a promise for those routes.
            if node.engine != InferenceEngine.LLAMA_CPP or not runtime or not profile:
                limits = []
                break
            limits.append(min(profile.context, runtime.effective.slot_context_limit))
        if limits:
            details[model] = {
                "context_tokens": min(limits),
                # All four catalog profiles explicitly launch with --no-mmproj
                # in auto-llamacpp/start-llamacpp.sh's managed profile path.
                "input_modalities": ["text"],
            }
    return details


def _harness_view(harness: Harness, served: set[str]) -> dict[str, object]:
    return {
        "id": harness.id,
        "label": harness.label,
        "tagline": harness.tagline,
        "command": harness.command,
        "multi_model": harness.multi_model,
        "available": harness.requires_route in served,
    }


def _token_view(token: ApiToken | None) -> dict[str, object] | None:
    if token is None:
        return None
    return {
        "id": token.id,
        "name": token.name,
        "prefix": token.prefix,
        "created_at": token.created_at.isoformat(),
        "last_used_at": token.last_used_at.isoformat() if token.last_used_at else None,
        "models": token.model_scope,
        # Only personal tokens can be re-derived for another setup script.
        "exportable": token.purpose == "personal",
    }


def _require_available(models: list[str], available: list[str]) -> list[str]:
    """Return *models* de-duplicated in order; 400 when any is not available."""
    chosen = list(dict.fromkeys(models))
    missing = [model for model in chosen if model not in available]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{missing[0]}' is not available right now",
        )
    return chosen


async def _require_personal_token(store: AuthStore, user: User) -> ApiToken:
    """Return the caller's active personal token.

    Every path that narrows, exports or re-derives the user's own token needs
    the same two refusals: no active token (404), and a token from before the
    onboarding flow that cannot be narrowed or re-derived (409). Keeping them
    here stops those credential paths from drifting apart.
    """
    token = await asyncio.to_thread(store.get_active_token, user.id)
    if token is None:
        raise HTTPException(status_code=404, detail="You don't have a token yet")
    if token.purpose != "personal":
        raise HTTPException(
            status_code=409,
            detail="This token was created the old way. Create a new token first.",
        )
    return token


async def _widen_token_scope(
    store: AuthStore, user_id: int, token: ApiToken, models: list[str]
) -> None:
    """Add *models* to the token's scope so the requested config always works."""
    if token.model_scope is not None:
        widened = list(dict.fromkeys([*token.model_scope, *models]))
        if widened != token.model_scope:
            await asyncio.to_thread(store.set_token_models, user_id, token.id, widened)


@onboarding_router.get("/start", response_class=HTMLResponse, response_model=None)
async def start_page(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse | RedirectResponse:
    """Render the onboarding / token home page for signed-in normal users.

    ``viewer_role`` re-reads the user row, so a cookie for a deleted user
    gets the sign-in page instead of a shell that can never load its state.
    Admins (local or Google) have no single token to manage here.
    """
    role = viewer_role(request, settings)
    if role == "admin":
        return RedirectResponse("/dashboard", status_code=302)
    if role == "user" and session_user_has_full_access(request, settings):
        return RedirectResponse("/profile", status_code=302)
    if role is None:
        return signin_response(
            request,
            oauth_enabled=settings.oauth.enabled,
            sessions_available=settings.auth.session_secret is not None,
        )
    return templates.TemplateResponse(request=request, name="start.html", context={})


@onboarding_router.get("/onboarding/state")
async def onboarding_state(
    user: Annotated[User, Depends(require_normal_user)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    registry: NodeRegistry = Depends(get_registry),
) -> dict[str, object]:
    """Everything the page needs: identity, token, models, harnesses."""
    token = await asyncio.to_thread(store.get_active_token, user.id)
    served = _served_routes()
    models = _available_models(user, settings, registry)
    named_models = set(models) | set((token.model_scope or []) if token else [])
    return {
        "user": {
            "name": user.name,
            "email": user.email,
            "picture": user.picture,
            "is_admin": user.is_admin,
        },
        "token": _token_view(token),
        "models": models,
        "model_names": {
            model: model_display_name(model) for model in sorted(named_models)
        },
        "model_details": _model_details(user, settings, registry, models),
        "harnesses": [_harness_view(harness, served) for harness in HARNESSES],
    }


@onboarding_router.post("/onboarding/token", status_code=201)
async def create_personal_token(
    body: TokenRequest,
    user: Annotated[User, Depends(require_normal_user)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    registry: NodeRegistry = Depends(get_registry),
    allowlist: Annotated[SSOAllowlist | None, Depends(get_sso_allowlist)] = None,
) -> dict[str, object]:
    """Mint the user's token, replacing (revoking) any previous one.

    The raw secret is not returned here: the setup script and config
    download deliver it into the harness config, and ``/onboarding/token/
    reveal`` re-derives it on demand for the page's Copy action.
    """
    await enforce_mint_allowlist(user, settings, allowlist)
    name = body.name if body.name is not None else "default"
    name = name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Give your token a name")
    available = _available_models(user, settings, registry)
    if not body.models and not available:
        raise HTTPException(status_code=400, detail="No models are online right now")
    models = _require_available(body.models or available, available)
    created = await asyncio.to_thread(
        store.create_personal_token, user.id, name, models, _session_secret(settings)
    )
    return {"token": _token_view(created)}


@onboarding_router.post("/onboarding/token/reveal")
async def reveal_token(
    user: Annotated[User, Depends(require_profile_user)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    """Return the caller's own personal token so the page can copy it.

    The pages hold only the prefix, so the Copy action asks for the value
    here. It is re-derived server-side exactly like the setup script and the
    config download do, and the value travels in a POST response body only,
    so the secret never lands in a URL, a page payload or a log; every
    non-static response is ``Cache-Control: no-store`` (api/middleware.py).
    Unlike the rest of the onboarding flow this accepts admin-role sessions
    too: an admin's personal token is the credential the chat playground
    uses (issue #294), and ``_require_personal_token`` still refuses
    anything that is not an active personal token.
    """
    token = await _require_personal_token(store, user)
    raw = await asyncio.to_thread(
        store.reveal_personal_token, token.id, _session_secret(settings)
    )
    if raw is None:
        raise HTTPException(
            status_code=409,
            detail="This token can no longer be exported. Create a new token first.",
        )
    return {"token": raw}


@onboarding_router.put("/onboarding/token/models")
async def update_token_models(
    body: ModelsRequest,
    user: Annotated[User, Depends(require_normal_user)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    registry: NodeRegistry = Depends(get_registry),
) -> dict[str, object]:
    """Replace the models the user's token may use.

    Models already on the token stay selectable even when no node serves
    them at the moment, so an edit never silently drops one.
    """
    # Narrowing an unrestricted legacy or agent-config key cannot be undone
    # here (a scope needs at least one model), so never do it implicitly.
    token = await _require_personal_token(store, user)
    allowed = _available_models(user, settings, registry) + (token.model_scope or [])
    models = _require_available(body.models, allowed)
    if not await asyncio.to_thread(store.set_token_models, user.id, token.id, models):
        raise HTTPException(
            status_code=409, detail="Your token changed. Reload and try again."
        )
    refreshed = await asyncio.to_thread(store.get_active_token, user.id)
    return {"token": _token_view(refreshed)}


@onboarding_router.post("/onboarding/setup-link", status_code=201)
async def create_setup_link(
    body: SetupLinkRequest,
    user: Annotated[User, Depends(require_normal_user)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    registry: NodeRegistry = Depends(get_registry),
) -> dict[str, object]:
    """Create the short-lived ``curl | bash`` link for one harness.

    Models outside the token's current scope are added to it, so the config
    a user just asked for always works.
    """
    harness = get_harness(body.harness)
    if harness is None or harness.requires_route not in _served_routes():
        raise HTTPException(status_code=400, detail="That tool isn't supported yet")
    token = await _require_personal_token(store, user)
    models = _require_available(
        body.models, _available_models(user, settings, registry)
    )
    if not harness.multi_model and len(models) != 1:
        raise HTTPException(
            status_code=400, detail=f"{harness.label} works with exactly one model"
        )
    if (
        await asyncio.to_thread(
            store.reveal_personal_token, token.id, _session_secret(settings)
        )
        is None
    ):
        raise HTTPException(
            status_code=409,
            detail="This token can no longer be exported. Create a new token first.",
        )
    base_url = public_base_url(settings)
    await _widen_token_scope(store, user.id, token, models)
    link_id, expires = await asyncio.to_thread(
        store.create_setup_link,
        user.id,
        token.id,
        harness.id,
        models,
        SETUP_LINK_TTL_SECONDS,
    )
    url = f"{base_url}/s/{link_id}"
    return {
        "url": url,
        # No -f: an expired link must still pipe its explanation into bash.
        "command": f"curl -sSL {shlex.quote(url)} | bash",
        "expires_at": expires.isoformat(),
        "harness": harness.id,
        "run_command": harness.command,
    }


def _config_content_type(filename: str) -> str:
    """Content type for a rendered harness config file."""
    suffix = Path(filename).suffix
    return {
        ".json": "application/json",
        ".yml": "application/yaml",
        ".yaml": "application/yaml",
        ".toml": "application/toml",
    }.get(suffix, "text/plain")


@onboarding_router.post("/onboarding/config", response_class=PlainTextResponse)
async def download_config(
    body: ConfigRequest,
    user: Annotated[User, Depends(require_normal_user)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    registry: NodeRegistry = Depends(get_registry),
) -> PlainTextResponse:
    """Render the harness config file with the user's own token embedded.

    The button on the leaderboard dashboard downloads exactly what the
    setup script would write, so a user who only wants the file gets the
    same config. Models outside the token's scope are added to it first
    (same as setup links), and the raw token is re-derived server-side so
    it never lands in a log or a URL.
    """
    harness = get_harness(body.harness)
    if harness is None or harness.requires_route not in _served_routes():
        raise HTTPException(status_code=400, detail="That tool isn't supported yet")
    token = await _require_personal_token(store, user)
    models = _require_available(
        body.models, _available_models(user, settings, registry)
    )
    if not harness.multi_model and len(models) != 1:
        raise HTTPException(
            status_code=400, detail=f"{harness.label} works with exactly one model"
        )
    raw = await asyncio.to_thread(
        store.reveal_personal_token, token.id, _session_secret(settings)
    )
    if raw is None:
        raise HTTPException(
            status_code=409,
            detail="This token can no longer be exported. Create a new token first.",
        )
    await _widen_token_scope(store, user.id, token, models)
    filename = Path(harness.config_path).name
    content = harness.render(public_base_url(settings), raw, models)
    return PlainTextResponse(
        content,
        media_type=_config_content_type(filename),
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@onboarding_router.get("/s/{link_id}", response_class=PlainTextResponse)
async def setup_script(
    link_id: str,
    store: Annotated[AuthStore, Depends(get_auth_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> PlainTextResponse:
    """Serve the setup script for a live link (the link id is the secret)."""
    headers = {
        "Cache-Control": "no-store",
        "X-Robots-Tag": "noindex",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
    }
    # 200 on purpose: the body is a script that explains and exits 1, so the
    # piped command fails visibly. A 404 would reach bash as empty stdin and
    # "succeed" with nothing configured.
    expired = PlainTextResponse(render_expired_script(), headers=headers)
    secret = settings.auth.session_secret
    if secret is None or not _LINK_ID.match(link_id):
        return expired
    link = await asyncio.to_thread(store.resolve_setup_link, link_id)
    harness = get_harness(link.harness) if link is not None else None
    if link is None or harness is None:
        return expired
    base_url = public_base_url(settings)
    raw = await asyncio.to_thread(
        store.reveal_personal_token, link.token_id, secret.get_secret_value()
    )
    if raw is None:
        return expired
    try:
        script = render_setup_script(
            harness,
            base_url=base_url,
            token=raw,
            models=link.models,
        )
    except ValueError:
        logger.warning("setup script could not be rendered", harness=harness.id)
        return expired
    return PlainTextResponse(script, headers=headers)


@onboarding_router.get("/leaderboard", response_class=HTMLResponse, response_model=None)
async def leaderboard_page(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse | RedirectResponse:
    """Render the leaderboard + token dashboard HTML shell.

    Admins keep every normal-user view: an admin with a browser session
    sees the non-admin ranking unless they opt in with the **Include admin
    users** checkbox (RFE #271), and the token manager half of the page
    stays with normal users because the onboarding endpoints refuse admins
    (their token manager is ``/profile``). ``leaderboard_redirect`` owns who
    is sent elsewhere (the HTTP Basic admin to ``/dashboard``, full-access
    users to ``/profile``); the navbar link uses the same rule. Anonymous
    visitors get the sign-in page.
    """
    role = viewer_role(request, settings)
    target = leaderboard_redirect(request)
    if target is not None:
        return RedirectResponse(target, status_code=302)
    if role is None:
        return signin_response(
            request,
            oauth_enabled=settings.oauth.enabled,
            sessions_available=settings.auth.session_secret is not None,
        )
    return templates.TemplateResponse(
        request=request,
        name="leaderboard.html",
        context={
            "active_page": "leaderboard",
            "viewer_role": role,
            "model_label": settings.pricing.model_label,
            "tz_names": TZ_NAMES,
        },
    )


@onboarding_router.get(
    "/onboarding/leaderboard", dependencies=[Depends(require_fleet_viewer)]
)
async def leaderboard(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    store: Annotated[AuthStore, Depends(get_auth_store)],
    include_admins: bool = False,
    since: str | None = None,
    until: str | None = None,
    tz: str = "UTC",
) -> list[LeaderboardEntry]:
    """Rank users by usage; admin rows are never listed for non-admin viewers.

    ``include_admins=1`` widens the ranking to admin-role users, but only
    when the *viewer* is an admin (RFE #271): non-admin callers are ignored
    so the client can never widen the set for itself. Every authenticated
    viewer may read the default ranking; anonymous callers get 401.

    ``since``/``until`` (YYYY-MM-DD, both-or-neither) scope the usage sums to
    that date range, interpreted in the ``tz`` IANA zone; without them the
    ranking is all-time (RFE #299).
    """
    include = include_admins and viewer_role(request, settings) == "admin"
    if (since is None) != (until is None):
        raise HTTPException(400, detail="since and until must be provided together")
    since_iso = until_iso = None
    if since is not None or until is not None:
        try:
            zone = ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError):
            raise HTTPException(400, detail=f"unknown timezone: {tz}") from None

        def bound(raw: str | None, *, day_after: bool) -> str | None:
            if raw is None:
                return None
            try:
                day = date.fromisoformat(raw)
            except ValueError:
                raise HTTPException(
                    400, detail=f"invalid date: {raw!r} (expected YYYY-MM-DD)"
                ) from None
            if day_after:
                try:
                    day += timedelta(days=1)
                except OverflowError:
                    # e.g. until=9999-12-31, the max of an HTML date input.
                    raise HTTPException(
                        400, detail=f"date out of range: {raw!r}"
                    ) from None
            try:
                inst = datetime.combine(day, time.min, tzinfo=zone)
                return inst.astimezone(UTC).isoformat()
            except OverflowError:
                # e.g. since=0001-01-01 in a zone east of UTC, the min an
                # HTML date input offers.
                raise HTTPException(400, detail=f"date out of range: {raw!r}") from None

        since_iso = bound(since, day_after=False)
        until_iso = bound(until, day_after=True)
        if since_iso and until_iso and until_iso <= since_iso:
            raise HTTPException(400, detail="until must be after since")
    rows = await asyncio.to_thread(
        store.list_leaderboard,
        include_admins=include,
        since=since_iso,
        until=until_iso,
    )
    pricing = settings.pricing
    return [
        row.model_copy(
            update={
                "estimated_cost_usd": premium_equivalent_cost(
                    row.prompt_tokens,
                    row.completion_tokens,
                    input_rate_per_mtok=pricing.input_rate_per_mtok,
                    output_rate_per_mtok=pricing.output_rate_per_mtok,
                )
            }
        )
        for row in rows
    ]
