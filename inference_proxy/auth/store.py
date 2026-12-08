"""SQLite-backed persistence for users, API tokens, and token usage.

Per AUTH-01: user records are keyed by the Google ``sub`` claim (stable
per-account, never reissued) and emails stay unique so an account maps to
exactly one row.

Per AUTH-02: API tokens are stored as SHA-256 digests. A database read
(backup, console, etcd-style dump) never yields a usable credential, and a
compromised digest cannot be replayed because the source of randomness is
``secrets.token_urlsafe``.

Concurrency: a single SQLite connection guarded by a re-entrant lock. The
write volume is one row per authenticated inference request, which is far
below anything WAL-mode SQLite cannot absorb on one process.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import structlog

from inference_proxy.auth._constants import GOOGLE_ISSUER, TOKEN_PREFIX
from inference_proxy.auth.models import (
    AdminTokenView,
    AdminUserStats,
    ApiToken,
    CreatedToken,
    LeaderboardEntry,
    SetupLink,
    TokenAuth,
    TokenUsage,
    UsageTimelineRow,
    UsageTotals,
    User,
)

logger = structlog.get_logger()


class AccountConflictError(Exception):
    """The requested email is already held by another account row.

    Raised when the email-unique fallback cannot rebind (a different
    provider owns the address) or when a same-issuer refresh would move a
    mutable email onto a row another subject holds; the login is refused
    rather than silently merging accounts (and their admin roles and
    tokens).
    """

    def __init__(self, email: str) -> None:
        super().__init__(f"email {email!r} is already held by another account")
        self.email = email


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    google_sub  TEXT    NOT NULL,
    issuer      TEXT    NOT NULL DEFAULT 'https://accounts.google.com',
    email       TEXT    NOT NULL UNIQUE,
    name        TEXT    NOT NULL DEFAULT '',
    picture     TEXT    NOT NULL DEFAULT '',
    is_admin    INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS tokens (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name            TEXT    NOT NULL,
    token_hash      TEXT    NOT NULL UNIQUE,
    prefix          TEXT    NOT NULL,
    created_at      TEXT    NOT NULL,
    last_used_at    TEXT,
    revoked         INTEGER NOT NULL DEFAULT 0,
    endpoint_scope  TEXT,
    purpose         TEXT,
    model_scope     TEXT,
    derive_nonce    TEXT
);

CREATE TABLE IF NOT EXISTS setup_links (
    link_hash   TEXT    PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_id    INTEGER NOT NULL REFERENCES tokens(id) ON DELETE CASCADE,
    harness     TEXT    NOT NULL,
    models      TEXT    NOT NULL,
    expires_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS usage (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_id          INTEGER REFERENCES tokens(id) ON DELETE SET NULL,
    model             TEXT    NOT NULL DEFAULT '',
    endpoint          TEXT    NOT NULL DEFAULT '',
    request_count     INTEGER NOT NULL DEFAULT 1,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tokens_user ON tokens(user_id);
CREATE INDEX IF NOT EXISTS idx_usage_user ON usage(user_id);
CREATE INDEX IF NOT EXISTS idx_usage_token ON usage(token_id);
CREATE INDEX IF NOT EXISTS idx_usage_user_created ON usage(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_created ON usage(created_at);
-- The one-active agent-config key per user index is created in _migrate()
-- AFTER duplicate active rows are revoked, so pre-index databases reopen
-- cleanly (see the migration below).
"""


def _utcnow() -> datetime:
    """Return the current time as an aware UTC datetime."""
    return datetime.now(UTC)


def _iso(when: datetime) -> str:
    """Render a datetime as a round-trippable UTC ISO-8601 string."""
    return when.astimezone(UTC).isoformat()


def _parse_iso(value: str | None) -> datetime | None:
    """Parse an ISO-8601 string back into an aware datetime."""
    if not value:
        return None
    return datetime.fromisoformat(value)


def _hash_token(raw: str) -> str:
    """Return the SHA-256 digest of a raw bearer token (AUTH-02)."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _generate_token() -> str:
    """Mint a fresh bearer token with 256 bits of entropy."""
    return f"{TOKEN_PREFIX}{secrets.token_urlsafe(32)}"


# Reusable agent-config token (AUTH-02-compatible): the raw value is never
# stored -- it is deterministically re-derived from the session secret, the
# user id, and a generation counter tracked by the token-row history. The
# same config key therefore works across browsers and machines, and a revoke
# rotates it (the next download derives the next generation).
_CONFIG_TOKEN_NAME = "agent-config"
_CONFIG_TOKEN_PURPOSE = "agent-config"

# Generated agent-config keys are matched by purpose; pre-marker legacy rows
# are matched by name (their purpose column is NULL). The two variants are
# disambiguated by token hash: only a row whose hash equals the derived value
# for its generation is a generated key — a user-created token named
# 'agent-config' (minted from a random value) never matches.
_CONFIG_ROWS_SQL = """
SELECT * FROM tokens
 WHERE user_id = ?
   AND (purpose = ? OR (purpose IS NULL AND name = ?))
 ORDER BY id
"""
_CONFIG_TOKEN_INFO = b"qiip-agent-config-token-v1"


def _derive_config_token(secret: str, user_id: int, generation: int) -> str:
    """Derive the stable raw value for the user's agent-config token."""
    material = f"{_CONFIG_TOKEN_INFO.decode()}:{user_id}:{generation}"
    digest = hmac.new(
        secret.encode("utf-8"),
        material.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return f"{TOKEN_PREFIX}{base64.urlsafe_b64encode(digest).decode().rstrip('=')}"


# Personal tokens (the single token a non-admin user owns, minted by the
# onboarding flow) follow the same never-stored rule as agent-config keys.
# Threat model (same as agent-config, and weaker than a random token): the
# database alone never yields a credential, but the database PLUS the session
# secret does. Treat a leaked session secret as a leak of every personal token:
# the raw value is derived from the session secret, the user id, and a random
# per-row nonce. Re-deriving it lets the user export a harness config again
# later without the database ever holding a usable credential.
_PERSONAL_TOKEN_PURPOSE = "personal"
_PERSONAL_TOKEN_INFO = "qiip-personal-token-v1"
_SETUP_LINK_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"
_SETUP_LINK_LENGTH = 12


def _derive_personal_token(secret: str, user_id: int, nonce: str) -> str:
    """Derive the raw value of a personal token from its stored nonce."""
    material = f"{_PERSONAL_TOKEN_INFO}:{user_id}:{nonce}"
    digest = hmac.new(
        secret.encode("utf-8"),
        material.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return f"{TOKEN_PREFIX}{base64.urlsafe_b64encode(digest).decode().rstrip('=')}"


def _dump_scopes(scopes: list[str] | None) -> str | None:
    """Serialize an endpoint scope to its TEXT column value.

    ``None`` (full access) becomes NULL; an empty list is serialized as
    ``"[]"`` so "pinned to nothing" stays distinct from "unrestricted".
    """
    if scopes is None:
        return None
    return json.dumps(scopes)


def _load_scopes(raw: str | None) -> list[str] | None:
    """Parse the endpoint_scope column.

    ``None`` (NULL) means full access; a malformed or non-list value is
    parsed as ``[]`` (pinned to nothing) so a corrupt row never silently
    widens a pinned token to unrestricted access.
    """
    if raw is None:
        return None
    try:
        scopes = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(scopes, list) or not all(
        isinstance(item, str) for item in scopes
    ):
        return []
    return scopes


class AuthStore:
    """Thread-safe SQLite store for identities, tokens, and usage.

    All methods are synchronous and guarded by an internal re-entrant
    lock. Async callers should hop off the event loop with
    ``await asyncio.to_thread(store.method, ...)``.
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # Multi-worker deployments share one db file: concurrent writers
            # wait (bounded) for the writer lock instead of failing with
            # "database is locked" mid-recovery.
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA)
            self._migrate()
        logger.info("auth store opened", db_path=str(db_path))

    def _table_exists(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (name,),
        ).fetchone()
        return row is not None

    def _recover_interrupted_issuer_migration(self) -> None:
        """Repair a users rebuild interrupted by a crash, pre-issuer check.

        Two historical shapes exist:
        * ``users_legacy_issuer`` -- the first draft renamed ``users`` out
          of the way, so a crash after the RENAME left the live rows there
          while ``_SCHEMA`` recreated an empty ``users`` below the issuer
          check (rows stranded, migration silently skipped). If ``users``
          already has rows the copy finished and only the DROP is missing.
        * ``users_new`` -- the current draft builds the replacement beside
          ``users``; a crash after ``DROP TABLE users`` but before the
          rename leaves the rows in ``users_new`` behind an empty ``users``.
        """
        if self._table_exists("users_legacy_issuer"):
            users_have_rows = (
                self._conn.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None
            )
            with self._conn:
                if not users_have_rows:
                    # users_legacy_issuer is the pre-issuer table renamed by
                    # the old draft: it has NO issuer column, so backfill the
                    # Google issuer here (same value the rebuild uses). The
                    # is_admin column may also be missing for databases that
                    # predate it, in which case the rows were never admins.
                    legacy_columns = {
                        row["name"]
                        for row in self._conn.execute(
                            "PRAGMA table_info(users_legacy_issuer)"
                        ).fetchall()
                    }
                    is_admin_expr = "is_admin" if "is_admin" in legacy_columns else "0"
                    self._conn.execute(
                        "INSERT INTO users"
                        " (id, google_sub, issuer, email, name, picture, is_admin,"
                        "  created_at, updated_at)"
                        " SELECT id, google_sub, ?, email, name, picture,"
                        f"        {is_admin_expr}, created_at, updated_at"
                        "   FROM users_legacy_issuer",
                        (GOOGLE_ISSUER,),
                    )
                self._conn.execute("DROP TABLE users_legacy_issuer")
            logger.info("auth store recovered interrupted issuer migration (legacy)")
        if self._table_exists("users_new"):
            users_have_rows = (
                self._conn.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None
            )
            if users_have_rows:
                with self._conn:
                    self._conn.execute("DROP TABLE users_new")
            else:
                with self._conn:
                    self._conn.execute("DROP TABLE users")
                    self._conn.execute("ALTER TABLE users_new RENAME TO users")
            logger.info("auth store recovered interrupted issuer migration (new)")

    def _migrate(self) -> None:
        """Apply additive migrations to pre-existing databases.

        ``CREATE TABLE IF NOT EXISTS`` handles fresh databases; tables
        created before a column existed need a guarded ALTER here.
        """
        token_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(tokens)").fetchall()
        }
        if "endpoint_scope" not in token_columns:
            self._conn.execute("ALTER TABLE tokens ADD COLUMN endpoint_scope TEXT")
        user_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "is_admin" not in user_columns and "issuer" not in user_columns:
            # Pre-issuer schema (the rebuild below creates the column too).
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0"
            )
        # Repair any users rebuild interrupted by a crash before deciding
        # what the live users table looks like (see _recover_interrupted_issuer_migration).
        self._recover_interrupted_issuer_migration()
        user_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "issuer" not in user_columns:
            # Rebuild users so the pre-existing single-column UNIQUE(google_sub)
            # is replaced by the (issuer, google_sub) key (SQLite cannot drop
            # an inline UNIQUE in place). Every existing row was created by the
            # Google provider, so they are backfilled with the Google issuer.
            # The replacement table is built beside `users` and renamed INTO
            # place, all in one transaction: the child tables' REFERENCES
            # users(id) clauses are never rewritten (ALTER TABLE RENAME only
            # touches references to the renamed name), and a crash can no
            # longer leave an empty users table with the rows stranded.
            self._conn.execute("DROP TABLE IF EXISTS users_new")
            with self._conn:
                # GOOGLE_ISSUER is a module constant, so interpolating it into
                # the DDL is safe; SQLite does not accept bound parameters in
                # CREATE TABLE ... DEFAULT expressions.
                self._conn.execute(
                    f"CREATE TABLE users_new ("
                    f" id          INTEGER PRIMARY KEY AUTOINCREMENT,"
                    f" google_sub  TEXT    NOT NULL,"
                    f" issuer      TEXT    NOT NULL DEFAULT '{GOOGLE_ISSUER}',"
                    f" email       TEXT    NOT NULL UNIQUE,"
                    f" name        TEXT    NOT NULL DEFAULT '',"
                    f" picture     TEXT    NOT NULL DEFAULT '',"
                    f" is_admin    INTEGER NOT NULL DEFAULT 0,"
                    f" created_at  TEXT    NOT NULL,"
                    f" updated_at  TEXT    NOT NULL"
                    f")",
                )
                self._conn.execute(
                    "INSERT INTO users_new"
                    " (id, google_sub, issuer, email, name, picture, is_admin,"
                    "  created_at, updated_at)"
                    " SELECT id, google_sub, ?, email, name, picture, is_admin,"
                    "        created_at, updated_at"
                    "   FROM users",
                    (GOOGLE_ISSUER,),
                )
                self._conn.execute("DROP TABLE users")
                self._conn.execute("ALTER TABLE users_new RENAME TO users")
            logger.info(
                "auth store migrated users to (issuer, google_sub) key",
                issuer=GOOGLE_ISSUER,
            )
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_issuer_sub "
            "ON users(issuer, google_sub)"
        )
        if "purpose" not in token_columns:
            self._conn.execute("ALTER TABLE tokens ADD COLUMN purpose TEXT")
        if "model_scope" not in token_columns:
            self._conn.execute("ALTER TABLE tokens ADD COLUMN model_scope TEXT")
        if "derive_nonce" not in token_columns:
            self._conn.execute("ALTER TABLE tokens ADD COLUMN derive_nonce TEXT")
        # Generated agent-config keys are distinguished by the purpose marker,
        # never by their display name: earlier versions let users create their
        # own tokens named "agent-config" (possibly pinned), and those must
        # survive the migration untouched — with their scopes. Legacy rows
        # keep working exactly as before; only purpose-marked rows are
        # governed by the one-active-per-user invariant below.
        self._conn.execute("DROP INDEX IF EXISTS idx_tokens_user_name_active_config")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_tokens_user_purpose_active_config "
            "ON tokens(user_id) WHERE revoked = 0 AND purpose = 'agent-config'"
        )
        # Same invariant for the onboarding flow's personal token. Minting
        # revokes-then-inserts in one transaction, so this only ever fires if
        # that invariant is broken by a future code path.
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_tokens_user_active_personal "
            "ON tokens(user_id) WHERE revoked = 0 AND purpose = 'personal'"
        )
        # The leaderboard range filter scans usage by created_at alone; the
        # user_id-led index cannot serve an unconstrained range, so older
        # databases get the standalone index added here (RFE #299).
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_created ON usage(created_at)"
        )

    def close(self) -> None:
        """Close the underlying connection (idempotent)."""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def upsert_google_user(
        self,
        *,
        google_sub: str,
        issuer: str = GOOGLE_ISSUER,
        email: str,
        name: str,
        picture: str,
    ) -> User:
        """Create or refresh a user row keyed by (issuer, ``sub`` claim).

        Rows are keyed by the OIDC (issuer, sub) pair so two providers can
        issue the same opaque ``sub`` without colliding. Falls back to the
        email-unique index when an account appears under a new ``sub`` from
        the *same* issuer (rare account-migration case): the existing row is
        rebound to the new subject. A row whose email belongs to another
        issuer is never rebound -- that would silently move the account
        (admin role and tokens included) between providers -- and raises
        :class:`AccountConflictError` so both sign-in paths refuse it.
        """
        now = _iso(_utcnow())
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM users WHERE issuer = ? AND google_sub = ?",
                (issuer, google_sub),
            ).fetchone()
            if existing is None:
                try:
                    self._conn.execute(
                        """
                        INSERT INTO users
                            (google_sub, issuer, email, name, picture,
                             created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (google_sub, issuer, email, name, picture, now, now),
                    )
                except sqlite3.IntegrityError:
                    rebound = self._conn.execute(
                        """
                        UPDATE users
                           SET google_sub = ?, issuer = ?, name = ?,
                               picture = ?, updated_at = ?
                         WHERE email = ? AND issuer = ?
                        """,
                        (google_sub, issuer, name, picture, now, email, issuer),
                    )
                    if rebound.rowcount != 1:
                        self._conn.rollback()
                        raise AccountConflictError(email) from None
            else:
                try:
                    self._conn.execute(
                        """
                        UPDATE users
                           SET email = ?, name = ?, picture = ?, updated_at = ?
                         WHERE issuer = ? AND google_sub = ?
                        """,
                        (email, name, picture, now, issuer, google_sub),
                    )
                except sqlite3.IntegrityError:
                    # The refreshed email is held by another row; refuse like
                    # the insert path instead of escaping as a 500.
                    self._conn.rollback()
                    raise AccountConflictError(email) from None
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM users WHERE issuer = ? AND google_sub = ?",
                (issuer, google_sub),
            ).fetchone()
            user = self._user_from_row(row)
            if user is None:  # pragma: no cover - defensive
                raise RuntimeError("user row vanished after upsert")
        return user

    def get_user(self, user_id: int) -> User | None:
        """Return the user row, or None when it does not exist."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return self._user_from_row(row)

    def set_user_admin(self, user_id: int, is_admin: bool) -> bool:
        """Grant or revoke the admin role; False when the user does not exist."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE users SET is_admin = ?, updated_at = ? WHERE id = ?",
                (1 if is_admin else 0, _iso(_utcnow()), user_id),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # API tokens
    # ------------------------------------------------------------------

    def create_token(
        self,
        user_id: int,
        name: str,
        endpoint_scope: list[str] | None = None,
    ) -> CreatedToken:
        """Mint a token, store its digest, and return the raw secret once.

        *endpoint_scope* is an optional list of node hostnames the token
        may route to; ``None`` means full access. Raises ``KeyError`` when
        *user_id* does not exist.
        """
        raw = _generate_token()
        now = _iso(_utcnow())
        with self._lock:
            exists = self._conn.execute(
                "SELECT id FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(user_id)
            cursor = self._conn.execute(
                """
                INSERT INTO tokens
                    (user_id, name, token_hash, prefix, created_at, endpoint_scope)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    name,
                    _hash_token(raw),
                    raw[: len(TOKEN_PREFIX) + 8],
                    now,
                    _dump_scopes(endpoint_scope),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM tokens WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        token = self._token_from_row(row)
        if token is None:  # pragma: no cover - defensive
            raise RuntimeError("token row vanished after insert")
        return CreatedToken(**token.model_dump(), token=raw)

    def get_or_create_config_token(self, user_id: int, secret: str) -> CreatedToken:
        """Return the user's reusable agent-config token, minting on first use.

        One stable raw value is shared by every agent-config download
        (across servers, browsers, and machines). The value is derived
        deterministically from *secret* + user id + a generation counter;
        only its digest is stored. Generation equals the number of prior
        ``agent-config`` rows, so revoking the token rotates the value: the
        next download derives (and stores) a fresh one. A pre-existing row
        minted with a random secret (pre-reuse deployments) is detected by
        hash mismatch and superseded by a derived token.

        Raises ``KeyError`` when *user_id* does not exist.
        """
        now = _iso(_utcnow())
        with self._lock:
            exists = self._conn.execute(
                "SELECT id FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(user_id)
            rows = self._conn.execute(
                _CONFIG_ROWS_SQL,
                (user_id, _CONFIG_TOKEN_PURPOSE, _CONFIG_TOKEN_NAME),
            ).fetchall()
            # Only purpose-marked rows are governed by the one-active config
            # key invariant. A same-name row created by an older worker
            # (``create_token`` with name 'agent-config' but no purpose) is a
            # plain user token and must stay inert: it must never be treated
            # as the active config key, minted into, or revoked by the
            # generated-key path. Purpose-NULL generated keys from pre-marker
            # databases are still recovered below by hash match.
            active = next(
                (
                    r
                    for r in reversed(rows)
                    if not r["revoked"] and r["purpose"] == _CONFIG_TOKEN_PURPOSE
                ),
                None,
            )
            if active is not None:
                generation = next(
                    i for i, r in enumerate(rows) if r["id"] == active["id"]
                )
                raw = _derive_config_token(secret, user_id, generation)
                if _hash_token(raw) == active["token_hash"]:
                    # Reusing a pre-marker generated row: hash match proves it
                    # is generated, so backfill the missing marker.
                    if active["purpose"] is None:
                        self._conn.execute(
                            "UPDATE tokens SET purpose = ? WHERE id = ?",
                            (_CONFIG_TOKEN_PURPOSE, active["id"]),
                        )
                        self._conn.commit()
                    token = self._token_from_row(active)
                    if token is not None:  # pragma: no cover - defensive
                        return CreatedToken(**token.model_dump(), token=raw)
                # The configured session secret changed, so the derived value no
                # longer matches the active row. Revoke the stale active row(s)
                # before minting the next generation; otherwise the previous
                # derived key stays resolvable and a secret rotation fails to
                # invalidate configs already distributed (the one-active
                # key-per-user invariant would break).
                self._conn.execute(
                    """
                    UPDATE tokens
                       SET revoked = 1
                     WHERE user_id = ? AND purpose = ? AND revoked = 0
                    """,
                    (user_id, _CONFIG_TOKEN_PURPOSE),
                )

            # Pre-marker databases store the generated key without a purpose
            # marker. If the derived value for a stored generation matches a
            # row, the downloader keeps the key it already has (never mint
            # into a token_hash collision). A revoked legacy generation is
            # skipped by continuing the scan — a later revoke-then-re-mint
            # row may still be live and must be reused, not revoked again.
            for index, row in enumerate(rows):
                candidate = _derive_config_token(secret, user_id, index)
                if _hash_token(candidate) == row["token_hash"]:
                    if row["revoked"] == 0:
                        # A hash match proves this is a generated key (only
                        # the secret holder can derive the value), so it is
                        # safe to backfill the marker that was missing from
                        # pre-marker databases.
                        self._conn.execute(
                            "UPDATE tokens SET purpose = ? WHERE id = ?",
                            (_CONFIG_TOKEN_PURPOSE, row["id"]),
                        )
                        self._conn.commit()
                        token = self._token_from_row(row)
                        if token is not None:
                            return CreatedToken(**token.model_dump(), token=candidate)
                    continue
            generation = len(rows)
            raw = _derive_config_token(secret, user_id, generation)
            try:
                cursor = self._conn.execute(
                    """
                    INSERT INTO tokens
                        (user_id, name, token_hash, prefix, created_at, endpoint_scope,
                         purpose)
                    VALUES (?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        user_id,
                        _CONFIG_TOKEN_NAME,
                        _hash_token(raw),
                        raw[: len(TOKEN_PREFIX) + 8],
                        now,
                        _CONFIG_TOKEN_PURPOSE,
                    ),
                )
                self._conn.commit()
                row = self._conn.execute(
                    "SELECT * FROM tokens WHERE id = ?", (cursor.lastrowid,)
                ).fetchone()
            except sqlite3.IntegrityError:
                # Lost a concurrent mint race (another worker holds the
                # one-active-row slot, or a same-generation row already
                # exists). Reconcile with current state: return the winner's
                # key when it matches our secret and is still active; when it
                # was minted with a different session secret (rolling
                # rotation) or revoked mid-race, revoke stale actives and
                # mint the next generation. The partial unique index makes a
                # competing insert always conflict, so this never 500s.
                self._conn.rollback()
                while True:
                    fresh_rows = self._conn.execute(
                        _CONFIG_ROWS_SQL,
                        (user_id, _CONFIG_TOKEN_PURPOSE, _CONFIG_TOKEN_NAME),
                    ).fetchall()
                    # Re-read the full history: the snapshot taken before our
                    # insert predates the winner's row, so indexing it would
                    # raise StopIteration (a 500) instead of recovering.
                    reused = None
                    for index, row in enumerate(fresh_rows):
                        candidate = _derive_config_token(secret, user_id, index)
                        if _hash_token(candidate) == row["token_hash"]:
                            if row["revoked"] == 0:
                                reused = row
                                break
                            # Revoked generation (revoke-then-re-mint): keep
                            # scanning so a live row at a higher index is
                            # reused instead of being revoked as stale.
                            continue
                    if reused is not None:
                        generation = next(
                            i
                            for i, r in enumerate(fresh_rows)
                            if r["id"] == reused["id"]
                        )
                        raw = _derive_config_token(secret, user_id, generation)
                        self._conn.execute(
                            "UPDATE tokens SET purpose = ? WHERE id = ?",
                            (_CONFIG_TOKEN_PURPOSE, reused["id"]),
                        )
                        self._conn.commit()
                        row = reused
                        break
                    # Stale secret or revoked-between-our-snapshot-and-this-
                    # insert: drop the stale purpose-marked active row(s) so
                    # exactly one generated key stays active, then mint the
                    # next generation. Legacy (pre-purpose) rows are left
                    # untouched: a same-named user token is indistinguishable
                    # from a generated key without the old secret.
                    self._conn.execute(
                        """
                        UPDATE tokens
                           SET revoked = 1
                         WHERE user_id = ? AND purpose = ? AND revoked = 0
                        """,
                        (user_id, _CONFIG_TOKEN_PURPOSE),
                    )
                    generation = len(fresh_rows)
                    raw = _derive_config_token(secret, user_id, generation)
                    try:
                        cursor = self._conn.execute(
                            """
                            INSERT INTO tokens
                                (user_id, name, token_hash, prefix,
                                 created_at, endpoint_scope, purpose)
                            VALUES (?, ?, ?, ?, ?, NULL, ?)
                            """,
                            (
                                user_id,
                                _CONFIG_TOKEN_NAME,
                                _hash_token(raw),
                                raw[: len(TOKEN_PREFIX) + 8],
                                now,
                                _CONFIG_TOKEN_PURPOSE,
                            ),
                        )
                        self._conn.commit()
                    except sqlite3.IntegrityError:
                        # Someone else won this generation; re-read and retry.
                        self._conn.rollback()
                        continue
                    row = self._conn.execute(
                        "SELECT * FROM tokens WHERE id = ?", (cursor.lastrowid,)
                    ).fetchone()
                    break
        token = self._token_from_row(row)
        if token is None:  # pragma: no cover - defensive
            raise RuntimeError("token row vanished after insert")
        return CreatedToken(**token.model_dump(), token=raw)

    def list_tokens(self, user_id: int) -> list[ApiToken]:
        """Return all token rows for a user, newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM tokens
                 WHERE user_id = ?
                 ORDER BY created_at DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
        return [token for row in rows if (token := self._token_from_row(row))]

    def revoke_token(self, user_id: int, token_id: int) -> bool:
        """Revoke a token, returning True if a live token was revoked."""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE tokens
                   SET revoked = 1
                 WHERE id = ? AND user_id = ? AND revoked = 0
                """,
                (token_id, user_id),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def resolve_token(self, raw: str) -> TokenAuth | None:
        """Resolve a raw bearer token to its user + token row.

        Returns None for unknown, malformed, or revoked tokens. The raw
        value is never stored or logged (AUTH-02).

        The token and user are fetched as two single-table rows rather than
        a ``tokens.*, users.*`` join: both tables carry ``id``, ``name`` and
        ``created_at``, so a joined ``row["id"]`` is ambiguous and resolves to
        the token id, collapsing the user's id onto the token's id and
        orphaning usage rows under a phantom user id (AUTH-04).
        """
        if not raw or not str(raw).startswith(TOKEN_PREFIX):
            return None
        with self._lock:
            token_row = self._conn.execute(
                """
                SELECT * FROM tokens
                 WHERE token_hash = ? AND revoked = 0
                """,
                (_hash_token(raw),),
            ).fetchone()
            token = self._token_from_row(token_row)
            if token is None:
                return None
            user_row = self._conn.execute(
                "SELECT * FROM users WHERE id = ?",
                (token.user_id,),
            ).fetchone()
            user = self._user_from_row(user_row)
        if user is None:  # pragma: no cover - defensive
            return None
        return TokenAuth(user=user, token=token)

    # ------------------------------------------------------------------
    # Personal tokens and setup links (onboarding flow)
    # ------------------------------------------------------------------

    def create_personal_token(
        self,
        user_id: int,
        name: str,
        models: list[str] | None,
        secret: str,
        *,
        replace_all: bool = True,
    ) -> CreatedToken:
        """Mint a personal (re-derivable) token for the user.

        The onboarding flow (``replace_all``) enforces one token per user:
        minting revokes all of the user's active tokens (and drops their
        pending setup links) in the same transaction. The admin profile
        mint passes ``replace_all=False`` so an admin's token portfolio
        survives: only a previous personal token is replaced, which is what
        lets the chat playground use it (issue #294). *models* is the model
        scope enforced on /v1; ``None`` means unrestricted. Raises
        ``KeyError`` when *user_id* does not exist.
        """
        nonce = secrets.token_urlsafe(16)
        raw = _derive_personal_token(secret, user_id, nonce)
        now = _iso(_utcnow())
        with self._lock:
            exists = self._conn.execute(
                "SELECT id FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(user_id)
            try:
                if replace_all:
                    self._conn.execute(
                        "UPDATE tokens SET revoked = 1 WHERE user_id = ? AND revoked = 0",
                        (user_id,),
                    )
                    self._conn.execute(
                        "DELETE FROM setup_links WHERE user_id = ?", (user_id,)
                    )
                else:
                    self._conn.execute(
                        "UPDATE tokens SET revoked = 1 "
                        "WHERE user_id = ? AND revoked = 0 AND purpose = ?",
                        (user_id, _PERSONAL_TOKEN_PURPOSE),
                    )
                cursor = self._conn.execute(
                    """
                    INSERT INTO tokens
                        (user_id, name, token_hash, prefix, created_at,
                         purpose, model_scope, derive_nonce)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        name,
                        _hash_token(raw),
                        raw[: len(TOKEN_PREFIX) + 8],
                        now,
                        _PERSONAL_TOKEN_PURPOSE,
                        _dump_scopes(models),
                        nonce,
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            row = self._conn.execute(
                "SELECT * FROM tokens WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        token = self._token_from_row(row)
        if token is None:  # pragma: no cover - defensive
            raise RuntimeError("token row vanished after insert")
        return CreatedToken(**token.model_dump(), token=raw)

    def get_active_token(self, user_id: int) -> ApiToken | None:
        """Return the user's current token: newest active row, or None.

        A personal token wins over any legacy row so users who minted
        tokens before the onboarding flow still land on the right one.
        """
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM tokens
                 WHERE user_id = ? AND revoked = 0
                 ORDER BY (purpose = ?) DESC, id DESC
                 LIMIT 1
                """,
                (user_id, _PERSONAL_TOKEN_PURPOSE),
            ).fetchone()
        return self._token_from_row(row)

    def set_token_models(self, user_id: int, token_id: int, models: list[str]) -> bool:
        """Replace an active token's model scope; True when a row changed."""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE tokens
                   SET model_scope = ?
                 WHERE id = ? AND user_id = ? AND revoked = 0
                """,
                (_dump_scopes(models), token_id, user_id),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def reveal_personal_token(self, token_id: int, secret: str) -> str | None:
        """Re-derive the raw value of an active personal token.

        Returns None when the row is not an active personal token or the
        derived value no longer matches its stored hash (the session secret
        was rotated); callers then ask the user to mint a fresh token.
        """
        with self._lock:
            row = self._conn.execute(
                """
                SELECT user_id, token_hash, derive_nonce FROM tokens
                 WHERE id = ? AND revoked = 0 AND purpose = ?
                """,
                (token_id, _PERSONAL_TOKEN_PURPOSE),
            ).fetchone()
        if row is None or not row["derive_nonce"]:
            return None
        raw = _derive_personal_token(secret, row["user_id"], row["derive_nonce"])
        if not hmac.compare_digest(_hash_token(raw), row["token_hash"]):
            return None
        return raw

    def create_setup_link(
        self,
        user_id: int,
        token_id: int,
        harness: str,
        models: list[str],
        ttl_seconds: int,
    ) -> tuple[str, datetime]:
        """Create a short-lived setup-script link; returns ``(id, expiry)``.

        Only the SHA-256 of the link id is stored, and the row holds no
        credential: the script (token included) is rendered on fetch.
        Expired rows are purged opportunistically here.
        """
        link_id = "".join(
            secrets.choice(_SETUP_LINK_ALPHABET) for _ in range(_SETUP_LINK_LENGTH)
        )
        now = _utcnow()
        expires = now + timedelta(seconds=ttl_seconds)
        with self._lock:
            self._conn.execute(
                "DELETE FROM setup_links WHERE expires_at <= ?", (_iso(now),)
            )
            self._conn.execute(
                """
                INSERT INTO setup_links
                    (link_hash, user_id, token_id, harness, models, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _hash_token(link_id),
                    user_id,
                    token_id,
                    harness,
                    json.dumps(models),
                    _iso(expires),
                ),
            )
            self._conn.commit()
        return link_id, expires

    def resolve_setup_link(self, link_id: str) -> SetupLink | None:
        """Return the live setup link for *link_id*, or None.

        A link is live while it is unexpired and its token is still active.
        """
        with self._lock:
            row = self._conn.execute(
                """
                SELECT l.* FROM setup_links l
                  JOIN tokens t ON t.id = l.token_id
                 WHERE l.link_hash = ? AND l.expires_at > ? AND t.revoked = 0
                """,
                (_hash_token(link_id), _iso(_utcnow())),
            ).fetchone()
        if row is None:
            return None
        return SetupLink(
            user_id=row["user_id"],
            token_id=row["token_id"],
            harness=row["harness"],
            models=json.loads(row["models"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
        )

    # ------------------------------------------------------------------
    # Usage tracking (AUTH-04)
    # ------------------------------------------------------------------

    def record_usage(
        self,
        *,
        user_id: int,
        token_id: int,
        model: str,
        endpoint: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        request_count: int = 1,
    ) -> None:
        """Append one usage row and stamp the token's last-used time."""
        now = _iso(_utcnow())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage
                    (user_id, token_id, model, endpoint, request_count,
                     prompt_tokens, completion_tokens, total_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    token_id,
                    model,
                    endpoint,
                    request_count,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE tokens SET last_used_at = ? WHERE id = ?",
                (now, token_id),
            )
            self._conn.commit()

    def get_usage_summary(self, user_id: int) -> list[TokenUsage]:
        """Aggregate usage per (token, model, endpoint) for a user."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT t.id           AS token_id,
                       t.name         AS token_name,
                       t.created_at   AS token_created_at,
                       u.model,
                       u.endpoint,
                       SUM(u.request_count)     AS request_count,
                       SUM(u.prompt_tokens)     AS prompt_tokens,
                       SUM(u.completion_tokens) AS completion_tokens,
                       SUM(u.total_tokens)      AS total_tokens
                  FROM usage u
                  LEFT JOIN tokens t ON t.id = u.token_id
                 WHERE u.user_id = ?
                 GROUP BY u.token_id, u.model, u.endpoint
                 ORDER BY t.created_at DESC, u.model
                """,
                (user_id,),
            ).fetchall()
        return [
            TokenUsage(
                user_id=user_id,
                token_id=row["token_id"],
                token_name=row["token_name"],
                model=row["model"],
                endpoint=row["endpoint"],
                request_count=row["request_count"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            )
            for row in rows
        ]

    def get_usage_totals(self, user_id: int) -> UsageTotals:
        """Return headline request/token sums across all of a user's usage."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(request_count), 0)     AS request_count,
                       COALESCE(SUM(prompt_tokens), 0)     AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0)      AS total_tokens
                  FROM usage
                 WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
        return UsageTotals(
            request_count=row["request_count"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
        )

    # ------------------------------------------------------------------
    # Admin surfaces (RFE #113)
    # ------------------------------------------------------------------

    def list_users_with_stats(self) -> list[AdminUserStats]:
        """Return every user plus token and usage counts, newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT u.id, u.email, u.name, u.picture, u.is_admin, u.created_at,
                       (SELECT COUNT(*) FROM tokens t
                          WHERE t.user_id = u.id) AS token_count,
                       (SELECT COUNT(*) FROM tokens t
                          WHERE t.user_id = u.id AND t.revoked = 0)
                           AS active_token_count,
                       COALESCE((SELECT SUM(request_count) FROM usage w
                                   WHERE w.user_id = u.id), 0) AS request_count,
                       COALESCE((SELECT SUM(prompt_tokens) FROM usage w
                                   WHERE w.user_id = u.id), 0) AS prompt_tokens,
                       COALESCE((SELECT SUM(completion_tokens) FROM usage w
                                   WHERE w.user_id = u.id), 0) AS completion_tokens,
                       COALESCE((SELECT SUM(total_tokens) FROM usage w
                                   WHERE w.user_id = u.id), 0) AS total_tokens
                  FROM users u
                 ORDER BY u.created_at DESC, u.id DESC
                """
            ).fetchall()
        return [
            AdminUserStats(
                id=row["id"],
                email=row["email"],
                name=row["name"],
                picture=row["picture"],
                is_admin=bool(row["is_admin"]),
                created_at=_parse_iso(row["created_at"]),
                token_count=row["token_count"],
                active_token_count=row["active_token_count"],
                request_count=row["request_count"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            )
            for row in rows
        ]

    def list_leaderboard(
        self,
        *,
        include_admins: bool = False,
        since: str | None = None,
        until: str | None = None,
    ) -> list[LeaderboardEntry]:
        """Return users with token and usage counts, usage-first.

        Admin-role users are excluded by default: their tokens and usage
        stay out of the user-facing leaderboard (RFE #156). ``include_admins``
        widens the set for admin viewers who opt in (RFE #271); callers gate
        that on the viewer role, never on the client.

        ``since``/``until`` scope every usage sum to ``usage.created_at``
        in UTC (inclusive lower / exclusive upper bound, always paired by
        the endpoint); None leaves that side unbounded (RFE #299).
        """
        with self._lock:
            where = ""
            params: list[str] = []
            if since is not None:
                where += " AND created_at >= ?"
                params.append(since)
            if until is not None:
                where += " AND created_at < ?"
                params.append(until)
            rows = self._conn.execute(
                """
                SELECT u.id, u.email, u.name,
                       (SELECT COUNT(*) FROM tokens t
                          WHERE t.user_id = u.id) AS token_count,
                       (SELECT COUNT(*) FROM tokens t
                          WHERE t.user_id = u.id AND t.revoked = 0)
                           AS active_token_count,
                       COALESCE(w.request_count, 0) AS request_count,
                       COALESCE(w.prompt_tokens, 0) AS prompt_tokens,
                       COALESCE(w.completion_tokens, 0) AS completion_tokens,
                       COALESCE(w.total_tokens, 0) AS total_tokens
                  FROM users u
                  LEFT JOIN (
                       SELECT user_id,
                              SUM(request_count) AS request_count,
                              SUM(prompt_tokens) AS prompt_tokens,
                              SUM(completion_tokens) AS completion_tokens,
                              SUM(total_tokens) AS total_tokens
                         FROM usage
                        WHERE 1 = 1
                        """
                + where
                + """
                        GROUP BY user_id
                  ) w ON w.user_id = u.id
                """
                + ("" if include_admins else " WHERE u.is_admin = 0")
                + """
                 ORDER BY COALESCE(w.total_tokens, 0) DESC,
                          COALESCE(w.request_count, 0) DESC,
                          u.created_at ASC, u.id ASC
                """,
                params,
            ).fetchall()
        return [
            LeaderboardEntry(
                id=row["id"],
                email=row["email"],
                name=row["name"],
                token_count=row["token_count"],
                active_token_count=row["active_token_count"],
                request_count=row["request_count"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            )
            for row in rows
        ]

    def list_all_tokens(self) -> list[AdminTokenView]:
        """Return every token with its owner identity and usage, newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT tokens.*, users.email AS user_email, users.name AS user_name,
                       COALESCE(agg.request_count, 0)     AS request_count,
                       COALESCE(agg.prompt_tokens, 0)     AS prompt_tokens,
                       COALESCE(agg.completion_tokens, 0) AS completion_tokens,
                       COALESCE(agg.total_tokens, 0)      AS total_tokens
                  FROM tokens
                  JOIN users ON users.id = tokens.user_id
                  LEFT JOIN (
                      SELECT token_id,
                             SUM(request_count)     AS request_count,
                             SUM(prompt_tokens)     AS prompt_tokens,
                             SUM(completion_tokens) AS completion_tokens,
                             SUM(total_tokens)      AS total_tokens
                        FROM usage
                       GROUP BY token_id
                  ) agg ON agg.token_id = tokens.id
                 ORDER BY tokens.created_at DESC, tokens.id DESC
                """
            ).fetchall()
        return [
            AdminTokenView(
                id=row["id"],
                user_id=row["user_id"],
                user_email=row["user_email"],
                user_name=row["user_name"],
                name=row["name"],
                prefix=row["prefix"],
                created_at=_parse_iso(row["created_at"]),
                last_used_at=_parse_iso(row["last_used_at"]),
                revoked=bool(row["revoked"]),
                purpose=row["purpose"],
                endpoint_scope=_load_scopes(row["endpoint_scope"]),
                request_count=row["request_count"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            )
            for row in rows
        ]

    def get_user_usage_timeline(
        self, user_id: int, days: int = 30
    ) -> list[UsageTimelineRow]:
        """Return per-day usage aggregates for a user, newest day first."""
        cutoff = _iso(_utcnow() - timedelta(days=days))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT substr(created_at, 1, 10)                AS day,
                       COALESCE(SUM(request_count), 0)          AS request_count,
                       COALESCE(SUM(prompt_tokens), 0)          AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0)      AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0)           AS total_tokens
                  FROM usage
                 WHERE user_id = ? AND created_at >= ?
                 GROUP BY day
                 ORDER BY day DESC
                """,
                (user_id, cutoff),
            ).fetchall()
        return [
            UsageTimelineRow(
                day=row["day"],
                request_count=row["request_count"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            )
            for row in rows
        ]

    def get_usage_by_model(self) -> dict[str, UsageTotals]:
        """Return request/token sums per served model, across every user."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT model,
                       COALESCE(SUM(request_count), 0)     AS request_count,
                       COALESCE(SUM(prompt_tokens), 0)     AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0)      AS total_tokens
                  FROM usage
                 GROUP BY model
                 ORDER BY model
                """
            ).fetchall()
        return {
            row["model"]: UsageTotals(
                request_count=row["request_count"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            )
            for row in rows
        }

    def get_usage_totals_all(self) -> UsageTotals:
        """Return headline request/token sums across the whole store."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(request_count), 0)     AS request_count,
                       COALESCE(SUM(prompt_tokens), 0)     AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0)      AS total_tokens
                  FROM usage
                """
            ).fetchone()
        return UsageTotals(
            request_count=row["request_count"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
        )

    def revoke_any_token(self, token_id: int) -> bool:
        """Revoke any token by id (admin path), True when a live token was revoked."""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE tokens
                   SET revoked = 1
                 WHERE id = ? AND revoked = 0
                """,
                (token_id,),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Row handling
    # ------------------------------------------------------------------

    @staticmethod
    def _user_from_row(row: sqlite3.Row | None) -> User | None:
        """Convert a (possibly joined) users row to a User model."""
        if row is None:
            return None
        return User(
            id=row["id"],
            google_sub=row["google_sub"],
            issuer=row["issuer"],
            email=row["email"],
            name=row["name"],
            picture=row["picture"],
            is_admin=bool(row["is_admin"]),
            created_at=_parse_iso(row["created_at"]),
            updated_at=_parse_iso(row["updated_at"]),
        )

    @staticmethod
    def _token_from_row(row: sqlite3.Row | None) -> ApiToken | None:
        """Convert a (possibly joined) tokens row to an ApiToken model."""
        if row is None:
            return None
        return ApiToken(
            id=row["id"],
            user_id=row["user_id"],
            name=row["name"],
            prefix=row["prefix"],
            created_at=_parse_iso(row["created_at"]),
            last_used_at=_parse_iso(row["last_used_at"]),
            revoked=bool(row["revoked"]),
            endpoint_scope=_load_scopes(row["endpoint_scope"]),
            model_scope=_load_scopes(row["model_scope"]),
            purpose=row["purpose"],
        )
