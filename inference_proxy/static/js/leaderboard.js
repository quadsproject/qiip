// ponytail: vanilla fetch + DOM, same pattern as profile.js/admin_tokens.js.
// Leaderboard page: usage ranking of non-admin users plus the signed-in
// user's own token manager (create replaces the single personal token,
// delete revokes it) and a harness config download.

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  let state = null; // /onboarding/state payload
  let me = null; // /auth/me payload

  function clearChildren(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function tdCell(text, sortValue) {
    const td = document.createElement("td");
    td.textContent = text;
    if (sortValue !== undefined) td.dataset.sortValue = String(sortValue);
    return td;
  }

  function formatDate(value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
  }

  async function api(method, url, body) {
    const resp = await fetch(url, {
      method: method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    if (resp.status === 401) {
      window.location.href = "/leaderboard";
      throw new Error("Signed out");
    }
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(payload.detail || "HTTP " + resp.status);
    }
    return payload;
  }

  function modelName(model) {
    return (state && state.model_names && state.model_names[model]) || model;
  }

  // ------------------------------------------------------------------
  // Column sorting (shared js/table_sort.js)
  // ------------------------------------------------------------------

  const SORTABLE_TABLES = [
    { head: "leaderboard-head", body: "leaderboard-body" },
    { head: "tokens-head", body: "tokens-table-body" },
  ];

  function enableTableSort() {
    SORTABLE_TABLES.forEach((table) => {
      // The token table only exists on the normal-user view (admins manage
      // tokens on /profile), so absent tables are skipped.
      if (!$(table.head) || !$(table.body)) return;
      window.tableSort.enable($(table.head), $(table.body));
    });
  }

  function reapplyTableSort() {
    SORTABLE_TABLES.forEach((table) => {
      if (!$(table.head) || !$(table.body)) return;
      window.tableSort.reapply($(table.head), $(table.body));
    });
  }

  // ------------------------------------------------------------------
  // Leaderboard
  // ------------------------------------------------------------------

  function renderLeaderboard(rows, includeAdmins) {
    const body = $("leaderboard-body");
    clearChildren(body);
    // Set before the empty-state return so the note never stays "Loading...".
    // The note follows the scope of the response that rendered, not the live
    // checkbox, so a late success cannot leave the two out of step (RFE #271).
    const scope = includeAdmins ? "included" : "excluded";
    $("board-note").textContent =
      rows.length + " users ranked by total tokens (admins " + scope + ")";
    if (rows.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 8;
      td.textContent = "No other users yet.";
      td.className = "muted-status";
      tr.appendChild(td);
      body.appendChild(tr);
      reapplyTableSort();
      return;
    }
    rows.forEach((row, index) => {
      const tr = document.createElement("tr");
      tr.appendChild(tdCell(String(index + 1)));
      const user = document.createElement("td");
      user.append(row.name || row.email);
      // The " (you)" marker is decoration; the sort key is the name.
      user.dataset.sortValue = row.name || row.email;
      if (me && row.id === me.id) {
        const you = document.createElement("span");
        you.className = "muted-status";
        you.textContent = " (you)";
        user.appendChild(you);
      }
      tr.appendChild(user);
      tr.appendChild(tdCell(row.active_token_count + " / " + row.token_count, row.token_count));
      tr.appendChild(tdCell(String(row.request_count)));
      tr.appendChild(tdCell(String(row.prompt_tokens)));
      tr.appendChild(tdCell(String(row.completion_tokens)));
      tr.appendChild(tdCell(String(row.total_tokens)));
      tr.appendChild(
        tdCell(qiipFormatUsd(row.estimated_cost_usd), row.estimated_cost_usd)
      );
      body.appendChild(tr);
    });
    reapplyTableSort();
  }

  // ------------------------------------------------------------------
  // Your tokens
  // ------------------------------------------------------------------

  function revokeButton(token) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn btn-neutral btn-sm";
    button.textContent = token.revoked ? "Deleted" : "Delete";
    button.disabled = !!token.revoked;
    button.addEventListener("click", async () => {
      const ok = await confirmDialog({
        title: "Delete token",
        message:
          'Delete token "' +
          token.name +
          '"? It can no longer authenticate /v1 requests.',
        confirmLabel: "Delete",
        danger: true,
      });
      if (!ok) return;
      try {
        await api("DELETE", "/profile/tokens/" + token.id);
        showToast("Token deleted.", "success");
        await loadState();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    return button;
  }

  function tokenCopyButton() {
    return qiipTokenCopyButton({
      className: "token-copy",
      reveal: () => api("POST", "/onboarding/token/reveal"),
      notify: showToast,
    });
  }

  function renderTokens() {
    const body = $("tokens-table-body");
    clearChildren(body);
    const token = state.token;
    $("token-legacy-note").hidden = !token || Boolean(token.exportable);
    if (!token) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.textContent = "No token yet. Create one below.";
      td.className = "muted-status";
      tr.appendChild(td);
      body.appendChild(tr);
      reapplyTableSort();
      return;
    }
    const tr = document.createElement("tr");
    tr.appendChild(tdCell(token.name));
    const prefix = tdCell(token.prefix);
    if (token.exportable) prefix.appendChild(tokenCopyButton());
    tr.appendChild(prefix);
    tr.appendChild(tdCell(formatDate(token.created_at), token.created_at));
    tr.appendChild(
      tdCell(
        token.last_used_at ? formatDate(token.last_used_at) : "never",
        token.last_used_at || ""
      )
    );
    const status = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "badge badge-healthy";
    badge.textContent = "active";
    status.appendChild(badge);
    tr.appendChild(status);
    tr.appendChild(
      tdCell(token.models && token.models.length ? token.models.map(modelName).join(", ") : "Every model")
    );
    const actions = document.createElement("td");
    actions.appendChild(revokeButton(token));
    tr.appendChild(actions);
    body.appendChild(tr);
    reapplyTableSort();
  }

  // ------------------------------------------------------------------
  // Create token + config download
  // ------------------------------------------------------------------

  function fillSelect(select, options, placeholder) {
    clearChildren(select);
    const empty = document.createElement("option");
    empty.value = "";
    empty.textContent = placeholder;
    select.appendChild(empty);
    for (const option of options) {
      const el = document.createElement("option");
      el.value = option.value;
      el.textContent = option.label;
      if (option.disabled) el.disabled = true;
      select.appendChild(el);
    }
  }

  function selectedModels() {
    const model = $("token-model").value;
    if (model) return [model];
    const tokenModels = (state.token && state.token.models) || [];
    return tokenModels.length ? tokenModels : (state.models || []);
  }

  function updateDownloadButton() {
    const harness = $("token-harness").value;
    $("config-download-btn").disabled =
      !harness || !state.token || !state.token.exportable;
  }

  function wireTokenForm() {
    $("token-harness").addEventListener("change", updateDownloadButton);

    $("token-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const button = $("token-create-btn");
      button.disabled = true;
      try {
        const model = $("token-model").value;
        await api("POST", "/onboarding/token", {
          name: "default",
          models: model ? [model] : [],
        });
        showToast("Token created.", "success");
        await loadState();
        await loadLeaderboard();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        button.disabled = false;
      }
    });

    $("config-download-btn").addEventListener("click", async () => {
      const harness = $("token-harness").value;
      if (!harness || !state.token) return;
      let models = selectedModels();
      const harnessDef =
        (state.harnesses || []).find((h) => h.id === harness) || null;
      if (harnessDef && !harnessDef.multi_model && models.length !== 1) {
        models = models.slice(0, 1);
      }
      if (models.length === 0) {
        showToast("Select a model first.", "warning");
        return;
      }
      const button = $("config-download-btn");
      button.disabled = true;
      try {
        const resp = await fetch("/onboarding/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ harness: harness, models: models }),
        });
        if (resp.status === 401) {
          window.location.href = "/leaderboard";
          return;
        }
        if (!resp.ok) {
          const data = await resp.json().catch(() => ({}));
          throw new Error(data.detail || "HTTP " + resp.status);
        }
        const disposition = resp.headers.get("content-disposition") || "";
        const match = disposition.match(/filename="?([^";]+)"?/);
        const filename = match ? match[1] : harness + "-config";
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        showToast("Config downloaded.", "success");
        await loadState();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        button.disabled = false;
        updateDownloadButton();
      }
    });
  }

  // ------------------------------------------------------------------
  // Date filters (RFE #299)
  // ------------------------------------------------------------------
  // Modes: all-time, current calendar month (the default view), or an
  // explicit date range; every mode is evaluated in the selected IANA
  // timezone, so the month/range bounds shift with the zone.

  const FILTER_ALL = "all";
  const FILTER_MONTH = "month";
  const FILTER_RANGE = "range";
  let filterMode = FILTER_MONTH;
  let filterTz = "UTC";

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function tzDateParts(tz) {
    // The current calendar date in the given IANA zone, as year/month parts,
    // or null when the browser rejects the name (e.g. "localtime"); callers
    // then degrade to UTC.
    try {
      const parts = new Intl.DateTimeFormat("en-CA", {
        timeZone: tz,
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
      }).formatToParts(new Date());
      const map = {};
      parts.forEach((part) => { map[part.type] = part.value; });
      return { year: Number(map.year), month: Number(map.month) };
    } catch {
      return null;
    }
  }

  function daysInMonth(year, month) {
    // month is 1-based; Date.UTC(y, m, 0) is the last day of month m.
    return new Date(Date.UTC(year, month, 0)).getUTCDate();
  }

  function monthBounds(tz) {
    const parts = tzDateParts(tz) || tzDateParts("UTC");
    return {
      since: parts.year + "-" + pad2(parts.month) + "-01",
      // To = last included day: the endpoint treats `until` as inclusive
      // and adds one day, so this keeps the month exactly calendar-scoped.
      until:
        parts.year +
        "-" +
        pad2(parts.month) +
        "-" +
        pad2(daysInMonth(parts.year, parts.month)),
    };
  }

  function requestedScope() {
    // The scope the next fetch will ask for, read from the live controls
    // BEFORE the await: the restore snapshot must describe the request,
    // not whatever the controls show when the response lands (issue #302).
    const start = $("range-start");
    const end = $("range-end");
    if (filterMode === FILTER_RANGE && start.value && end.value) {
      return { mode: filterMode, since: start.value, until: end.value, tz: filterTz };
    }
    if (filterMode === FILTER_MONTH) {
      const bounds = monthBounds(filterTz);
      return {
        mode: filterMode,
        since: bounds.since,
        until: bounds.until,
        tz: filterTz,
      };
    }
    return { mode: FILTER_ALL, since: "", until: "", tz: filterTz };
  }

  function leaderboardUrl(include) {
    const scope = requestedScope();
    const params = new URLSearchParams();
    if (include) params.set("include_admins", "1");
    const start = $("range-start");
    const end = $("range-end");
    if (scope.mode === FILTER_MONTH) {
      // Refresh the picker from the same bounds the fetch uses, so a month
      // rollover in the selected zone cannot leave it showing a stale month.
      if (start) start.value = scope.since;
      if (end) end.value = scope.until;
    }
    if (scope.mode === FILTER_RANGE) {
      params.set("since", scope.since);
      params.set("until", scope.until);
    } else if (scope.mode === FILTER_MONTH) {
      params.set("since", scope.since);
      params.set("until", scope.until);
    }
    // A browser-rejected zone degrades to UTC: monthBounds falls back, and
    // the name is dropped so the server cannot interpret UTC bounds in it.
    if (scope.mode !== FILTER_ALL && tzDateParts(scope.tz) !== null) {
      params.set("tz", scope.tz);
    }
    const query = params.toString();
    return query ? "/onboarding/leaderboard?" + query : "/onboarding/leaderboard";
  }

  function setFilterMode(mode) {
    filterMode = mode;
    ["all", "month", "range"].forEach((name) => {
      const button = $("filter-" + name);
      if (button) button.setAttribute("aria-pressed", String(name === mode));
    });
    const start = $("range-start");
    const end = $("range-end");
    const tz = $("filter-tz");
    const editable = mode === FILTER_RANGE;
    if (start) start.disabled = !editable;
    if (end) end.disabled = !editable;
    // All mode sends no range, so the zone control has nothing to affect.
    if (tz) tz.disabled = mode === FILTER_ALL;
    if (mode === FILTER_MONTH) {
      // The picker always mirrors the active selection (RFE #299): Current
      // Month keeps it showing that month's bounds.
      const bounds = monthBounds(filterTz);
      if (start) start.value = bounds.since;
      if (end) end.value = bounds.until;
    } else if (mode === FILTER_ALL) {
      if (start) start.value = "";
      if (end) end.value = "";
    }
  }

  async function applyFilters() {
    // Date Range must not fetch until both bounds are picked.
    if (filterMode === FILTER_RANGE) {
      const start = $("range-start");
      const end = $("range-end");
      if (!start || !end || !start.value || !end.value) return;
    }
    try {
      await loadLeaderboard();
    } catch (err) {
      handleLeaderboardError(err);
    }
  }

  function wireFilters() {
    ["all", "month", "range"].forEach((name) => {
      const button = $("filter-" + name);
      if (button) button.addEventListener("click", async () => {
        setFilterMode(name);
        await applyFilters();
      });
    });
    const start = $("range-start");
    const end = $("range-end");
    const tz = $("filter-tz");
    if (start) start.addEventListener("change", applyFilters);
    if (end) end.addEventListener("change", applyFilters);
    if (tz) tz.addEventListener("change", async () => {
      filterTz = tz.value;
      // Refresh the picker so it shows the range the new zone implies.
      if (filterMode === FILTER_MONTH) setFilterMode(FILTER_MONTH);
      await applyFilters();
    });
  }

  // ------------------------------------------------------------------
  // Loading
  // ------------------------------------------------------------------

  async function loadState() {
    state = await api("GET", "/onboarding/state");
    renderTokens();
    fillSelect(
      $("token-model"),
      (state.models || []).map((model) => ({
        value: model,
        label: modelName(model),
      })),
      "All models (optional)"
    );
    fillSelect(
      $("token-harness"),
      (state.harnesses || []).map((harness) => ({
        value: harness.id,
        label: harness.label + (harness.available ? "" : " (soon)"),
        disabled: !harness.available,
      })),
      "None (skip config)"
    );
    updateDownloadButton();
  }

  // Monotonic request id so a stale leaderboard response can never repaint
  // the board over a newer scope the viewer already switched to (same pattern
  // as admin_tokens.js). A successful response is dropped only when a *newer
  // render* happened; a failed response is swallowed when a newer request has
  // started, because that request owns the page state and will render or
  // report its own failure. If the newer request also fails before anything
  // renders, its failure raises the page banner and no "Updated" stamp is
  // left over the skeleton. ``renderedInclude`` is the scope of the last
  // successful render: a failed newest toggle restores the control to it.
  let leaderboardRequest = 0;
  let renderedRequest = 0;
  let renderedInclude = false;
  // The filter scope the last successful render used, captured when the
  // request was SENT (see requestedScope) so a control changed mid-flight
  // cannot poison the restore; a failed fetch restores both control
  // families to it (issue #302, same contract as renderedInclude).
  let renderedScope = { mode: FILTER_MONTH, since: "", until: "", tz: "UTC" };

  // Sync every control family to one scope: the success path applies the
  // scope the winning request asked for, the failure path applies the last
  // rendered one, so the controls can never describe a board they do not
  // show (issue #302 review).
  function applyScopeToControls(scope, includeChecked, rendered) {
    const include = $("include-admins");
    const start = $("range-start");
    const end = $("range-end");
    const tz = $("filter-tz");
    filterTz = scope.tz;
    setFilterMode(scope.mode);
    if (tz) tz.value = scope.tz;
    // Before the first render there is no scope to restore; keep the
    // pickers mirroring the mode setFilterMode just filled.
    if (rendered) {
      if (start) start.value = scope.since;
      if (end) end.value = scope.until;
    }
    if (include) include.checked = includeChecked;
  }

  function restoreRenderedControls() {
    applyScopeToControls(renderedScope, renderedInclude, renderedRequest > 0);
  }

  function handleLeaderboardError(err) {
    // Every failure path restores BOTH control families: whichever catch
    // runs (filter control or include-admins toggle), neither family may
    // stay on a state the board does not show, whichever failure lands
    // first (issue #302).
    restoreRenderedControls();
    if (renderedRequest === 0) {
      // Nothing has rendered: the page banner is the durable signal.
      $("error-banner").textContent = "Could not load the page: " + err.message;
      $("error-banner").hidden = false;
    }
    showToast("Could not update the leaderboard: " + err.message, "error");
  }

  async function loadLeaderboard() {
    const request = ++leaderboardRequest;
    const include = $("include-admins");
    const wanted = !!(include && include.checked);
    const scope = requestedScope();
    const url = leaderboardUrl(wanted);
    let rows;
    try {
      rows = await api("GET", url);
    } catch (err) {
      // A superseded failure must not report: the newer request owns the
      // page state and will render or report its own failure.
      if (request !== leaderboardRequest) return;
      throw err;
    }
    if (request < renderedRequest) return;
    renderedRequest = request;
    renderedInclude = wanted;
    renderedScope = scope;
    // The winner's scope owns every control: a stale success (an older
    // fetch landing after a newer failure's restore) must not leave the
    // pickers or zone on the restored scope while the board shows its own
    // (issue #302 review).
    applyScopeToControls(scope, wanted, true);
    $("last-updated").textContent = "Updated " + new Date().toLocaleTimeString();
    $("error-banner").textContent = "";
    $("error-banner").hidden = true;
    renderLeaderboard(rows, wanted);
  }

  async function init() {
    enableTableSort();
    // Current Month is the default view on entry (RFE #299).
    setFilterMode(FILTER_MONTH);
    wireFilters();
    const includeToggle = $("include-admins");
    if (includeToggle) {
      includeToggle.addEventListener("change", async () => {
        try {
          await loadLeaderboard();
        } catch (err) {
          // Same contract as the filter controls: both families restore to
          // the last rendered scope, and a pre-render failure raises the
          // page banner (issue #302).
          handleLeaderboardError(err);
        }
      });
    }
    // The token manager is the normal-user half of the page: the admin
    // shell has no token form, and the onboarding endpoints refuse admins,
    // so the ranking alone loads for that view.
    const tokenSection = $("token-form");
    if (tokenSection) wireTokenForm();
    try {
      if (tokenSection) {
        me = await api("GET", "/auth/me");
        await loadState();
      }
      await loadLeaderboard();
    } catch (err) {
      $("error-banner").textContent = "Could not load the page: " + err.message;
      $("error-banner").hidden = false;
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
