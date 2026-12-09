"""Behavioral tests for the leaderboard page JavaScript (leaderboard.js).

The usage leaderboard and the signed-in user's token table sort by column
through the shared table_sort.js module; the ranking the server sends stays
the initial order until a header is activated. The token row shows only the
prefix, so the raw value is fetched on click by the clipboard icon next to it
(`Copy token`), and a token from before the onboarding flow (not exportable)
shows the note explaining why it cannot be copied or downloaded.
"""

from __future__ import annotations

import calendar
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LEADERBOARD_JS = _ROOT / "inference_proxy/static/js/leaderboard.js"
_TABLE_SORT_JS = _ROOT / "inference_proxy/static/js/table_sort.js"
_CLIPBOARD_JS = _ROOT / "inference_proxy/static/js/clipboard.js"
_FORMAT_USD_JS = _ROOT / "inference_proxy/static/js/format_usd.js"

_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const sortSource = fs.readFileSync(process.argv[1], "utf8");
const clipboardSource = fs.readFileSync(process.argv[2], "utf8");
const source = fs.readFileSync(process.argv[3], "utf8");
const formatSource = fs.readFileSync(process.argv[4], "utf8");

const elements = new Map();
const calls = [];
const toasts = [];
const clipboardWrites = [];
const deferred = [];
const deferredInclude = [];
const deferredFiltered = [];
const BOTH_FAIL = __BOTH_FAIL__;
const FILTER_ACTION = __FILTER_ACTION__;
const FAIL_FILTERED = __FAIL_FILTERED__;
const DEFER_FILTERED = __DEFER_FILTERED__;

class Element {
  constructor(tag) {
    this.tagName = tag || "div";
    this.children = [];
    this.listeners = {};
    this.attributes = {};
    this.dataset = {};
    this.parentNode = null;
    this.hidden = false;
    this.value = "";
    this.disabled = false;
    this._text = "";
  }
  // ponytail: own text first, then children in document order; the assignment
  // sites always set their own text before appending children, matching a real
  // browser closely enough for these tables.
  get textContent() {
    let text = this._text;
    for (const child of this.children) text += child.textContent;
    return text;
  }
  set textContent(value) {
    while (this.firstChild) this.removeChild(this.firstChild);
    this._text = String(value);
  }
  appendChild(child) {
    if (child.parentNode && child.parentNode.children) {
      const index = child.parentNode.children.indexOf(child);
      if (index !== -1) child.parentNode.children.splice(index, 1);
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  get firstChild() { return this.children[0] || null; }
  removeChild(child) {
    const at = this.children.indexOf(child);
    if (at !== -1) this.children.splice(at, 1);
    child.parentNode = null;
    return child;
  }
  append() {
    for (const node of arguments) {
      if (typeof node === "string") this._text += node;
      else this.appendChild(node);
    }
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  getAttribute(name) { return this.attributes[name] === undefined ? null : this.attributes[name]; }
  click() { if (this.listeners.click) this.listeners.click({}); }
}

function byId(id) {
  if (ABSENT_IDS.indexOf(id) !== -1) return null;
  if (!elements.has(id)) elements.set(id, new Element("div"));
  return elements.get(id);
}

// The admin view renders the ranking alone: the template omits the token
// cards, so their elements do not exist on the page. Kept in sync with the
// absent id set asserted by tests/api/test_onboarding.py
// (test_admin_sees_the_ranking_without_the_token_manager).
const ADMIN_VIEW = IS_ADMIN;
const ABSENT_IDS = ADMIN_VIEW
  ? ["tokens-head", "tokens-table-body", "token-legacy-note", "token-form",
     "token-model", "token-harness", "token-create-btn", "config-download-btn"]
  : ["include-admins"];

function buildHead(id, kinds) {
  const head = byId(id);
  const row = new Element("tr");
  kinds.forEach(function (kind) {
    const cell = new Element("th");
    if (kind) cell.dataset.sort = kind;
    row.appendChild(cell);
  });
  head.appendChild(row);
}

buildHead("leaderboard-head", [null, "text", "number", "number", "number", "number", "number", "number"]);
// The template ships the ranking state and a hidden error banner.
byId("leaderboard-head").children[0].children[6].setAttribute("aria-sort", "descending");
byId("error-banner").hidden = true;
// The template ships the Timezone select defaulted to UTC (RFE #299).
byId("filter-tz").value = "UTC";
if (!ADMIN_VIEW) buildHead("tokens-head", ["text", "text", "date", "date", "text", "text", null]);

// The page's default view is the current month in UTC (RFE #299); mirror the
// page's monthBounds() so the mock answers the exact URLs the page requests.
function monthBoundsUtc() {
  const now = new Date();
  const p = function (n) { return String(n).padStart(2, "0"); };
  const year = now.getUTCFullYear();
  const month = now.getUTCMonth() + 1;
  const last = new Date(Date.UTC(year, month, 0)).getUTCDate();
  return { since: year + "-" + p(month) + "-01", until: year + "-" + p(month) + "-" + p(last) };
}
const _MONTH = monthBoundsUtc();
const PLAIN_URL = "/onboarding/leaderboard?since=" + _MONTH.since + "&until=" + _MONTH.until + "&tz=UTC";
const WIDE_URL = "/onboarding/leaderboard?include_admins=1&since=" + _MONTH.since + "&until=" + _MONTH.until + "&tz=UTC";

const payloads = {
  "/auth/me": { id: 1, email: "me@example.com", name: "Me", picture: null },
  "/onboarding/state": {
    models: ["llama-3"],
    model_names: { "llama-3": "Llama 3" },
    harnesses: [],
    token: TOKEN,
  },
  [PLAIN_URL]: LEADERBOARD_ROWS,
  [WIDE_URL]: HAVE_INCLUDE ? INCLUDE_ROWS : undefined,
  "/onboarding/token": { name: "default" },
  "/onboarding/token/reveal": { token: "qiip_revealed_value" },
};

const sandbox = {
  console,
  Intl,
  showToast: function (message, type) { toasts.push([message, type]); },
  confirmDialog: async function () { return true; },
  navigator: {
    clipboard: {
      writeText: async function (text) { clipboardWrites.push(text); },
    },
  },
  document: {
    readyState: "complete",
    getElementById: byId,
    addEventListener() {},
    createElement(tag) { return new Element(tag); },
    createElementNS(ns, tag) { return new Element(tag); },
    body: new Element("body"),
  },
  location: { href: "", search: "" },
  confirm: function () { return true; },
  fetch: async function (url, options) {
    calls.push({ url: url, method: (options && options.method) || "GET" });
    // Only the default month URLs are keyed in payloads; every other
    // leaderboard URL (All, Date Range, degraded bad-tz, tz-only) is
    // answered with the same fixture rows so the filter tests exercise
    // the full request-to-render path instead of 404 error toasts.
    // Any widened fetch (include_admins=1, with or without range/zone
    // params) keeps the undefined payload the failure-path tests rely
    // on, whatever its exact query string (PR #300).
    const isWiden = url.indexOf("/onboarding/leaderboard") === 0
      && url.indexOf("include_admins=1") !== -1;
    const body = (url in payloads)
      ? payloads[url]
      : (url.indexOf("/onboarding/leaderboard") === 0 && !isWiden
          ? LEADERBOARD_ROWS
          : undefined);
    const plainIndex = calls.filter(function (call) {
      return call.url === PLAIN_URL;
    }).length - 1;
    const includeIndex = calls.filter(function (call) {
      return call.url === WIDE_URL;
    }).length - 1;
    const failed = (FAIL_FIRST_PLAIN
        && url === PLAIN_URL
        && plainIndex === 0)
      || (FAIL_PLAIN_AFTER >= 0
        && url === PLAIN_URL
        && plainIndex >= FAIL_PLAIN_AFTER)
      || (FAIL_INCLUDE_FIRST
        && url === WIDE_URL
        && includeIndex === 0)
      || (FAIL_FILTERED
        && url.indexOf("/onboarding/leaderboard") === 0
        && url !== PLAIN_URL
        && url !== WIDE_URL);
    const respond = function () {
      return {
        ok: !failed && body !== undefined,
        status: !failed && body !== undefined ? 200 : 404,
        json: async function () {
          return failed || body === undefined ? {} : body;
        },
      };
    };
    if (DEFER_FIRST && url === PLAIN_URL && deferred.length === 0) {
      // Hold the init plain fetch until the driver releases it, so the
      // request-id guard's stale-response path is exercised (RFE #271).
      return new Promise(function (resolve) {
        deferred.push(function () { resolve(respond()); });
      });
    }
    if (DEFER_INCLUDE && url === WIDE_URL) {
      // Hold widen fetches so the driver can choose the order in which they
      // resolve (RFE #271): with overlap mode the stale widen failure must
      // land while the re-check is still in flight to exercise the guard.
      return new Promise(function (resolve) {
        deferredInclude.push(function () { resolve(respond()); });
      });
    }
    if (DEFER_FILTERED
      && url.indexOf("/onboarding/leaderboard") === 0
      && url !== PLAIN_URL
      && url !== WIDE_URL
      && deferredFiltered.length === 0) {
      // Hold one filtered fetch (e.g. a zone change) so the driver can land
      // a newer failure first and release this as a stale-path success
      // (issue #302 review).
      return new Promise(function (resolve) {
        deferredFiltered.push(function () { resolve(respond()); });
      });
    }
    return respond();
  },
  setTimeout,
  setInterval() { return 1; },
  clearInterval() {},
  localStorage: { getItem() { return null; }, setItem() {} },
  URLSearchParams,
};

// In a browser `window` IS the global object; mirror that so helpers assigned
// to `window` are reachable by their bare names, exactly like in the pages.
sandbox.window = sandbox;

vm.createContext(sandbox);
vm.runInContext(sortSource, sandbox);
vm.runInContext(clipboardSource, sandbox);
vm.runInContext(formatSource, sandbox);
vm.runInContext(source, sandbox);

(async function () {
  // init() runs on load; wait for its fetches to settle.
  await new Promise(function (resolve) { setTimeout(resolve, 20); });

  // The token row's prefix cell carries the clipboard icon. Click it and
  // record the reveal call, the clipboard write and the toast; then check the
  // legacy-token note and the Download config gating below.
  const tokenBody = ADMIN_VIEW ? null : byId("tokens-table-body");
  const prefixCell = tokenBody && tokenBody.children[0]
    ? tokenBody.children[0].children[1]
    : null;
  const copyButton = prefixCell && prefixCell.children[0] ? prefixCell.children[0] : null;
  const revealBeforeClick = calls.filter(function (call) {
    return call.url === "/onboarding/token/reveal";
  }).length;
  if (!ADMIN_VIEW) {
    byId("token-harness").value = "pi";
    if (byId("token-harness").listeners.change) byId("token-harness").listeners.change({});
  }
  const downloadDisabled = ADMIN_VIEW ? null : byId("config-download-btn").disabled;
  if (copyButton) {
    await copyButton.listeners.click({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
  }
  const copy = {
    title: copyButton ? copyButton.title : null,
    ariaLabel: copyButton ? copyButton.getAttribute("aria-label") : null,
    className: copyButton ? copyButton.className : null,
    iconShapes: copyButton && copyButton.children[0]
      ? copyButton.children[0].children.map(function (child) { return child.tagName; })
      : [],
    prefixText: prefixCell ? prefixCell.textContent : null,
    revealBeforeClick: revealBeforeClick,
    revealAfterClick: calls.filter(function (call) {
      return call.url === "/onboarding/token/reveal";
    }).length,
    legacyNoteHidden: ADMIN_VIEW ? null : byId("token-legacy-note").hidden,
    downloadDisabled: downloadDisabled,
    clipboardWrites: clipboardWrites.slice(),
    toasts: toasts.slice(),
  };

  const headers = byId("leaderboard-head").children[0].children;
  if (SORT_INDEX >= 0) {
    const header = headers[SORT_INDEX];
    for (let click = 0; click < CLICK_COUNT; click += 1) header.click();
  }

  const tokenHeaders = ADMIN_VIEW ? [] : byId("tokens-head").children[0].children;
  if (!ADMIN_VIEW && TOKENS_SORT_INDEX >= 0) tokenHeaders[TOKENS_SORT_INDEX].click();

  const ranks = function () {
    return byId("leaderboard-body").children.map(function (row) {
      return row.children[0] ? row.children[0].textContent : "";
    });
  };
  const users = function () {
    return byId("leaderboard-body").children.map(function (row) {
      return row.children[1] ? row.children[1].textContent : "";
    });
  };
  const snapshot = {
    ranks: ranks(),
    users: users(),
    tokens: byId("leaderboard-body").children.map(function (row) {
      return row.children[2] ? row.children[2].textContent : "";
    }),
    costs: byId("leaderboard-body").children.map(function (row) {
      return row.children[7] ? row.children[7].textContent : "";
    }),
    emptyColSpan: byId("leaderboard-body").children[0] &&
      byId("leaderboard-body").children[0].children[0]
      ? byId("leaderboard-body").children[0].children[0].colSpan
      : null,
    aria: headers.map(function (cell) { return cell.getAttribute("aria-sort"); }),
    tokensAria: tokenHeaders.map(function (cell) { return cell.getAttribute("aria-sort"); }),
  };

  // Creating a token reloads the leaderboard, so the table renders again and
  // the sorter has to re-apply the active choice over the fresh rows.
  if (!ADMIN_VIEW && !NO_INTERACTION) {
    byId("token-form").listeners.submit({ preventDefault: function () {} });
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
  }

  // Admin view only: the Include admin users toggle refetches with the
  // parameter and swaps the note phrasing; unchecking restores the default
  // scope (RFE #271 criteria 1-4).
  const includeToggle = byId("include-admins");
  const noteBefore = byId("board-note").textContent;
  let uncheck = null;
  if (includeToggle && !NO_INTERACTION) {
    if (BOTH_FAIL) {
      // Hold the init fetch, check the box, then fail the widen and the init
      // in the requested completion order. Nothing renders, so the newest
      // failure must raise the page banner and no timestamp may be stamped.
      includeToggle.checked = true;
      const widen = includeToggle.listeners.change({});
      if (BOTH_FAIL === "init-last") {
        if (deferredInclude.length > 0) deferredInclude[0]();
        await widen;
        if (deferred.length > 0) deferred[0]();
      } else {
        if (deferred.length > 0) deferred[0]();
        if (deferredInclude.length > 0) deferredInclude[0]();
        await widen;
      }
      await new Promise(function (resolve) { setTimeout(resolve, 20); });
    } else if (STALE_INIT) {
      // The widen is held while the init fetch fails; the init failure is
      // superseded by the newer widen request and must not raise the banner.
      includeToggle.checked = true;
      const widen = includeToggle.listeners.change({});
      if (deferred.length > 0) deferred[0]();
      await new Promise(function (resolve) { setTimeout(resolve, 20); });
      if (deferredInclude.length > 0) deferredInclude[0]();
      await widen;
      await new Promise(function (resolve) { setTimeout(resolve, 20); });
    } else if (STALE_SUCCESS) {
      // The widen stays in flight while the viewer unchecks and that plain
      // fetch fails; the late widen success must sync the control and note
      // to the scope it renders (RFE #271).
      includeToggle.checked = true;
      const widen = includeToggle.listeners.change({});
      includeToggle.checked = false;
      await includeToggle.listeners.change({});
      if (deferredInclude.length > 0) deferredInclude[0]();
      await widen;
      await new Promise(function (resolve) { setTimeout(resolve, 20); });
    } else if (OVERLAP) {
      // The widen fetch (first include, held by DEFER_INCLUDE) stays in
      // flight while the viewer unchecks (a newer request); then a final
      // re-check starts while the stale widen is still held, so the stale
      // failure lands with the re-check in flight. loadLeaderboard swallows
      // that superseded failure, so the re-check owns the state and renders
      // the widened scope without a toast (RFE #271, issue #274).
      includeToggle.checked = true;
      const widen = includeToggle.listeners.change({});
      includeToggle.checked = false;
      await includeToggle.listeners.change({});
      includeToggle.checked = true;
      const recheck = includeToggle.listeners.change({});
      if (deferredInclude.length > 0) deferredInclude[0]();
      await widen;
      if (deferredInclude.length > 1) deferredInclude[1]();
      await recheck;
      await new Promise(function (resolve) { setTimeout(resolve, 20); });
    } else {
      includeToggle.checked = true;
      await includeToggle.listeners.change({});
      await new Promise(function (resolve) { setTimeout(resolve, 20); });
    }
  }
  const include = {
    before: noteBefore,
    fetches: calls.filter(function (call) {
      return call.url === WIDE_URL;
    }).length,
    note: byId("board-note").textContent,
    users: users(),
    toasts: toasts.slice(),
    checked: includeToggle ? includeToggle.checked : null,
  };
  // With DEFER_FIRST the init plain fetch is still pending here: release it
  // now that the widen response has rendered, and confirm the stale response
  // cannot repaint the board or the note (RFE #271).
  let defer = null;
  if (deferred.length > 0 && !STALE_INIT && !BOTH_FAIL) {
    deferred[0]();
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    defer = {
      note: byId("board-note").textContent,
      users: users(),
    };
  }
  if (includeToggle && !OVERLAP && !NO_INTERACTION && !STALE_INIT && !BOTH_FAIL) {
    const plainBefore = calls.filter(function (call) {
      return call.url === PLAIN_URL;
    }).length;
    includeToggle.checked = false;
    await includeToggle.listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    uncheck = {
      plainFetches: calls.filter(function (call) {
        return call.url === PLAIN_URL;
      }).length - plainBefore,
      note: byId("board-note").textContent,
      users: users(),
      checked: includeToggle ? includeToggle.checked : null,
      toasts: toasts.slice(),
    };
  }

  const filterLog = {
    fetches: calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; }),
    rangeStart: byId("range-start").value,
    rangeEnd: byId("range-end").value,
    tz: byId("filter-tz").value,
    tzDisabled: byId("filter-tz").disabled,
    pressed: ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    }),
    toasts: toasts.slice(),
  };
  if (FILTER_ACTION === "all") {
    byId("filter-all").click();
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.tzDisabled = byId("filter-tz").disabled;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "range") {
    byId("filter-range").click();
    await new Promise(function (resolve) { setTimeout(resolve, 10); });
    byId("range-start").value = "2026-11-01";
    byId("range-end").value = "2026-11-30";
    byId("range-start").listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    byId("filter-tz").value = "America/New_York";
    byId("filter-tz").listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.tz = byId("filter-tz").value;
    filterLog.tzDisabled = byId("filter-tz").disabled;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "rollover") {
    // A page left open across a month rollover: the picker shows stale
    // bounds until the next fetch refreshes it from the fetched bounds.
    byId("range-start").value = "2000-01-01";
    byId("range-end").value = "2000-01-02";
    byId("token-form").listeners.submit({ preventDefault: function () {} });
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.tzDisabled = byId("filter-tz").disabled;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "range-empty") {
    // All clears the picker; then Date Range with an unpicked range: the
    // token refresh path calls loadLeaderboard directly, so the URL must
    // not carry empty bounds (PR #300).
    byId("filter-all").click();
    await new Promise(function (resolve) { setTimeout(resolve, 10); });
    byId("filter-range").click();
    await new Promise(function (resolve) { setTimeout(resolve, 10); });
    byId("token-form").listeners.submit({ preventDefault: function () {} });
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "bad-tz") {
    // A browser-rejected zone name must not freeze the board (PR #300).
    byId("filter-tz").value = "localtime";
    byId("filter-tz").listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "fail-range") {
    // The harness fakes a server rejection with a 404 for the reversed-
    // range URL: the controls must return to the last rendered scope
    // (issue #302).
    byId("filter-range").click();
    await new Promise(function (resolve) { setTimeout(resolve, 10); });
    byId("range-start").value = "2026-12-01";
    byId("range-end").value = "2026-11-01";
    byId("range-start").listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.tz = byId("filter-tz").value;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "success-sync") {
    // The reviewer's repro: a zone fetch held in flight, a newer include
    // toggle failing (restoring the rendered scope), then the zone fetch
    // landing as a success - the success must sync the filter controls to
    // the scope it renders, not leave the restored ones in place.
    byId("filter-tz").value = "America/New_York";
    byId("filter-tz").listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 10); });
    includeToggle.checked = true;
    await includeToggle.listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    if (deferredFiltered.length > 0) deferredFiltered[0]();
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.tz = byId("filter-tz").value;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "fail-first") {
    // The init load failed, so no scope has rendered: a failed filter
    // change must still leave the pickers mirroring the mode instead of
    // clearing them (PR #305 review).
    byId("filter-tz").value = "America/New_York";
    byId("filter-tz").listeners.change({});
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.tz = byId("filter-tz").value;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.toasts = toasts.slice();
  } else if (FILTER_ACTION === "fail-mode") {
    // A mode-button failure restores the previously rendered mode, not
    // just values inside the already-pressed mode (issue #302 review).
    byId("filter-all").click();
    await new Promise(function (resolve) { setTimeout(resolve, 20); });
    filterLog.fetches = calls.filter(function (call) {
      return call.url.indexOf("/onboarding/leaderboard") === 0;
    }).map(function (call) { return call.url; });
    filterLog.rangeStart = byId("range-start").value;
    filterLog.rangeEnd = byId("range-end").value;
    filterLog.pressed = ["all", "month", "range"].map(function (id) {
      return byId("filter-" + id).getAttribute("aria-pressed");
    });
    filterLog.users = users();
    filterLog.toasts = toasts.slice();
  }

  process.stdout.write(JSON.stringify({
    ranks: snapshot.ranks,
    users: snapshot.users,
    tokens: snapshot.tokens,
    costs: snapshot.costs,
    emptyColSpan: snapshot.emptyColSpan,
    aria: snapshot.aria,
    tokensAria: snapshot.tokensAria,
    ranksAfterRerender: ranks(),
    usersAfterRerender: users(),
    ariaAfterRerender: headers.map(function (cell) {
      return cell.getAttribute("aria-sort");
    }),
    rowsAfterRerender: byId("leaderboard-body").children.length,
    leaderboardFetches: calls.filter(function (call) {
      return call.url === PLAIN_URL;
    }).length,
    fetches: calls.map(function (call) { return call.url; }),
    filter: filterLog,
    errorBannerText: byId("error-banner").textContent,
    errorBannerHidden: byId("error-banner").hidden,
    lastUpdated: byId("last-updated").textContent,
    include: include,
    defer: defer,
    uncheck: uncheck,
    copy: copy,
    tokenRows: ADMIN_VIEW ? [] : byId("tokens-table-body").children.map(function (row) {
      return row.children[0] ? row.children[0].textContent : "";
    }),
  }));
})().catch(function (error) {
  console.error(error);
  process.exit(1);
});
"""


def _run(
    users: list[dict[str, Any]],
    sort_index: int = -1,
    click_count: int = 1,
    token: dict[str, Any] | None = None,
    tokens_sort_index: int = -1,
    admin_view: bool = False,
    include_users: list[dict[str, Any]] | None = None,
    include_ok: bool = True,
    defer_first: bool = False,
    fail_plain_after: int = -1,
    defer_include: bool = False,
    fail_include_first: bool = False,
    overlap: bool = False,
    stale_success: bool = False,
    fail_first_plain: bool = False,
    no_interaction: bool = False,
    stale_init: bool = False,
    both_fail: str = "",
    filter_action: str = "",
    fail_filtered: bool = False,
    defer_filtered: bool = False,
    lang: str = "en_US.UTF-8",
) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js is required for leaderboard JS regressions")
    script = (
        _HARNESS.replace("IS_ADMIN", "true" if admin_view else "false")
        .replace("TOKENS_SORT_INDEX", str(tokens_sort_index))
        .replace("SORT_INDEX", str(sort_index))
        .replace("CLICK_COUNT", str(click_count))
        .replace("LEADERBOARD_ROWS", json.dumps(users))
        .replace("INCLUDE_ROWS", json.dumps(include_users or users))
        .replace("HAVE_INCLUDE", "true" if include_ok else "false")
        .replace("DEFER_FIRST", "true" if defer_first else "false")
        .replace("FAIL_PLAIN_AFTER", str(fail_plain_after))
        .replace("DEFER_INCLUDE", "true" if defer_include else "false")
        .replace("FAIL_INCLUDE_FIRST", "true" if fail_include_first else "false")
        .replace("OVERLAP", "true" if overlap else "false")
        .replace("STALE_SUCCESS", "true" if stale_success else "false")
        .replace("FAIL_FIRST_PLAIN", "true" if fail_first_plain else "false")
        .replace("NO_INTERACTION", "true" if no_interaction else "false")
        .replace("STALE_INIT", "true" if stale_init else "false")
        .replace("__BOTH_FAIL__", json.dumps(both_fail))
        .replace("__FILTER_ACTION__", json.dumps(filter_action))
        .replace("__FAIL_FILTERED__", "true" if fail_filtered else "false")
        .replace("__DEFER_FILTERED__", "true" if defer_filtered else "false")
        .replace("TOKEN", json.dumps(token))
    )
    result = subprocess.run(
        [
            node,
            "-e",
            script,
            str(_TABLE_SORT_JS),
            str(_CLIPBOARD_JS),
            str(_LEADERBOARD_JS),
            str(_FORMAT_USD_JS),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=3,
        env={**os.environ, "LANG": lang, "LC_ALL": lang},
    )
    assert result.returncode == 0, result.stderr
    parsed: object = json.loads(result.stdout)
    assert isinstance(parsed, dict)
    return parsed


def _user(user_id: int, name: str, tokens: int, requests: int = 1) -> dict[str, Any]:
    return {
        "id": user_id,
        "name": name,
        "email": f"{name.lower()}@example.com",
        "active_token_count": 1,
        "token_count": tokens,
        "request_count": requests,
        "prompt_tokens": tokens * 10,
        "completion_tokens": tokens * 5,
        "total_tokens": tokens * 15,
        "estimated_cost_usd": tokens * 0.01,
    }


def test_unsorted_leaderboard_keeps_server_ranking() -> None:
    # The server ranks by total tokens DESC: Bo (450) before Ann (150).
    result = _run([_user(1, "Bo", 30), _user(2, "Ann", 10)])

    assert result["users"] == ["Bo (you)", "Ann"]
    # The template carries the server's ranking state on Total tokens; every
    # other header starts unsorted.
    assert result["aria"][6] == "descending"
    assert set(result["aria"][:6]) == {None}
    assert result["aria"][7] is None


def test_leaderboard_sorts_by_total_tokens_descending() -> None:
    bo = _user(1, "Bo", 10)
    bo["total_tokens"] = 900
    ann = _user(2, "Ann", 30)
    ann["total_tokens"] = 1500
    cy = _user(3, "Cy", 20)
    cy["total_tokens"] = 300

    result = _run([ann, bo, cy], sort_index=6, click_count=2)

    # Lexicographic order would put "900" first; the number kind must not.
    assert result["users"] == ["Ann", "Bo (you)", "Cy"]
    assert result["aria"][6] == "descending"
    assert result["aria"][0] is None


def test_tokens_column_sorts_by_total_count_not_display_text() -> None:
    active_heavy = _user(1, "Bo", 1)
    active_heavy["active_token_count"] = 9
    total_heavy = _user(2, "Ann", 20)
    total_heavy["active_token_count"] = 1

    result = _run([total_heavy, active_heavy], sort_index=2)

    assert result["tokens"] == ["9 / 1", "1 / 20"]
    assert result["aria"][2] == "ascending"


def test_cost_column_formats_usd_and_sorts_by_numeric_value() -> None:
    # Both rows render "$9.00", so only the raw data-sort-value can order them.
    low = _user(1, "Bo", 900)
    low["estimated_cost_usd"] = 9.001
    high = _user(2, "Ann", 1000)
    high["estimated_cost_usd"] = 9.004

    result = _run([high, low], sort_index=7)

    assert result["costs"] == ["$9.00", "$9.00"]
    assert result["users"] == ["Bo (you)", "Ann"]
    assert result["aria"][7] == "ascending"


def test_cost_cell_renders_zero_for_no_usage() -> None:
    result = _run([_user(1, "Bo", 0)])

    assert result["costs"] == ["$0.00"]


def test_cost_cell_renders_zero_when_the_field_is_missing() -> None:
    # An older cached API response has no estimated_cost_usd.
    user = _user(1, "Bo", 10)
    del user["estimated_cost_usd"]

    result = _run([user])

    assert result["costs"] == ["$0.00"]


def test_cost_cell_stays_us_formatted_under_a_german_locale() -> None:
    result = _run([_user(1, "Bo", 900)], lang="de_DE.UTF-8")

    assert result["costs"] == ["$9.00"]


def test_empty_leaderboard_spans_all_columns() -> None:
    result = _run([])

    assert result["emptyColSpan"] == 8


def test_rank_column_is_fixed_and_keeps_each_users_rank() -> None:
    bo = _user(1, "Bo", 10, requests=1)
    bo["total_tokens"] = 900
    ann = _user(2, "Ann", 30, requests=9)
    ann["total_tokens"] = 300
    cy = _user(3, "Cy", 20, requests=5)
    cy["total_tokens"] = 600

    # Server order is the total-token ranking: Bo 900, Cy 600, Ann 300.
    unsorted = _run([bo, cy, ann])

    assert unsorted["ranks"] == ["1", "2", "3"]
    assert unsorted["aria"][6] == "descending"
    assert set(unsorted["aria"][:6]) == {None}
    assert unsorted["aria"][7] is None

    sorted_by_requests = _run([bo, cy, ann], sort_index=3, click_count=2)

    # Rank is the total-token standing, not the row position: it travels with
    # the user when another column drives the order, and a reload of the table
    # (creating a token re-renders it) keeps both the order and the ranks.
    assert sorted_by_requests["users"] == ["Ann", "Cy", "Bo (you)"]
    assert sorted_by_requests["ranks"] == ["3", "2", "1"]
    assert sorted_by_requests["usersAfterRerender"] == ["Ann", "Cy", "Bo (you)"]
    assert sorted_by_requests["ranksAfterRerender"] == ["3", "2", "1"]
    assert sorted_by_requests["rowsAfterRerender"] == 3
    assert sorted_by_requests["leaderboardFetches"] == 2
    assert sorted_by_requests["ariaAfterRerender"][3] == "descending"


def test_you_marker_does_not_join_the_user_sort_key() -> None:
    # Same display name and the same standing; the signed-in row (id 1) comes
    # first from the server.
    signed_in = _user(1, "Sam", 20)
    other = _user(2, "Sam", 20)

    result = _run([signed_in, other], sort_index=1)

    # Equal keys keep the server order: the " (you)" suffix must not become
    # part of the key and push the signed-in row after its namesake.
    assert result["ranks"] == ["1", "2"]
    assert result["users"][0] == "Sam (you)"
    assert result["users"][1] == "Sam"
    assert result["aria"][1] == "ascending"


def test_admin_view_renders_the_ranking_alone() -> None:
    # The admin shell omits the token cards (admins manage tokens on their
    # profile page), so the ranking must render and sort without touching
    # the onboarding endpoints, which answer 403 to admins.
    bo = _user(1, "Bo", 30)
    ann = _user(2, "Ann", 10)

    result = _run([bo, ann], admin_view=True, sort_index=6, click_count=2)

    assert result["users"] == ["Bo", "Ann"]
    assert result["aria"][6] == "descending"
    assert result["leaderboardFetches"] == 2
    # The ranking alone loads: no identity, state, token or config request.
    # (The admin harness then works its Include admin users toggle: one
    # widen fetch, then one plain fetch from unchecking -- RFE #271.)
    since, until = _month_bounds()
    assert result["fetches"] == [
        f"/onboarding/leaderboard?since={since}&until={until}&tz=UTC",
        f"/onboarding/leaderboard?include_admins=1&since={since}&until={until}&tz=UTC",
        f"/onboarding/leaderboard?since={since}&until={until}&tz=UTC",
    ]
    assert result["errorBannerText"] == ""
    assert result["tokenRows"] == []


def test_your_tokens_table_sorts_by_last_used() -> None:
    # Without a token the body is the empty state, so there is nothing to sort;
    # with one, activating "Last used" keeps the row and marks the column. One
    # token can never show a reorder, so the observable is the surviving row.
    empty = _run([_user(1, "Bo", 10)])
    assert empty["tokenRows"] == ["No token yet. Create one below."]
    assert empty["tokensAria"][3] is None

    token = {
        "name": "default",
        "prefix": "sk-abc",
        "created_at": "2026-01-02T03:04:05Z",
        "last_used_at": None,
    }
    result = _run([_user(1, "Bo", 10)], token=token, tokens_sort_index=3)

    assert result["tokenRows"] == ["default"]
    assert "No token yet" not in result["tokenRows"][0]
    assert result["tokensAria"][3] == "ascending"


def _copy_token(exportable: bool = True) -> dict[str, Any]:
    return {
        "id": 7,
        "name": "default",
        "prefix": "qiip_abc123",
        "created_at": "2026-10-01T10:00:00Z",
        "last_used_at": None,
        "models": ["llama-3"],
        "exportable": exportable,
    }


def test_prefix_cell_offers_the_copy_icon() -> None:
    result = _run([_user(1, "Bo", 10)], token=_copy_token())

    copy = result["copy"]
    assert copy["prefixText"] == "qiip_abc123"
    assert copy["title"] == "Copy token"
    assert copy["ariaLabel"] == "Copy token"
    assert copy["className"] == "token-copy"
    assert copy["iconShapes"] == ["path", "rect"]
    assert copy["legacyNoteHidden"] is True
    assert copy["downloadDisabled"] is False


def test_copy_icon_reveals_the_token_and_toasts() -> None:
    result = _run([_user(1, "Bo", 10)], token=_copy_token())

    copy = result["copy"]
    assert copy["revealBeforeClick"] == 0
    assert copy["revealAfterClick"] == 1
    assert copy["clipboardWrites"] == ["qiip_revealed_value"]
    assert copy["toasts"] == [["Token copied to clipboard.", "success"]]


def test_legacy_token_has_no_copy_icon_and_explains_itself() -> None:
    result = _run([_user(1, "Bo", 10)], token=_copy_token(exportable=False))

    copy = result["copy"]
    assert copy["title"] is None
    assert copy["prefixText"] == "qiip_abc123"
    assert copy["legacyNoteHidden"] is False
    assert copy["downloadDisabled"] is True
    assert copy["toasts"] == []


def test_admin_toggle_fetches_with_include_and_swaps_note() -> None:
    """The admin view's Include admin users checkbox refetches the ranking
    with include_admins=1, repaints the widened board, and unchecking
    restores the default scope (RFE #271 criteria 1-4)."""
    narrow = [_user(1, "Bo", 30), _user(2, "Ann", 10)]
    wide = [
        _user(3, "Root", 5000),
        _user(1, "Bo", 30),
        _user(2, "Ann", 10),
    ]
    result = _run(narrow, include_users=wide, admin_view=True)

    include = result["include"]
    assert include["before"].endswith("users ranked by total tokens (admins excluded)")
    assert include["fetches"] == 1
    assert include["checked"] is True
    assert "users ranked by total tokens (admins included)" in include["note"]
    # The widened payload (not just a URL swap) repaints the table.
    assert include["users"] == ["Root", "Bo", "Ann"]

    uncheck = result["uncheck"]
    assert uncheck["plainFetches"] == 1
    assert uncheck["note"].endswith("users ranked by total tokens (admins excluded)")
    assert uncheck["users"] == ["Bo", "Ann"]


def test_admin_toggle_failure_reports_toast_and_keeps_scope() -> None:
    """A failed toggle fetch surfaces a toast and leaves the board on the
    scope that is actually rendered (RFE #271)."""
    result = _run(
        [_user(1, "Bo", 30), _user(2, "Ann", 10)],
        admin_view=True,
        include_ok=False,
    )

    include = result["include"]
    assert include["note"].endswith("users ranked by total tokens (admins excluded)")
    assert include["users"] == ["Bo", "Ann"]
    # The control is put back in step with the still-rendered scope.
    assert include["checked"] is False
    assert include["toasts"][0][0].startswith("Could not update the leaderboard:")
    assert include["toasts"][0][1] == "error"
    # The default-scope render is untouched by the failed toggle.
    assert result["uncheck"]["users"] == ["Bo", "Ann"]


def test_two_consecutive_failures_keep_control_on_rendered_scope() -> None:
    """Check then uncheck before either response settles, with both fetches
    failing: the control must end on the scope the board renders, not on
    the last attempted one (RFE #271)."""
    result = _run(
        [_user(1, "Bo", 30), _user(2, "Ann", 10)],
        admin_view=True,
        include_ok=False,
        fail_plain_after=1,
    )

    # The init render (scope excluded) is the only successful render; the
    # widen and the uncheck fetches both fail.
    assert result["include"]["checked"] is False
    assert result["uncheck"]["checked"] is False
    assert result["uncheck"]["note"].endswith(
        "users ranked by total tokens (admins excluded)"
    )
    assert result["uncheck"]["users"] == ["Bo", "Ann"]
    assert len(result["uncheck"]["toasts"]) == 2
    assert all(toast[1] == "error" for toast in result["uncheck"]["toasts"])


def test_failed_newer_toggle_does_not_drop_init_render() -> None:
    """The only successful response must render even when a newer request
    started and failed: the init plain fetch resolves after the widen fetch
    failed and must still paint the default scope (RFE #271)."""
    result = _run(
        [_user(1, "Bo", 30), _user(2, "Ann", 10)],
        admin_view=True,
        defer_first=True,
        include_ok=False,
    )

    defer = result["defer"]
    assert defer["note"].endswith("users ranked by total tokens (admins excluded)")
    assert defer["users"] == ["Bo", "Ann"]
    assert result["errorBannerText"] == ""
    assert result["include"]["toasts"][0][1] == "error"


def test_stale_failed_toggle_does_not_clobber_newer_toggle() -> None:
    """A failed widen superseded by a newer toggle must not revert the
    control out from under the newer fetch: the final re-check still wins
    and renders the widened scope (RFE #271)."""
    narrow = [_user(1, "Bo", 30), _user(2, "Ann", 10)]
    wide = [
        _user(3, "Root", 5000),
        _user(1, "Bo", 30),
        _user(2, "Ann", 10),
    ]
    result = _run(
        narrow,
        include_users=wide,
        admin_view=True,
        defer_include=True,
        fail_include_first=True,
        overlap=True,
    )

    include = result["include"]
    assert include["checked"] is True
    assert include["note"].endswith("users ranked by total tokens (admins included)")
    assert include["users"] == ["Root", "Bo", "Ann"]
    # The superseded failure is swallowed: the newer request owns the state,
    # so the stale widen reports no toast.
    assert include["toasts"] == []


def test_stale_widen_success_syncs_control_and_note() -> None:
    """A widen held in flight must sync the checkbox and note when it wins
    after the viewer's uncheck fetch failed (RFE #271)."""
    narrow = [_user(1, "Bo", 30), _user(2, "Ann", 10)]
    wide = [
        _user(3, "Root", 5000),
        _user(1, "Bo", 30),
        _user(2, "Ann", 10),
    ]
    result = _run(
        narrow,
        include_users=wide,
        admin_view=True,
        defer_include=True,
        fail_plain_after=1,
        stale_success=True,
    )

    include = result["include"]
    assert include["checked"] is True
    assert include["note"].endswith("users ranked by total tokens (admins included)")
    assert include["users"] == ["Root", "Bo", "Ann"]


@pytest.mark.parametrize("order", ["init-last", "widen-last"])
def test_both_fail_before_any_render_shows_banner_and_no_timestamp(order: str) -> None:
    """When the init fetch and the first toggle both fail before anything
    renders, the banner reports the newest failure and no stale 'Updated'
    stamp is left over the skeleton (issue #274)."""
    result = _run(
        [_user(1, "Bo", 30)],
        admin_view=True,
        defer_first=True,
        fail_first_plain=True,
        defer_include=True,
        fail_include_first=True,
        both_fail=order,
    )

    assert result["errorBannerText"].startswith("Could not load the page:")
    assert result["errorBannerHidden"] is False
    assert result["lastUpdated"] == ""
    assert result["include"]["checked"] is False
    assert result["include"]["users"] == []
    assert result["include"]["toasts"][0][0].startswith(
        "Could not update the leaderboard:"
    )


def test_stale_init_failure_does_not_show_banner_over_rendered_board() -> None:
    """The initial fetch failing after a toggle rendered must not unhide the
    page error banner over a correct board (issue #274)."""
    narrow = [_user(1, "Bo", 30), _user(2, "Ann", 10)]
    wide = [
        _user(3, "Root", 5000),
        _user(1, "Bo", 30),
        _user(2, "Ann", 10),
    ]
    result = _run(
        narrow,
        include_users=wide,
        admin_view=True,
        defer_first=True,
        fail_first_plain=True,
    )

    defer = result["defer"]
    assert defer["note"].endswith("users ranked by total tokens (admins included)")
    assert defer["users"] == ["Root", "Bo", "Ann"]
    assert result["errorBannerText"] == ""
    assert result["errorBannerHidden"] is True
    assert result["lastUpdated"].startswith("Updated ")


def test_init_failure_while_widen_in_flight_does_not_show_banner() -> None:
    """A superseded init failure that lands before the widen renders must not
    raise the banner once the widen succeeds (issue #274)."""
    narrow = [_user(1, "Bo", 30), _user(2, "Ann", 10)]
    wide = [
        _user(3, "Root", 5000),
        _user(1, "Bo", 30),
        _user(2, "Ann", 10),
    ]
    result = _run(
        narrow,
        include_users=wide,
        admin_view=True,
        defer_first=True,
        defer_include=True,
        fail_first_plain=True,
        stale_init=True,
    )

    include = result["include"]
    assert include["checked"] is True
    assert include["note"].endswith("users ranked by total tokens (admins included)")
    assert include["users"] == ["Root", "Bo", "Ann"]
    assert result["errorBannerText"] == ""
    assert result["errorBannerHidden"] is True
    assert result["lastUpdated"].startswith("Updated ")


def test_newest_init_failure_still_shows_the_banner() -> None:
    """A newest initial fetch failure still reports through the page banner."""
    result = _run(
        [_user(1, "Bo", 30)],
        admin_view=True,
        defer_first=True,
        fail_first_plain=True,
        no_interaction=True,
    )

    assert result["defer"]["users"] == []
    assert result["errorBannerText"].startswith("Could not load the page:")
    assert result["errorBannerHidden"] is False
    assert result["lastUpdated"] == ""


def test_stale_init_response_does_not_repaint_widened_scope() -> None:
    """The request-id guard: the init (plain) response resolving *after*
    the toggle's widen response must not repaint the rows or note (RFE #271)."""
    narrow = [_user(1, "Bo", 30), _user(2, "Ann", 10)]
    wide = [
        _user(3, "Root", 5000),
        _user(1, "Bo", 30),
        _user(2, "Ann", 10),
    ]
    result = _run(
        narrow,
        include_users=wide,
        admin_view=True,
        defer_first=True,
    )

    include = result["include"]
    defer = result["defer"]
    assert include["note"].endswith("users ranked by total tokens (admins included)")
    assert include["users"] == ["Root", "Bo", "Ann"]
    # The released stale init response was dropped: rows and note still
    # come from the widened payload.
    assert defer["note"].endswith("users ranked by total tokens (admins included)")
    assert defer["users"] == ["Root", "Bo", "Ann"]


def test_normal_view_has_no_include_toggle() -> None:
    """The checkbox element does not exist for non-admin viewers, so nothing
    is fetched with the parameter (RFE #271)."""
    result = _run([_user(1, "Bo", 30), _user(2, "Ann", 10)])

    assert result["include"]["fetches"] == 0
    assert result["include"]["note"].endswith(
        "users ranked by total tokens (admins excluded)"
    )
    assert "/onboarding/leaderboard?include_admins=1" not in result["fetches"]


def test_no_token_hides_the_note_and_offers_no_copy_icon() -> None:
    result = _run([_user(1, "Bo", 10)])

    copy = result["copy"]
    assert copy["title"] is None
    assert copy["legacyNoteHidden"] is True
    assert result["tokenRows"] == ["No token yet. Create one below."]


def test_delete_still_sits_in_the_actions_cell() -> None:
    result = _run([_user(1, "Bo", 10)], token=_copy_token())

    # The actions cell holds Delete alone; the copy icon belongs to the prefix.
    assert result["copy"]["prefixText"] == "qiip_abc123"
    assert result["tokenRows"] == ["default"]


def _month_bounds() -> tuple[str, str]:
    """Current calendar month in UTC as (since, last day), mirroring the page
    (RFE #299)."""
    now = datetime.now(UTC)
    last = calendar.monthrange(now.year, now.month)[1]
    return (
        f"{now.year}-{now.month:02d}-01",
        f"{now.year}-{now.month:02d}-{last:02d}",
    )


def _no_error_toasts(toasts: list[list[str]]) -> bool:
    """True when no toast is a leaderboard update failure (PR #300)."""
    return not any(
        "Could not update the leaderboard" in message for message, _ in toasts
    )


def test_current_month_is_the_default_view_and_limits_the_fetch() -> None:
    """On entry Current Month is pressed and the fetch carries the current
    month's bounds in UTC (RFE #299)."""
    since, until = _month_bounds()
    result = _run([_user(1, "Bo", 10)])

    assert result["filter"]["fetches"][0] == (
        f"/onboarding/leaderboard?since={since}&until={until}&tz=UTC"
    )
    assert result["filter"]["pressed"] == ["false", "true", "false"]
    assert result["filter"]["rangeStart"] == since
    assert result["filter"]["rangeEnd"] == until
    assert result["filter"]["tz"] == "UTC"
    assert result["filter"]["tzDisabled"] is False
    assert result["users"] == ["Bo (you)"]


def test_all_button_switches_to_all_time_and_clears_the_picker() -> None:
    result = _run([_user(1, "Bo", 10)], filter_action="all")

    assert result["filter"]["fetches"][-1] == "/onboarding/leaderboard"
    assert result["filter"]["pressed"] == ["true", "false", "false"]
    assert result["filter"]["rangeStart"] == ""
    assert result["filter"]["rangeEnd"] == ""
    # Without a range the zone control has nothing to affect (PR #300).
    assert result["filter"]["tzDisabled"] is True
    # The All fetch is served and re-renders, with no failure toast.
    assert result["filter"]["users"] == ["Bo (you)"]
    assert _no_error_toasts(result["filter"]["toasts"])


def test_date_range_and_timezone_drive_the_request() -> None:
    result = _run([_user(1, "Bo", 10)], filter_action="range")

    assert result["filter"]["pressed"] == ["false", "false", "true"]
    assert result["filter"]["rangeStart"] == "2026-11-01"
    assert result["filter"]["rangeEnd"] == "2026-11-30"
    last = result["filter"]["fetches"][-1]
    assert "since=2026-11-01&until=2026-11-30" in last
    assert last.endswith("&tz=America%2FNew_York")
    # The Date Range and timezone fetches are served and re-render.
    assert result["filter"]["users"] == ["Bo (you)"]
    assert _no_error_toasts(result["filter"]["toasts"])


def test_month_picker_stays_in_lockstep_with_the_fetched_bounds() -> None:
    """A stale picker (page left open across a month rollover) is refreshed
    from the same bounds the next fetch uses (PR #300)."""
    since, until = _month_bounds()
    result = _run([_user(1, "Bo", 10)], filter_action="rollover")

    assert result["filter"]["rangeStart"] == since
    assert result["filter"]["rangeEnd"] == until
    assert result["filter"]["fetches"][-1] == (
        f"/onboarding/leaderboard?since={since}&until={until}&tz=UTC"
    )


def test_unsupported_timezone_name_falls_back_to_utc_without_dying() -> None:
    """A browser-rejected zone (e.g. localtime, if ever offered) must not
    freeze the board: the fetch still happens, degraded to UTC and with
    the name dropped so the server keeps UTC interpretation (PR #300)."""
    since, until = _month_bounds()
    result = _run([_user(1, "Bo", 10)], filter_action="bad-tz")

    assert result["filter"]["fetches"][-1] == (
        f"/onboarding/leaderboard?since={since}&until={until}"
    )
    # The degraded fetch is served, re-renders, and raises no error toast:
    # the board did not die.
    assert result["filter"]["users"] == ["Bo (you)"]
    assert _no_error_toasts(result["filter"]["toasts"])


def test_empty_date_range_omits_empty_bounds_from_the_request() -> None:
    """Date Range with an unpicked range never sends since/until, so the
    direct loadLeaderboard callers cannot 400 on empty dates (PR #300)."""
    result = _run([_user(1, "Bo", 10)], filter_action="range-empty")

    assert result["filter"]["fetches"][-1] == "/onboarding/leaderboard"
    # The all-time fetch is served and re-renders with no failure toast.
    assert result["filter"]["users"] == ["Bo (you)"]
    assert _no_error_toasts(result["filter"]["toasts"])


def test_failed_filter_fetch_restores_the_rendered_controls() -> None:
    """A rejected range 404s: the controls return to the last rendered
    scope (the reversed bounds must not stick), matching the include-admins
    contract (issue #302)."""
    since, until = _month_bounds()
    result = _run([_user(1, "Bo", 10)], filter_action="fail-range", fail_filtered=True)

    # The last rendered scope is Date Range on the current month's bounds
    # (the mode click fetches with the retained picker values first).
    assert result["filter"]["pressed"] == ["false", "false", "true"]
    assert result["filter"]["rangeStart"] == since
    assert result["filter"]["rangeEnd"] == until
    assert result["filter"]["users"] == ["Bo (you)"]
    # The failure is reported, not silently swallowed.
    assert not _no_error_toasts(result["filter"]["toasts"])


def test_failed_mode_change_restores_the_previous_mode() -> None:
    """A failed mode-button fetch restores the previously rendered mode
    with its pickers, not just values inside the pressed mode
    (issue #302 review)."""
    since, until = _month_bounds()
    result = _run([_user(1, "Bo", 10)], filter_action="fail-mode", fail_filtered=True)

    assert result["filter"]["pressed"] == ["false", "true", "false"]
    assert result["filter"]["rangeStart"] == since
    assert result["filter"]["rangeEnd"] == until
    assert result["filter"]["users"] == ["Bo (you)"]
    assert not _no_error_toasts(result["filter"]["toasts"])


def test_stale_success_syncs_the_filter_controls() -> None:
    """An older fetch landing as a success after a newer failure's restore
    must sync the pickers and zone to the scope it renders, exactly as the
    include-admins checkbox is synced (issue #302 review)."""
    result = _run(
        [_user(1, "Bo", 10)],
        admin_view=True,
        include_ok=False,
        filter_action="success-sync",
        defer_filtered=True,
    )

    # The zone fetch's scope won: the board renders it and the controls
    # follow (previously only the checkbox was synced on success). The
    # admin view never loads /auth/me, so the row has no (you) marker.
    assert result["filter"]["tz"] == "America/New_York"
    assert result["filter"]["pressed"] == ["false", "true", "false"]
    assert result["filter"]["users"] == ["Bo"]


def test_failed_first_load_keeps_the_pickers_on_the_mode() -> None:
    """No render ever succeeded: a failed filter change must leave the
    pickers mirroring Current Month instead of clearing them
    (PR #305 review)."""
    since, until = _month_bounds()
    result = _run(
        [_user(1, "Bo", 10)],
        filter_action="fail-first",
        fail_first_plain=True,
        fail_filtered=True,
        no_interaction=True,
    )

    assert result["filter"]["pressed"] == ["false", "true", "false"]
    assert result["filter"]["rangeStart"] == since
    assert result["filter"]["rangeEnd"] == until
    # The zone select is restored to the rendered default too.
    assert result["filter"]["tz"] == "UTC"
    assert not _no_error_toasts(result["filter"]["toasts"])
