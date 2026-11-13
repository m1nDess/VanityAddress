"use strict";
// The texts and the language live in i18n.js: t(key, ...) gives a text in the current language `lang`.
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
// Speeds assumed until a search has run on this machine (RTX 5070 Ti): a phrase costs ~1.14 µs (PBKDF2),
// every further address of the same phrase ~0.006 µs.
const PHRASE_RATE = 8.8e5, EXTRA_ADDR_COST = 0.0054;
function defaultRate() {
  return mode === "key" ? 2.5e9 : addresses * PHRASE_RATE / (1 + EXTRA_ADDR_COST * (addresses - 1));
}
let mode = "seed", network = "eth", intensity = "normal", state = "init", addresses = 1;
const lastRate = {};                       // measured addresses (keys) per second, by rateKey()
const rateKey = () => (mode === "key" ? "key" : "seed:" + addresses);
let resultsSince = 0, results = [];
let lastStatus = null;                     // the latest answer of /api/status (redrawn when the language changes)
const revealed = new Set();

// positions a rule of each type can have; "anywhere" is worded differently for a run and a count
const POSITIONS = { pattern: ["start", "end", "any"], run: ["start", "end", "both", "any"], count: ["any"] };
const posLabel = (type, pos) => (type !== "pattern" && pos === "any" ? t("rule.pos.any." + type) : t("rule.pos." + pos));
const COIN = { eth: 60, tron: 195 };
const WALLET = { eth: "MetaMask", tron: "TronLink" };
// units of the speed / counter tiles: [rate, checked]
function units(m, n) {
  return t(m === "key" ? "unit.key" : n > 1 ? "unit.addr" : "unit.seed");
}
function renderHints() {
  const seedMode = mode === "seed";
  $("#mode-hint").textContent = t("mode.hint." + mode);
  $("#addresses-field").hidden = !seedMode;
  const path = `m/44'/${COIN[network]}'/0'/0/`;
  let net = t("net.hint." + network);
  if (seedMode) {
    net += addresses > 1 ? t("net.path.many", path, addresses, WALLET[network]) : t("net.path.one", path, WALLET[network]);
    $("#addresses-hint").textContent = addresses > 1
      ? t("addr.hint.many", addresses, fmtNum(defaultRate()), Math.round(defaultRate() / PHRASE_RATE), WALLET[network])
      : t("addr.hint.one");
  }
  $("#net-hint").textContent = net;
  $("#u-rate").textContent = units(mode, addresses)[0];
  $("#u-checked").textContent = units(mode, addresses)[1];
}

// ---------------------------------------------------------------- formatting
function fmtNum(n) {
  if (n == null) return "—";
  const u = t("num.units");
  if (n >= 1e12) return (n / 1e12).toFixed(2) + u[0];
  if (n >= 1e9) return (n / 1e9).toFixed(2) + u[1];
  if (n >= 1e6) return (n / 1e6).toFixed(2) + u[2];
  if (n >= 1e4) return (n / 1e3).toFixed(1) + u[3];
  return Math.round(n).toString();
}
function fmtDur(s) {
  if (s == null || !isFinite(s)) return "—";
  const u = t("dur");
  if (s < 1) return u.lt1;
  if (s < 90) return Math.round(s) + u.s;
  if (s < 5400) return Math.round(s / 60) + u.min;
  if (s < 172800) return (s / 3600).toFixed(1) + u.h;
  if (s < 3.15e7 * 2) return Math.round(s / 86400) + u.d;
  const y = s / 3.15e7;
  return (y < 1e6 ? Math.round(y).toLocaleString(numLocale()) : y.toExponential(1)) + u.y;
}
function fmtOdds(p) {
  if (!p) return t("odds.none");
  const n = 1 / p;
  return t("odds", n < 1e6 ? Math.round(n).toLocaleString(numLocale()) : n.toExponential(2).replace("e+", "·10^"));
}
function fmtClock(s) {
  s = Math.floor(s);
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), ss = s % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(ss).padStart(2, "0");
}
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------------------------------------------------------------- api
// Every call says which language the server should answer in (rule descriptions, error messages).
async function api(path, body) {
  let opt = {};
  if (body === undefined) path += (path.includes("?") ? "&" : "?") + "lang=" + lang;
  else opt = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, lang }) };
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// ---------------------------------------------------------------- rules editor
function seg(id, onChange) {
  $$("#" + id + " button").forEach((b) => b.addEventListener("click", () => {
    $$("#" + id + " button").forEach((x) => x.classList.toggle("on", x === b));
    onChange(b.dataset.v);
  }));
}

function addRule(init = {}) {
  if ($$("#rules .rule").length >= 8) return;
  const el = $("#rule-tpl").content.firstElementChild.cloneNode(true);
  applyI18n(el);
  const type = $(".r-type", el), pos = $(".r-pos", el), val = $(".r-value", el), cls = $(".r-class", el);
  const mode = $(".r-mode", el), min = $(".r-min", el), cs = $(".r-case", el), minLabel = $(".r-min-label", el);
  type.value = init.type || "pattern";
  // A pattern has no modes: every match is saved and the search goes on. Its number is how many characters
  // of the pattern have to match (empty = all of them); "anywhere" matches whole or not at all.
  const layout = () => {
    const pat = type.value === "pattern", whole = pat && pos.value === "any";
    mode.hidden = pat;
    minLabel.hidden = !pat;
    minLabel.textContent = t(whole ? "rule.min.all" : "rule.min.label");
    min.hidden = whole;
    min.title = minLabel.title = pat ? t("rule.min.title") : "";
    if (!pat) { min.placeholder = ""; min.max = 40; }
  };
  const refresh = (resetDefaults) => {
    const kind = type.value;
    const prev = pos.value;
    pos.innerHTML = POSITIONS[kind].map((v) => `<option value="${v}">${esc(posLabel(kind, v))}</option>`).join("");
    pos.value = POSITIONS[kind].includes(prev) ? prev : POSITIONS[kind][0];
    cls.hidden = kind !== "count";
    val.hidden = kind === "count" && cls.value !== "char";
    val.maxLength = 40;
    // run / count take one character or a set: "8B" = any mix of 8 and B, e.g. 888BB88BBBB
    val.placeholder = t("rule.ph." + kind);
    if (resetDefaults) {
      mode.value = kind === "pattern" ? "collect" : "improve";
      min.value = kind === "pattern" ? "" : kind === "run" ? 4 : (network === "eth" ? 10 : 4);
    }
    layout();
    estimate();
  };
  el.relabel = () => { applyI18n(el); refresh(false); };     // the language has changed
  type.addEventListener("change", () => refresh(true));
  cls.addEventListener("change", () => refresh(false));
  pos.addEventListener("change", layout);
  [pos, val, mode, min, cs].forEach((x) => x.addEventListener("input", estimate));
  $(".r-del", el).addEventListener("click", () => { el.remove(); estimate(); });
  $("#rules").appendChild(el);
  if (init.value) val.value = init.value;
  refresh(true);
  if (init.position) { pos.value = init.position; layout(); }
  if (init.min) min.value = init.min;
  cs.checked = network === "tron";
  estimate();
}

function ruleSpecs() {
  return $$("#rules .rule").map((el) => {
    const kind = $(".r-type", el).value, pat = kind === "pattern";
    const spec = {
      type: kind, position: $(".r-pos", el).value, value: $(".r-value", el).value.trim(),
      mode: pat ? "collect" : $(".r-mode", el).value, case_sensitive: $(".r-case", el).checked,
    };
    if (kind === "count") spec.class = $(".r-class", el).value;
    const m = parseInt($(".r-min", el).value, 10);
    if (m > 0 && !(pat && spec.position === "any")) spec.min = m;   // the hidden number of "anywhere" is not sent
    return spec;
  });
}

let estTimer = null;
function estimate() {
  clearTimeout(estTimer);
  estTimer = setTimeout(async () => {
    const els = $$("#rules .rule");
    const specs = ruleSpecs();
    // estimate each rule on its own so one invalid rule doesn't hide the others
    await Promise.all(specs.map(async (spec, i) => {
      const out = $(".r-est", els[i]);
      try {
        const r = (await api("/api/estimate", { network, rules: [spec] })).rules[0];
        const rate = lastRate[rateKey()] || defaultRate();
        const perSec = r.p * rate;
        const eta = r.p ? 1 / perSec : null;
        out.classList.toggle("bad", !r.p);
        const len = r.len || r.min;         // (a server started before the update does not send the length)
        const pat = spec.type === "pattern", whole = pat && r.min >= len;
        if (pat && $(".r-type", els[i]).value === "pattern") {   // (the rule may have changed type meanwhile)
          const num = $(".r-min", els[i]);    // the number field shows what an empty one means: the whole pattern
          num.placeholder = len;
          num.max = len;
        }
        const need = !pat ? `, ≥ ${r.min}` : whole ? "" : t("est.need", r.min, len);
        let txt = t("est.line", r.desc + need, fmtOdds(r.p), fmtDur(eta)) +
                  (lastRate[rateKey()] ? "" : t("est.at", fmtNum(defaultRate())));
        if (spec.mode === "collect" && perSec > 2) txt += t("est.flood", Math.round(perSec), whole);
        out.textContent = txt;
      } catch (e) {
        out.classList.add("bad");
        out.textContent = e.message;
        if (spec.type === "pattern") $(".r-min", els[i]).placeholder = "";
      }
    }));
  }, 250);
}

// ---------------------------------------------------------------- status / results
// What a rule saves from now on, in the words of the rule editor.
function goal(r) {
  if (r.mode === "improve") return t("goal.improve", r.next);
  if (r.type === "pattern") return r.next >= r.len ? t("goal.pattern.all") : t("goal.pattern.part", r.next, r.len);
  return t("goal.collect", r.next);
}

function renderStatus(st) {
  lastStatus = st;
  state = st.state;
  const pill = $("#state");
  pill.textContent = t("state." + st.state);
  pill.className = "pill " + st.state;
  $("#gpu").textContent = st.gpu ? `${st.gpu.name} · ${st.gpu.arch} · ${st.gpu.sms} SM` : t("gpu.loading");
  const running = st.state === "running";
  $("#start").disabled = st.state !== "idle";
  $("#start").hidden = running;
  $("#stop").hidden = !running;
  $("#settings").disabled = running;          // no changes to a search in flight: they would not apply anyway
  $("#lock-note").hidden = !running;
  renderAutostop();
  $("#found-path").textContent = t("results.file", st.found_path);
  if (st.state === "error" && st.error) { $("#error").hidden = false; $("#error").textContent = st.error; }

  const s = st.session;
  if (!s) return;
  const sAddr = s.addresses || 1;
  if (s.rate) lastRate[s.mode === "key" ? "key" : "seed:" + sAddr] = s.rate;
  $("#u-rate").textContent = units(s.mode, sAddr)[0];
  $("#u-checked").textContent = units(s.mode, sAddr)[1];
  $("#s-rate").textContent = fmtNum(s.rate);
  $("#s-checked").textContent = fmtNum(s.checked);
  $("#s-elapsed").textContent = fmtClock(s.elapsed);
  $("#s-found").textContent = s.found;
  // one line per rule; the cells carry their labels for the narrow layout, where there is no table header
  const key = t("progress.key");
  $("#rule-progress").innerHTML = `
    <div class="rp-head">${t("progress.head").map((h) => `<span>${esc(h)}</span>`).join("")}</div>` +
    s.rules.map((r) => `
    <div class="rp">
      <span class="t">${esc(r.desc)}</span>
      <span class="c" data-k="${esc(key[0])}"><b>${r.hits}</b></span>
      <span class="c" data-k="${esc(key[1])}"><b>${r.best || "—"}</b></span>
      ${r.mode === "improve" && !r.p_next
        ? `<span class="c span">${t("progress.max")}</span>`
        : `<span class="c" data-k="${esc(key[2])}"><b>${esc(goal(r))}</b></span>
      <span class="c" data-k="${esc(key[3])}"><b>${esc(fmtOdds(r.p_next))}</b></span>
      <span class="c" data-k="${esc(key[4])}"><b>${esc(fmtDur(r.eta_next_s))}</b></span>`}
    </div>`).join("");
  const notice = $("#stop-notice");
  notice.hidden = s.stop_reason !== "found";
  if (s.stop_reason === "found") notice.textContent = t("notice.stop", s.found, fmtDur(s.elapsed), running);
  const extra = [`${t("extra.mode." + s.mode)} · ${t("extra.net", s.network.toUpperCase())}`, t("extra.batch", fmtNum(s.batch))];
  if (sAddr > 1) extra.push(t("extra.addr", sAddr, fmtNum(s.rate / sAddr)));
  if (s.stop_after && s.stop_reason !== "found") extra.push(t("extra.stop", s.stop_after));
  if (s.after_stop) extra.push(t("extra.afterStop", s.after_stop));
  if (s.related_skipped) extra.push(t("extra.related", s.related_skipped));
  if (s.dropped) extra.push(t("extra.dropped", s.dropped));
  if (s.mismatch) extra.push(t("extra.mismatch", s.mismatch));
  if (s.queue) extra.push(t("extra.queue", s.queue));
  $("#session-extra").textContent = extra.join(" · ");
}

function highlight(addr, spans) {
  const marks = new Array(addr.length).fill(false);
  (spans || []).forEach(([a, b]) => { for (let i = a; i < b; i++) marks[i] = true; });
  let out = "", open = false;
  for (let i = 0; i < addr.length; i++) {
    if (marks[i] && !open) { out += "<mark>"; open = true; }
    if (!marks[i] && open) { out += "</mark>"; open = false; }
    out += esc(addr[i]);
  }
  return out + (open ? "</mark>" : "");
}

const MAX_SHOWN = 300;      // the newest wallets drawn on the page (the file keeps them all)
const emptyResults = () => `
  <div class="empty">
    <svg viewBox="0 0 24 24" fill="none" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M3 7.5A2.5 2.5 0 0 1 5.5 5H17a2 2 0 0 1 2 2v1.5"/>
      <path d="M3 7.5V17a2.5 2.5 0 0 0 2.5 2.5H19a2 2 0 0 0 2-2v-7a2 2 0 0 0-2-2H5.5A2.5 2.5 0 0 1 3 7.5Z"/>
      <circle cx="16.6" cy="14" r="1.1"/>
    </svg>
    <div class="et">${esc(t("results.empty.title"))}</div>
    <div>${esc(t("results.empty.text"))}</div>
  </div>`;

function renderResults() {
  const box = $("#results");
  box.classList.toggle("empty", !results.length);
  $("#results-count").textContent = results.length || "";
  $("#results-more").textContent = results.length > MAX_SHOWN ? t("results.more", MAX_SHOWN, results.length) : "";
  if (!results.length) { box.innerHTML = emptyResults(); return; }
  const showAll = $("#show-all").checked;
  box.innerHTML = results.slice().reverse().slice(0, MAX_SHOWN).map((r, k) => {
    const idx = results.length - 1 - k;
    const hidden = !(showAll || revealed.has(idx));
    const what = r.mnemonic ? "seed" : "key";     // what the wallet is kept as: a phrase or a bare key
    // account number of the address inside the phrase's wallet (the last path component + 1)
    const acct = r.index > 0 ? `<span>${t("res.acct", r.index)}</span>` : "";
    return `
    <div class="res" data-i="${idx}">
      <div class="addr">${highlight(r.address, r.spans)}</div>
      <div class="meta"><span>${r.network.toUpperCase()}</span><span>${esc(t("res.kind." + what))}</span><span>${esc(r.rule)} — <b>${r.score}</b></span><span>${esc(r.time.replace("T", " "))}</span>${r.path ? `<span>${esc(r.path)}</span>` : ""}${acct}</div>
      <div class="seed ${hidden ? "hidden" : ""}">${esc(what === "key" ? r.private_key : r.mnemonic)}</div>
      <div class="btns">
        <button data-act="reveal">${esc(t((hidden ? "res.show." : "res.hide.") + what))}</button>
        <button data-act="seed">${esc(t("res.copy." + what))}</button>
        <button data-act="addr">${esc(t("res.copy.addr"))}</button>
      </div>
      ${what === "key" ? "" : `<details><summary>${esc(t("res.privkey"))}</summary><code>${hidden ? esc(t("res.hidden")) : esc(r.private_key)}</code></details>`}
    </div>`;
  }).join("");
}

$("#results").addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const i = +b.closest(".res").dataset.i;
  const r = results[i];
  if (b.dataset.act === "reveal") { revealed.has(i) ? revealed.delete(i) : revealed.add(i); renderResults(); return; }
  const text = b.dataset.act === "seed" ? (r.mnemonic || r.private_key) : r.address;
  try { await navigator.clipboard.writeText(text); b.textContent = t("res.copied"); } catch { b.textContent = t("res.copyFailed"); }
  setTimeout(renderResults, 1200);
});
$("#show-all").addEventListener("change", renderResults);

// One round of polling per second. `epoch` changes when the answers in flight are no longer wanted
// (the language has changed and the wallets are asked for again).
let epoch = 0, pollTimer = null;
async function poll() {
  clearTimeout(pollTimer);
  const mine = epoch;
  try {
    const st = await api("/api/status");
    const r = await api("/api/results?since=" + resultsSince);
    if (mine !== epoch) return;
    renderStatus(st);
    if (r.results.length) {
      results = results.concat(r.results);
      resultsSince += r.results.length;
      renderResults();
    }
  } catch (e) { /* server restarting */ }
  if (mine === epoch) pollTimer = setTimeout(poll, 1000);
}

// ---------------------------------------------------------------- language
function setLang(v) {
  lang = v;
  try { localStorage.setItem(LANG_KEY, v); } catch (e) { /* storage is off: the choice lasts until the page closes */ }
  renderLang();
  $$("#rules .rule").forEach((el) => el.relabel());
  if (lastStatus) renderStatus(lastStatus);
  // the names of the rules (of the search and of every wallet) come from the server: ask for them again
  results = [];
  resultsSince = 0;
  epoch++;
  renderResults();
  poll();
}
function renderLang() {
  document.documentElement.lang = lang;
  $$("#lang button").forEach((b) => b.classList.toggle("on", b.dataset.v === lang));
  applyI18n();
  if (!lastStatus) $("#gpu").textContent = t("gpu.loading");
  renderHints();
  renderAutostop();
}

// ---------------------------------------------------------------- actions
seg("lang", setLang);
seg("mode", (v) => { mode = v; renderHints(); estimate(); });
seg("network", (v) => {
  network = v;
  renderHints();
  $$("#rules .r-case").forEach((c) => (c.checked = v === "tron"));
  estimate();
});
seg("addresses", (v) => { addresses = +v; renderHints(); estimate(); });
seg("intensity", (v) => (intensity = v));
$("#add-rule").addEventListener("click", () => addRule());
// auto-stop: the number field only matters (and only unlocks) with the box ticked
function stopAfter() {
  if (!$("#stop-on").checked) return 0;
  return Math.min(1000, Math.max(1, parseInt($("#stop-after").value, 10) || 1));
}
function renderAutostop() {
  const locked = state === "running";         // like the settings: no changes to a search in flight
  $("#autostop").classList.toggle("locked", locked);
  $("#stop-on").disabled = locked;
  $("#stop-after").disabled = locked || !$("#stop-on").checked;
  $("#stop-unit").textContent = t("stop.unit", Math.max(1, parseInt($("#stop-after").value, 10) || 1));
}
$("#stop-on").addEventListener("change", renderAutostop);
$("#stop-after").addEventListener("input", renderAutostop);
$("#start").addEventListener("click", async () => {
  $("#error").hidden = true;
  try { await api("/api/start", { mode, network, intensity, addresses, stop_after: stopAfter(), rules: ruleSpecs() }); }
  catch (e) { $("#error").hidden = false; $("#error").textContent = e.message; }
});
$("#stop").addEventListener("click", () => api("/api/stop", {}).catch(() => {}));

renderLang();
addRule({ type: "run", position: "start", value: "" });
renderResults();
poll();
