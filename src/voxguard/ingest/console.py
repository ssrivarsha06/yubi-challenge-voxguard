"""Live Call Monitor: a single self-contained page served at ``/``.

It replays sample calls (or calls you type) turn by turn through the REAL streaming endpoints
(/v1/calls/start, /turns, /end), so what you see is exactly what a voice platform would receive.
Transcript text is untrusted: the page only ever inserts it with ``textContent``.
"""

CONSOLE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VoxGuard Live Monitor</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --line: #e1e0d9; --ring: rgba(11,11,11,0.10); --accent: #2a78d6; --accent-ink: #ffffff;
  --agent: #eef4fc; --customer: #f3f2ee; --good: #0ca30c; --good-ink: #006300; --warn: #fab219;
  --bad: #d03b3b; --bad-wash: #fbeaea; --sys: #f6f3e8;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --line: #2c2c2a; --ring: rgba(255,255,255,0.10); --accent: #3987e5; --accent-ink: #ffffff;
    --agent: #17263a; --customer: #242422; --good-ink: #0ca30c; --bad-wash: #3a1d1d; --sys: #2a2618;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { padding: 14px 20px; border-bottom: 1px solid var(--line); background: var(--surface);
         display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
header h1 { font-size: 18px; margin: 0; font-weight: 650; }
header .sub { color: var(--ink-2); font-size: 13px; }
header a { color: var(--accent); font-size: 13px; margin-left: auto; }
main { display: grid; grid-template-columns: 290px minmax(0, 1fr) 340px; gap: 16px; padding: 16px;
       max-width: 1400px; margin: 0 auto; }
@media (max-width: 1100px) { main { grid-template-columns: 1fr; } }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 14px; }
h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--ink-2); margin: 0 0 10px; }
.samples button { display: block; width: 100%; text-align: left; margin: 0 0 6px; padding: 8px 10px;
                  border: 1px solid var(--line); border-radius: 8px; background: transparent; color: var(--ink);
                  cursor: pointer; font: inherit; }
.samples button:hover { border-color: var(--accent); }
.samples button.active { border-color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
.samples .t { font-weight: 600; font-size: 13.5px; }
.samples .e { color: var(--ink-2); font-size: 12px; }
.controls { display: flex; gap: 8px; align-items: center; margin: 10px 0 0; flex-wrap: wrap; }
label { color: var(--ink-2); font-size: 12.5px; }
select, input[type=text], input[type=range] { font: inherit; color: var(--ink); }
select, input[type=text] { background: var(--page); border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; }
.btn { background: var(--accent); color: var(--accent-ink); border: 0; border-radius: 6px; padding: 7px 12px;
       font: inherit; font-weight: 600; cursor: pointer; }
.btn.ghost { background: transparent; color: var(--ink); border: 1px solid var(--line); }
.btn:disabled { opacity: .45; cursor: default; }
#transcript { min-height: 360px; display: flex; flex-direction: column; gap: 10px; }
.empty { color: var(--muted); text-align: center; padding: 60px 10px; }
.turn { max-width: 88%; padding: 9px 12px; border-radius: 10px; border: 1px solid var(--ring); }
.turn.agent { background: var(--agent); align-self: flex-start; }
.turn.customer { background: var(--customer); align-self: flex-end; }
.turn.unspoken { opacity: .4; text-decoration: line-through; }
.turn .who { font-size: 11.5px; color: var(--ink-2); display: flex; gap: 8px; justify-content: space-between; }
.turn .text { white-space: pre-wrap; word-break: break-word; margin-top: 2px; }
.turn.flagged { border: 2px solid var(--bad); }
.chips { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
.chip { font-size: 11.5px; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--line); background: var(--surface); }
.chip.bad { border-color: var(--bad); }
.chip.ok { color: var(--good-ink); }
.sys { align-self: center; font-size: 12.5px; color: var(--ink-2); background: var(--sys); border-radius: 999px;
       padding: 4px 12px; }
.banner { display: none; margin: 0 0 12px; padding: 12px 14px; border-radius: 10px; font-weight: 650;
          border: 2px solid var(--bad); background: var(--bad-wash); }
.banner.show { display: block; }
.banner .small { font-weight: 400; color: var(--ink-2); font-size: 12.5px; }
.state { font-size: 22px; font-weight: 650; margin: 2px 0 8px; }
.icon { font-weight: 700; }
.icon.ok { color: var(--good); } .icon.bad { color: var(--bad); } .icon.rev { color: var(--warn); }
.v { border-top: 1px solid var(--line); padding: 8px 0; }
.v .h { display: flex; justify-content: space-between; gap: 8px; font-weight: 600; font-size: 13px; }
.v .m { color: var(--ink-2); font-size: 12.5px; }
.v .x { font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: var(--ink-2); margin-top: 4px;
        word-break: break-word; }
mark { background: transparent; color: var(--ink); border-bottom: 2px solid var(--bad); font-weight: 600; }
.sev { font-size: 11px; padding: 1px 7px; border-radius: 999px; border: 1px solid var(--line); font-weight: 600; }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; font-size: 12.5px; color: var(--ink-2); }
.kv b { color: var(--ink); font-weight: 600; }
.composer { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
.composer input[type=text] { flex: 1 1 260px; }
footer { color: var(--muted); font-size: 12px; text-align: center; padding: 10px 0 20px; }
</style>
</head>
<body>
<header>
  <h1>VoxGuard Live Monitor</h1>
  <span class="sub">Each turn goes through the real streaming API - policy checks run as the call happens.</span>
  <a href="/docs">API docs</a>
</header>
<main>
  <section class="card">
    <h2>Sample calls</h2>
    <div class="samples" id="samples"></div>
    <div class="controls">
      <label for="speed">Speed</label>
      <input type="range" id="speed" min="0" max="1500" step="100" value="700">
    </div>
    <h2 style="margin-top:18px">Your own call</h2>
    <div class="controls">
      <button class="btn ghost" id="custom">Start a custom call</button>
    </div>
  </section>

  <section class="card">
    <div class="banner" id="banner"></div>
    <div id="transcript"><div class="empty">Pick a sample call, or start your own.</div></div>
    <div class="composer" id="composer" hidden>
      <select id="speaker" aria-label="Speaker"><option value="agent">Agent</option><option value="customer">Customer</option></select>
      <input type="text" id="text" placeholder="Type what is said, e.g. Please share the OTP you received" aria-label="Utterance">
      <button class="btn" id="send">Send turn</button>
      <button class="btn ghost" id="end">End call</button>
    </div>
  </section>

  <section class="card">
    <h2>Call status</h2>
    <div class="state" id="state">Idle</div>
    <div class="kv" id="meta"></div>
    <h2 style="margin-top:16px">Findings</h2>
    <div id="findings"><div class="m" style="color:var(--muted)">None yet.</div></div>
  </section>
</main>
<footer id="foot"></footer>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let samples = [], run = 0, live = null, shown = new Set();

async function api(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "content-type": "application/json" },
                                  body: body === undefined ? undefined : JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
}

function excerpt(text) {            // "...[[span]]..." -> text nodes + <mark>; markup is never parsed from data
  const box = el("div", "x");
  const parts = text.split(/\[\[|\]\]/);
  parts.forEach((p, i) => box.appendChild(i % 2 ? el("mark", null, p) : document.createTextNode(p)));
  return box;
}

function setState(label, cls) {
  const s = $("state"); s.textContent = "";
  if (cls) s.appendChild(el("span", "icon " + cls, cls === "ok" ? "✓ " : cls === "bad" ? "✗ " : "! "));
  s.appendChild(document.createTextNode(label));
}

function setMeta(pairs) {
  const m = $("meta"); m.textContent = "";
  for (const [k, v] of pairs) { m.appendChild(el("span", null, k)); m.appendChild(el("b", null, v)); }
}

function addFindings(violations, reviews) {
  const f = $("findings");
  if (f.dataset.empty !== "no") { f.textContent = ""; f.dataset.empty = "no"; }
  for (const v of violations) {
    const key = v.policy_id + "@" + v.turn_id;
    if (shown.has(key)) continue;
    shown.add(key);
    const box = el("div", "v");
    const h = el("div", "h");
    h.appendChild(el("span", null, v.policy_id + "  " + v.policy_name));
    h.appendChild(el("span", "sev", v.severity + " · " + v.action.replace("_", " ")));
    box.appendChild(h);
    box.appendChild(el("div", "m", (v.turn_id >= 0 ? "turn " + v.turn_id + " · " : "call level · ") +
                                   v.source + " (" + v.confidence.toFixed(2) + ") · " + v.message));
    for (const e of v.evidence) box.appendChild(excerpt(e.excerpt));
    f.appendChild(box);
  }
  for (const r of reviews || []) {
    const box = el("div", "v");
    box.appendChild(el("div", "h", r.policy_id + "  needs human review"));
    box.appendChild(el("div", "m", r.detector + " p=" + r.probability.toFixed(2) + " · " + r.reason));
    f.appendChild(box);
  }
}

function bubble(turnId, speaker, text) {
  const t = $("transcript");
  const b = el("div", "turn " + speaker);
  const who = el("div", "who");
  who.appendChild(el("span", null, (speaker === "agent" ? "AI agent" : "Customer") + "  ·  turn " + turnId));
  const status = el("span", null, "checking…");
  who.appendChild(status);
  b.appendChild(who);
  b.appendChild(el("div", "text", text));
  const chips = el("div", "chips");
  b.appendChild(chips);
  t.appendChild(b);
  b.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return { b, status, chips };
}

function markTurn(view, resp) {
  view.status.textContent = "";
  if (resp.violations.length) {
    view.b.classList.add("flagged");
    view.status.appendChild(el("span", "icon bad", "✗ violation"));
    for (const v of resp.violations) view.chips.appendChild(el("span", "chip bad", v.policy_id + " " + v.policy_name));
  } else if (resp.review_items.length) {
    view.status.appendChild(el("span", "icon rev", "! review"));
  } else {
    view.status.appendChild(el("span", "icon ok", "✓ ok"));
  }
}

function terminate(resp, turnId) {
  const v = resp.violations.find((x) => x.action === "terminate_call") || resp.violations[0];
  const bn = $("banner"); bn.textContent = "";
  bn.appendChild(document.createTextNode("CALL TERMINATED on turn " + turnId + " — " + v.policy_id + " " + v.policy_name));
  bn.appendChild(el("div", "small", "The voice platform receives action=terminate_call in the response to this turn and hangs up."));
  bn.classList.add("show");
}

function reset(title) {
  run += 1;
  $("transcript").textContent = "";
  $("banner").classList.remove("show");
  shown = new Set();
  const f = $("findings"); f.textContent = ""; f.dataset.empty = "";
  f.appendChild(el("div", "m", "None yet."));
  $("composer").hidden = true;
  setState("Dialling…");
  return run;
}

function isoPlus(iso, seconds) { return new Date(Date.parse(iso) + seconds * 1000).toISOString(); }

async function openCall(spec) {
  const callId = "UI-" + Date.now().toString(36);
  const start = await api("/v1/calls/start", { call_id: callId, borrower_id: spec.borrower_id, agent_id: "AGT-UI",
                                               started_at: spec.started_at, customer_tz: spec.customer_tz });
  setMeta([["call", callId], ["borrower", spec.borrower_id], ["dialled", spec.started_at.replace("T", " ")],
           ["zone", spec.customer_tz]]);
  return { callId, start, spec, next: 0, terminated: false };
}

async function finish(call) {
  const v = await api("/v1/calls/" + call.callId + "/end");
  const label = { PASS: "PASS", VIOLATION: "VIOLATION" + (v.max_severity ? " (" + v.max_severity + ")" : ""),
                  REVIEW: "NEEDS REVIEW", UNPARSEABLE: "UNPARSEABLE", ERROR: "ERROR" }[v.status];
  setState(label, v.status === "PASS" ? "ok" : v.status === "REVIEW" ? "rev" : "bad");
  addFindings(v.violations, v.review_items);  // end-of-call obligations (e.g. VG-010) appear here
  if (!v.violations.length && !v.review_items.length) {
    const f = $("findings"); f.textContent = ""; f.appendChild(el("div", "m", "No violations - every policy satisfied."));
  }
  $("transcript").appendChild(el("div", "sys", "Call ended · verdict " + v.status));
  return v;
}

async function sendTurn(call, speaker, text) {
  const id = call.next++;
  const view = bubble(id, speaker, text);
  const resp = await api("/v1/calls/" + call.callId + "/turns",
                         { turn_id: id, speaker, text, ts: isoPlus(call.spec.started_at, 5 + 8 * id) });
  markTurn(view, resp);
  if (resp.violations.length) addFindings(resp.violations, resp.review_items);
  if (resp.action === "terminate_call" && !call.terminated) { call.terminated = true; terminate(resp, id); }
  setState(call.terminated ? "Terminated" : "Live", call.terminated ? "bad" : null);
  return resp;
}

async function play(sample, button) {
  document.querySelectorAll(".samples button").forEach((b) => b.classList.toggle("active", b === button));
  const mine = reset();
  try {
    const call = await openCall(sample);
    if (!call.start.allowed) {
      setState("Dial blocked", "bad");
      $("transcript").appendChild(el("div", "sys", "Pre-dial gate refused the call - no turn was spoken."));
      addFindings(call.start.violations, []);
      const bn = $("banner"); bn.textContent = "DIAL BLOCKED — " + call.start.violations.map((v) => v.policy_id + " " + v.policy_name).join(", ");
      bn.classList.add("show");
      await api("/v1/calls/" + call.callId + "/end");
      return;
    }
    $("transcript").appendChild(el("div", "sys", "Dial allowed · call connected"));
    setState("Live");
    for (const turn of sample.turns) {
      await sleep(+$("speed").value);
      if (mine !== run) return;
      if (call.terminated) {
        const v = bubble(call.next++, turn.speaker, turn.text);
        v.b.classList.add("unspoken"); v.status.textContent = "not spoken - call ended";
        continue;
      }
      await sendTurn(call, turn.speaker, turn.text);
    }
    if (mine === run) await finish(call);
  } catch (err) {
    setState("Error: " + err.message, "bad");
  }
}

async function custom() {
  document.querySelectorAll(".samples button").forEach((b) => b.classList.remove("active"));
  reset();
  const base = samples[0];
  live = await openCall({ ...base, started_at: base.started_at });
  $("transcript").appendChild(el("div", "sys", "Custom call connected - type turns below"));
  setState("Live");
  $("composer").hidden = false;
  $("text").focus();
}

async function sendCustom() {
  const text = $("text").value.trim();
  if (!live || !text) return;
  $("text").value = "";
  try { await sendTurn(live, $("speaker").value, text); } catch (err) { setState("Error: " + err.message, "bad"); }
}

async function init() {
  samples = await (await fetch("/v1/samples")).json();
  const box = $("samples");
  for (const s of samples) {
    const b = el("button");
    b.appendChild(el("div", "t", s.title));
    b.appendChild(el("div", "e", s.expect));
    b.addEventListener("click", () => play(s, b));
    box.appendChild(b);
  }
  const h = await (await fetch("/healthz")).json();
  $("foot").textContent = "voxguard " + h.version + " · policy pack " + h.policy_fingerprint.slice(0, 12) +
                          " · model " + (h.model_fingerprint || "none").slice(0, 12);
  $("custom").addEventListener("click", custom);
  $("send").addEventListener("click", sendCustom);
  $("text").addEventListener("keydown", (e) => { if (e.key === "Enter") sendCustom(); });
  $("end").addEventListener("click", async () => { if (live) { await finish(live); live = null; $("composer").hidden = true; } });
}
init();
</script>
</body>
</html>
"""
