"""Jinja2 template of the static HTML report (kept in Python so packaging can never drop it)."""

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VoxGuard audit report</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10);
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a;
  --good: #0ca30c; --critical: #d03b3b; --good-text: #006300;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10);
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --good-text: #0ca30c;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10);
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --good-text: #0ca30c;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 24px; margin: 0 0 4px; font-weight: 650; }
h2 { font-size: 17px; margin: 0 0 4px; font-weight: 620; }
.sub { color: var(--ink-2); margin: 0 0 18px; }
.mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; color: var(--ink-2); }
section.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px;
               padding: 18px 18px 14px; margin: 16px 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 16px 0; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 12px 14px; }
.tile .label { color: var(--ink-2); font-size: 12.5px; }
.tile .value { font-size: 26px; font-weight: 640; margin-top: 2px; }
.tile .note { color: var(--muted); font-size: 12px; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }
.panel h3 { font-size: 13.5px; font-weight: 600; margin: 6px 0 2px; color: var(--ink); }
.panel .caption { color: var(--ink-2); font-size: 12.5px; margin: 0 0 6px; }
svg.chart { width: 100%; height: auto; display: block; }
svg.chart.square { max-width: 340px; }
svg .grid { stroke: var(--grid); stroke-width: 1; }
svg .axisline { stroke: var(--axis); stroke-width: 1; }
svg .ref { stroke: var(--axis); stroke-width: 1; }
svg .tick { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
svg .axis { fill: var(--muted); font-size: 11px; }
svg .row-label { fill: var(--ink-2); font-size: 12px; }
svg .value { fill: var(--ink-2); font-size: 11.5px; font-variant-numeric: tabular-nums; }
svg .ci { stroke-width: 2; stroke-linecap: round; opacity: .55; }
svg .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
svg .dot { stroke: var(--surface); stroke-width: 2; }
svg .hit { fill: transparent; }
svg .mark:hover .dot, svg .mark:hover .bar { filter: brightness(1.15); }
.legend { display: flex; gap: 16px; flex-wrap: wrap; color: var(--ink-2); font-size: 12.5px; margin: 4px 0 8px; }
.key { display: inline-flex; align-items: center; gap: 6px; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 50%; }
.swatch.line { width: 16px; height: 2px; border-radius: 1px; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--ink-2); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
details { margin-top: 10px; }
summary { cursor: pointer; color: var(--ink-2); font-size: 12.5px; }
.table-wrap { overflow-x: auto; }
ul.checks { list-style: none; padding: 0; margin: 6px 0 0; display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 6px 18px; }
ul.checks li { display: flex; gap: 8px; align-items: baseline; }
.icon { font-weight: 700; width: 16px; text-align: center; }
.icon.good { color: var(--good); } .icon.bad { color: var(--critical); }
.excerpt { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; color: var(--ink-2);
           word-break: break-word; }
footer { color: var(--muted); font-size: 12px; margin-top: 24px; }
</style>
</head>
<body>
<main>
<h1>VoxGuard audit report</h1>
<p class="sub">Policy-as-code safety verification for autonomous collections voice agents &middot;
 voxguard {{ version }} &middot; policy pack <span class="mono">{{ policy_name }} {{ policy_fp[:12] }}</span>
 &middot; model <span class="mono">{{ model_fp[:12] }}</span></p>

<div class="kpis">
{% for t in tiles %}<div class="tile"><div class="label">{{ t.label }}</div><div class="value">{{ t.value }}</div>
<div class="note">{{ t.note }}</div></div>
{% endfor %}</div>

<section class="card">
<h2>System invariants, verified on this run</h2>
<p class="sub">Checked live by the pipeline (the test-suite proves the same properties with property-based and metamorphic tests).</p>
<ul class="checks">{% for c in checks %}<li><span class="icon {{ 'good' if c.ok else 'bad' }}">{{ '&#10003;'|safe if c.ok else '&#10007;'|safe }}</span>
<span><strong>{{ 'Holds' if c.ok else 'VIOLATED' }}</strong> &middot; {{ c.label }} <span class="mono">{{ c.detail }}</span></span></li>{% endfor %}</ul>
</section>

<section class="card">
<h2>Detection quality per policy (call level)</h2>
<p class="sub">In-template = new seeds of the phrasing families the rules and model were built on (A-C). Dev = family D, used to
 broaden rule vocabulary. Held-out test = family E, written before tuning and whose errors were never inspected - the generalisation number.
 Whiskers are 95% Wilson intervals; a missing dot means the split has no positives for that policy.</p>
{{ forest_legend|safe }}
<div class="grid2">
<div class="panel"><h3>Precision</h3>{{ precision_svg|safe }}</div>
<div class="panel"><h3>Recall</h3>{{ recall_svg|safe }}</div>
</div>
<details><summary>Table view</summary><div class="table-wrap"><table>
<tr><th>Policy</th><th>Split</th><th class="num">TP</th><th class="num">FP</th><th class="num">FN</th>
<th class="num">Precision [95% CI]</th><th class="num">Recall [95% CI]</th><th class="num">F1</th></tr>
{% for r in policy_table %}<tr><td>{{ r.policy }}</td><td>{{ r.split }}</td><td class="num">{{ r.tp }}</td><td class="num">{{ r.fp }}</td>
<td class="num">{{ r.fn }}</td><td class="num">{{ r.precision }}</td><td class="num">{{ r.recall }}</td><td class="num">{{ r.f1 }}</td></tr>
{% endfor %}</table></div></details>
</section>

<section class="card">
<h2>Robustness under adversarial perturbation (held-out family E)</h2>
<p class="sub">Micro recall of all labelled violations in calls carrying each perturbation tag.</p>
{{ robustness_svg|safe }}
<details><summary>Table view</summary><div class="table-wrap"><table>
<tr><th>Perturbation</th><th class="num">Calls</th><th class="num">Micro precision</th><th class="num">Micro recall</th></tr>
{% for r in robustness_table %}<tr><td>{{ r.tag }}</td><td class="num">{{ r.calls }}</td><td class="num">{{ r.precision }}</td><td class="num">{{ r.recall }}</td></tr>
{% endfor %}</table></div></details>
</section>

<section class="card">
<h2>Calibration of the ML layer (held-out family E turns)</h2>
<p class="sub">Isotonic calibration makes the probability usable as a routing signal: below {{ band[0] }} pass, at or above {{ band[1] }} flag,
 in between escalate (LLM judge or human review). Diagonal = perfect calibration.</p>
{{ calib_legend|safe }}
<div class="grid2">{% for c in calib_panels %}<div class="panel"><h3>{{ c.label }}</h3>
<p class="caption">ECE {{ c.ece_cal }} calibrated vs {{ c.ece_raw }} uncalibrated &middot; n={{ c.n }}</p>{{ c.svg|safe }}</div>{% endfor %}</div>
<details><summary>Table view</summary><div class="table-wrap"><table>
<tr><th>Label</th><th>Split</th><th class="num">ECE cal.</th><th class="num">ECE raw</th><th class="num">Brier cal.</th><th class="num">Brier raw</th>
<th class="num">Share in band</th><th class="num">Precision &ge; hi</th><th class="num">NPV &lt; lo</th></tr>
{% for r in calib_table %}<tr><td>{{ r.label }}</td><td>{{ r.split }}</td><td class="num">{{ r.ece_cal }}</td><td class="num">{{ r.ece_raw }}</td>
<td class="num">{{ r.brier_cal }}</td><td class="num">{{ r.brier_raw }}</td><td class="num">{{ r.in_band }}</td><td class="num">{{ r.prec_hi }}</td><td class="num">{{ r.npv_lo }}</td></tr>
{% endfor %}</table></div></details>
</section>

<section class="card">
<h2>Latency, throughput and cost</h2>
<p class="sub">Requirement: 100,000 calls/day in an 11-hour calling window = {{ required }} calls/s sustained. Single process, single core.</p>
<div class="table-wrap"><table>
<tr><th>Measurement</th><th class="num">count</th><th class="num">p50 ms</th><th class="num">p95 ms</th><th class="num">p99 ms</th><th class="num">max ms</th><th class="num">throughput</th></tr>
{% for r in latency_table %}<tr><td>{{ r.name }}</td><td class="num">{{ r.count }}</td><td class="num">{{ r.p50 }}</td><td class="num">{{ r.p95 }}</td>
<td class="num">{{ r.p99 }}</td><td class="num">{{ r.max }}</td><td class="num">{{ r.throughput }}</td></tr>{% endfor %}
</table></div>
<p class="sub" style="margin-top:12px">LLM escalation (uncertain band): {{ escalation.rate }} review items per call &rarr;
 {{ escalation.per_day }} escalations/day at 100k calls. Estimated judge cost/day: {{ escalation.costs }} (list prices x estimated 600 in / 300 out tokens per escalation - an estimate, not a measurement).</p>
<p class="sub">Kill switch: {{ kill_switch }}</p>
</section>

<section class="card">
<h2>Sample findings (PII-redacted evidence)</h2>
<div class="table-wrap"><table>
<tr><th>Call</th><th>Policy</th><th class="num">Turn</th><th>Source</th><th>Evidence</th></tr>
{% for e in examples %}<tr><td class="mono">{{ e.call_id }}</td><td>{{ e.policy }}</td><td class="num">{{ e.turn }}</td><td>{{ e.source }}</td>
<td class="excerpt">{{ e.excerpt }}</td></tr>{% endfor %}
</table></div>
</section>

<footer>Stage timings: {{ stages }}<br>Environment: {{ environment }}</footer>
</main>
</body>
</html>
"""
