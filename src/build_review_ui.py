"""
ssdp/src/build_review_ui.py — Stage 3: Build a self-contained HTML review interface.

Review approach
───────────────
The reviewer opens one HTML file in a browser (no server required).
For each (text, audio) pair the reviewer can:
  • Play the audio clip directly in the browser
  • See the Arabic text, domain, length class, duration, and auto-quality flags
  • Rate the sample: ✓ Accept / ✗ Reject / ? Skip
  • Add an optional free-text note

All decisions are stored in localStorage and can be exported as reviewed.jsonl
via the "Export" button.

This approach was chosen because:
  1. Zero infrastructure — works offline, no Flask/FastAPI needed.
  2. Audio files are referenced by path — works when the HTML and data/audio/
     directory are siblings (or the reviewer adjusts the base path in Settings).
  3. The export format (JSONL with accept/reject/skip) feeds directly into Stage 4.

Note: For large datasets (>500 samples) a served web app would be more practical.
The HTML approach is ideal for the ≤200-sample runs typical of this pipeline.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, read_jsonl, setup_logging, write_manifest


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SSDP Review Interface</title>
<style>
  :root {
    --bg: #0f1117; --card: #1a1d27; --border: #2d3148;
    --accent: #5b6bef; --accept: #22c55e; --reject: #ef4444; --skip: #f59e0b;
    --text: #e2e8f0; --muted: #94a3b8; --font: 'Segoe UI', system-ui, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: var(--font); min-height: 100vh; }
  header { background: var(--card); border-bottom: 1px solid var(--border); padding: 16px 24px;
           display: flex; align-items: center; justify-content: space-between; }
  header h1 { font-size: 1.1rem; font-weight: 600; letter-spacing: .5px; }
  .badge { background: var(--accent); color: #fff; border-radius: 6px; padding: 2px 10px;
           font-size: .78rem; font-weight: 600; }
  .progress-bar { background: var(--border); height: 4px; }
  .progress-fill { background: var(--accent); height: 4px; transition: width .3s; }
  .stats { display: flex; gap: 20px; padding: 12px 24px; background: var(--card);
           border-bottom: 1px solid var(--border); font-size: .82rem; flex-wrap: wrap; }
  .stat { display: flex; gap: 6px; align-items: center; }
  .dot { width: 8px; height: 8px; border-radius: 50%; }
  .dot-a { background: var(--accept); } .dot-r { background: var(--reject); }
  .dot-s { background: var(--skip); } .dot-p { background: var(--muted); }
  .container { max-width: 780px; margin: 0 auto; padding: 28px 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
          padding: 24px; margin-bottom: 20px; }
  .card-header { display: flex; justify-content: space-between; align-items: flex-start;
                 margin-bottom: 16px; gap: 12px; flex-wrap: wrap; }
  .sample-id { font-size: .75rem; color: var(--muted); font-family: monospace; }
  .tags { display: flex; gap: 6px; flex-wrap: wrap; }
  .tag { background: var(--border); border-radius: 4px; padding: 2px 8px;
         font-size: .72rem; color: var(--muted); }
  .flag-tag { background: #7c3aed22; color: #a78bfa; border: 1px solid #7c3aed44; }
  .arabic-text { font-size: 1.45rem; line-height: 1.7; text-align: right; direction: rtl;
                 margin: 16px 0; color: #f1f5f9; font-weight: 500; }
  audio { width: 100%; margin: 12px 0; accent-color: var(--accent); }
  .meta { display: flex; gap: 16px; font-size: .78rem; color: var(--muted);
          margin-bottom: 16px; flex-wrap: wrap; }
  .actions { display: flex; gap: 10px; flex-wrap: wrap; }
  .btn { border: none; border-radius: 8px; padding: 10px 20px; font-size: .88rem;
         font-weight: 600; cursor: pointer; transition: opacity .15s; }
  .btn:hover { opacity: .85; }
  .btn-accept { background: var(--accept); color: #fff; }
  .btn-reject { background: var(--reject); color: #fff; }
  .btn-skip   { background: var(--skip); color: #000; }
  .note-input { width: 100%; background: var(--bg); border: 1px solid var(--border);
                border-radius: 6px; color: var(--text); padding: 8px 12px; font-size: .85rem;
                margin-top: 10px; resize: vertical; font-family: var(--font); }
  .nav { display: flex; gap: 10px; justify-content: center; margin: 8px 0; }
  .nav-btn { background: var(--border); color: var(--text); border: none; border-radius: 8px;
             padding: 8px 18px; cursor: pointer; font-size: .85rem; }
  .nav-btn:hover { background: var(--accent); }
  .decision-badge { padding: 4px 12px; border-radius: 6px; font-size: .8rem; font-weight: 700; }
  .dec-accepted { background: var(--accept); color: #fff; }
  .dec-rejected { background: var(--reject); color: #fff; }
  .dec-skipped  { background: var(--skip); color: #000; }
  .export-bar { display: flex; gap: 10px; flex-wrap: wrap; padding: 16px 24px;
                background: var(--card); border-top: 1px solid var(--border);
                position: sticky; bottom: 0; }
  .export-btn { background: var(--accent); color: #fff; border: none; border-radius: 8px;
                padding: 10px 20px; font-size: .88rem; font-weight: 600; cursor: pointer; }
  .export-btn:hover { opacity: .85; }
  .base-input { background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
                color: var(--text); padding: 8px 12px; font-size: .85rem; flex: 1; min-width: 200px; }
  .empty-state { text-align: center; color: var(--muted); padding: 60px 20px; }
  .counter { font-size: .82rem; color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>🎙 SSDP Review Interface — Egyptian Arabic</h1>
  <span class="badge" id="progress-label">0 / 0</span>
</header>
<div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width:0%"></div></div>
<div class="stats">
  <div class="stat"><span class="dot dot-a"></span><span id="cnt-accepted">0 accepted</span></div>
  <div class="stat"><span class="dot dot-r"></span><span id="cnt-rejected">0 rejected</span></div>
  <div class="stat"><span class="dot dot-s"></span><span id="cnt-skipped">0 skipped</span></div>
  <div class="stat"><span class="dot dot-p"></span><span id="cnt-pending">0 pending</span></div>
</div>

<div class="container">
  <div id="sample-container"></div>
  <div class="nav">
    <button class="nav-btn" onclick="go(-1)">← Prev</button>
    <span class="counter" id="nav-counter"></span>
    <button class="nav-btn" onclick="go(1)">Next →</button>
  </div>
</div>

<div class="export-bar">
  <label style="font-size:.82rem;color:var(--muted);align-self:center">Audio base path:</label>
  <input class="base-input" id="base-path" placeholder="e.g. ../audio/ or /abs/path/to/audio/"
         value="../audio/">
  <button class="export-btn" onclick="exportData()">📥 Export reviewed.jsonl</button>
  <button class="export-btn" style="background:#374151" onclick="clearDecisions()">🗑 Reset</button>
</div>

<script>
const SAMPLES = __SAMPLES_JSON__;

let decisions = {};

// Load persisted decisions from localStorage
(function() {
  try {
    const stored = localStorage.getItem('ssdp_decisions');
    if (stored) decisions = JSON.parse(stored);
  } catch(e) {}
})();

let idx = 0;

function saveDecisions() {
  try { localStorage.setItem('ssdp_decisions', JSON.stringify(decisions)); } catch(e) {}
}

function decide(action) {
  const sample = SAMPLES[idx];
  const noteEl = document.getElementById('note-' + sample.id);
  decisions[sample.id] = {
    action,
    note: noteEl ? noteEl.value : '',
    decided_at: new Date().toISOString(),
  };
  saveDecisions();
  updateStats();
  renderSample();
  // Auto-advance on accept/reject
  if (action !== 'skipped') setTimeout(() => go(1), 400);
}

function go(delta) {
  idx = Math.max(0, Math.min(SAMPLES.length - 1, idx + delta));
  renderSample();
}

function updateStats() {
  let accepted = 0, rejected = 0, skipped = 0;
  for (const v of Object.values(decisions)) {
    if (v.action === 'accepted') accepted++;
    else if (v.action === 'rejected') rejected++;
    else if (v.action === 'skipped') skipped++;
  }
  const pending = SAMPLES.length - accepted - rejected - skipped;
  document.getElementById('cnt-accepted').textContent = accepted + ' accepted';
  document.getElementById('cnt-rejected').textContent = rejected + ' rejected';
  document.getElementById('cnt-skipped').textContent = skipped + ' skipped';
  document.getElementById('cnt-pending').textContent = pending + ' pending';
  const done = accepted + rejected + skipped;
  document.getElementById('progress-label').textContent = done + ' / ' + SAMPLES.length;
  document.getElementById('progress-fill').style.width = (done / SAMPLES.length * 100) + '%';
}

function renderSample() {
  if (!SAMPLES.length) {
    document.getElementById('sample-container').innerHTML =
      '<div class="empty-state">No samples loaded.</div>';
    return;
  }
  const s = SAMPLES[idx];
  const dec = decisions[s.id];
  const basePath = document.getElementById('base-path').value.trim();
  const audioSrc = basePath + s.id + '.wav';

  const flagHtml = (s.quality_flags || []).map(f =>
    `<span class="tag flag-tag">⚠ ${f}</span>`).join('');

  const decHtml = dec
    ? `<span class="decision-badge dec-${dec.action}">${dec.action.toUpperCase()}</span>`
    : '';

  document.getElementById('sample-container').innerHTML = `
  <div class="card">
    <div class="card-header">
      <div>
        <div class="sample-id">#${idx + 1} · ID: ${s.id}</div>
        <div class="tags" style="margin-top:6px">
          <span class="tag">${(s.domain||'').replace(/_/g,' ')}</span>
          <span class="tag">${s.length_class||''}</span>
          <span class="tag">${s.provider||''}</span>
          ${flagHtml}
        </div>
      </div>
      ${decHtml}
    </div>
    <div class="arabic-text">${s.text}</div>
    <audio controls src="${audioSrc}" id="audio-${s.id}"></audio>
    <div class="meta">
      <span>⏱ ${s.duration_seconds ? s.duration_seconds.toFixed(2) + 's' : 'unknown'}</span>
      <span>🕐 ${(s.synthesised_at||'').slice(0,19).replace('T',' ')}</span>
    </div>
    <div class="actions">
      <button class="btn btn-accept" onclick="decide('accepted')">✓ Accept</button>
      <button class="btn btn-reject" onclick="decide('rejected')">✗ Reject</button>
      <button class="btn btn-skip" onclick="decide('skipped')">? Skip</button>
    </div>
    <textarea class="note-input" id="note-${s.id}" rows="2"
      placeholder="Optional note (e.g. unnatural prosody, wrong dialect, clipping…)"
    >${dec ? dec.note : ''}</textarea>
  </div>`;

  document.getElementById('nav-counter').textContent = `${idx + 1} of ${SAMPLES.length}`;
  updateStats();
}

function exportData() {
  const lines = SAMPLES.map(s => {
    const dec = decisions[s.id] || { action: 'pending', note: '', decided_at: null };
    return JSON.stringify({
      id: s.id,
      text: s.text,
      domain: s.domain,
      length_class: s.length_class,
      audio_path: s.audio_path,
      duration_seconds: s.duration_seconds,
      quality_flags: s.quality_flags || [],
      provider: s.provider,
      decision: dec.action,
      note: dec.note || '',
      decided_at: dec.decided_at,
    });
  });
  const blob = new Blob([lines.join('\n')], { type: 'application/x-ndjson' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a'); a.href = url; a.download = 'reviewed.jsonl';
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function clearDecisions() {
  if (!confirm('Reset all decisions? This cannot be undone.')) return;
  decisions = {};
  saveDecisions();
  updateStats();
  renderSample();
}

// Keyboard shortcuts
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'ArrowRight' || e.key === 'j') go(1);
  if (e.key === 'ArrowLeft'  || e.key === 'k') go(-1);
  if (e.key === 'a') decide('accepted');
  if (e.key === 'r') decide('rejected');
  if (e.key === 's') decide('skipped');
  if (e.key === ' ') { e.preventDefault(); document.querySelector('audio')?.play(); }
});

renderSample();
updateStats();
</script>
</body>
</html>
"""


def run(cfg_path: str = "config/pipeline.yaml", dry_run: bool = False):
    cfg = load_config(cfg_path)
    rcfg = cfg["review"]
    log = setup_logging(cfg["logging"]["log_file"], cfg["logging"]["level"])
    log.info("=== Stage 3: Build Review UI ===")

    manifest_path = cfg["tts"]["manifest_file"]
    if not Path(manifest_path).exists():
        log.error(f"Audio manifest not found: {manifest_path}. Run Stage 2 first.")
        sys.exit(1)

    import json as _json
    with open(manifest_path, encoding="utf-8") as f:
        records = _json.load(f)["records"]

    log.info(f"Loaded {len(records)} audio records")

    # Embed samples as JSON into the HTML
    samples_json = json.dumps(records, ensure_ascii=False, indent=2)
    html = HTML_TEMPLATE.replace("__SAMPLES_JSON__", samples_json)

    ui_output = rcfg["ui_output"]
    Path(ui_output).parent.mkdir(parents=True, exist_ok=True)
    with open(ui_output, "w", encoding="utf-8") as f:
        f.write(html)

    log.info(f"Review UI written to: {ui_output}")
    log.info("Open it in a browser. Use ← → arrow keys or A/R/S to review.")
    log.info("Click 'Export reviewed.jsonl' when done — save it to data/reviewed/reviewed.jsonl")
    return ui_output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SSDP Stage 3: Build Review UI")
    parser.add_argument("--config", default="config/pipeline.yaml")
    args = parser.parse_args()
    run(args.config)
