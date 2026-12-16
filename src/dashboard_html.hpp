#pragma once

namespace ink {

inline constexpr const char* kDashboardHtml = R"WG_DASH(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Warpgrid — Inference Observability</title>
<style>
:root{
  --bg:#f4f7f9;
  --surface:#ffffff;
  --surface-alt:#f8fafb;
  --border:#e4e9ee;
  --text:#0f172a;
  --muted:#64748b;
  --accent:#10b981;
  --accent-deep:#0d9488;
  --accent-soft:#e6f7f1;
  --warn:#f59e0b;
  --warn-soft:#fef3c7;
  --danger:#ef4444;
  --danger-soft:#fee2e2;
  --radius:12px;
  --shadow:0 1px 2px rgba(15,23,42,.04),0 4px 12px rgba(15,23,42,.03);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100%;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif;font-size:14px;line-height:1.45;-webkit-font-smoothing:antialiased}
.app{display:grid;grid-template-columns:220px 1fr;min-height:100vh}
.sidebar{background:var(--surface);border-right:1px solid var(--border);padding:20px 14px;display:flex;flex-direction:column;gap:18px;position:sticky;top:0;height:100vh}
.brand{display:flex;align-items:center;gap:10px;padding:4px 8px;font-weight:700;font-size:17px;letter-spacing:-.02em;color:var(--text)}
.brand svg{width:28px;height:28px;flex-shrink:0}
.nav{display:flex;flex-direction:column;gap:4px}
.nav button{display:flex;align-items:center;gap:10px;width:100%;border:0;background:transparent;color:var(--muted);font:inherit;font-weight:500;padding:10px 12px;border-radius:10px;cursor:pointer;text-align:left;transition:background .12s,color .12s}
.nav button:hover{background:var(--surface-alt);color:var(--text)}
.nav button.active{background:var(--accent-soft);color:var(--accent-deep);font-weight:600}
.nav svg{width:17px;height:17px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex-shrink:0}
.sidebar-foot{margin-top:auto;padding:10px 10px 0;border-top:1px solid var(--border);font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:4px}
.main{padding:24px 28px;max-width:1360px;width:100%;margin:0 auto;display:flex;flex-direction:column;gap:20px;min-width:0}
.topbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}
.title-row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.title-row h1{margin:0;font-size:21px;font-weight:700;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;font-size:12px;font-weight:600;background:var(--accent-soft);color:var(--accent-deep)}
.pill.warn{background:var(--warn-soft);color:#b45309}
.pill.err{background:var(--danger-soft);color:#b91c1c}
.pill.ver{background:#0f172a;color:#f8fafc;border:1px solid #0f172a;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.01em}
.pill.neutral{background:var(--surface-alt);color:var(--muted);border:1px solid var(--border)}
.pill.split-moe{background:#ede9fe;color:#5b21b6;border:1px solid #ddd6fe}
.pill.split-dense{background:#e0f2fe;color:#0369a1;border:1px solid #bae6fd}
.pill.model{background:var(--surface);color:var(--text);border:1px solid var(--border);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;max-width:480px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block}
.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
select,input[type=text],input[type=password],input[type=search]{background:var(--surface);border:1px solid var(--border);border-radius:9px;padding:7px 11px;font:inherit;font-size:13px;color:var(--text);outline:none}
select{appearance:none;-webkit-appearance:none;padding:7px 32px 7px 12px;cursor:pointer;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 11px center;background-size:12px 12px}
select:focus,input:focus{border-color:var(--accent)}
.btn{background:var(--surface);border:1px solid var(--border);border-radius:9px;padding:7px 12px;font:inherit;font-size:13px;font-weight:500;color:var(--text);cursor:pointer}
.btn:hover{background:var(--surface-alt)}
.btn.primary{background:var(--accent-deep);border-color:var(--accent-deep);color:#fff}
.btn.primary:hover{background:#0f766e}
.btn.danger{color:#b91c1c;border-color:#fecaca}
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px;box-shadow:var(--shadow);min-width:0}
.kpi-label{font-size:12.5px;font-weight:500;color:var(--muted);margin-bottom:8px}
.kpi-row{display:flex;align-items:flex-end;justify-content:space-between;gap:10px}
.kpi-val{font-size:26px;font-weight:700;letter-spacing:-.03em;font-variant-numeric:tabular-nums;line-height:1.1}
.kpi-unit{font-size:14px;font-weight:500;color:var(--muted);margin-left:4px}
.kpi-sub{margin-top:8px;font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px}
.kpi-sub.up{color:var(--accent-deep);font-weight:600}
.spark{width:76px;height:28px;flex-shrink:0}
.bar-track{height:7px;border-radius:999px;background:#e8eef3;overflow:hidden;margin-top:12px}
.bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent-deep),var(--accent));transition:width .35s ease}
.section-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;flex-wrap:wrap}
.section-head h2{margin:0;font-size:15px;font-weight:600}
.chart-wrap{position:relative;width:100%;height:230px}
.chart-wrap svg{width:100%;height:100%;display:block}
.tooltip{position:absolute;pointer-events:none;background:#0f172a;color:#fff;padding:6px 10px;border-radius:8px;font-size:12px;font-variant-numeric:tabular-nums;white-space:nowrap;opacity:0;transform:translate(-50%,-115%);transition:opacity .1s}
.table-wrapper{overflow:auto;max-inline-size:100%;max-block-size:min(460px,65vh);container-type:inline-size}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
thead th{position:sticky;top:0;z-index:2;background:var(--surface-alt);color:var(--muted);font-weight:600;text-align:left;padding:10px 12px;border-bottom:1px solid var(--border);white-space:nowrap}
tbody td,tbody th{padding:11px 12px;border-bottom:1px solid #f1f5f9;text-align:left;white-space:nowrap;font-weight:400}
tbody th{font-weight:600;color:var(--text)}
tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}
tbody tr:hover{background:#f8fbfa}
.status-tag{display:inline-flex;align-items:center;gap:6px;font-weight:600;font-size:12.5px}
.status-tag.ok{color:var(--accent-deep)}
.status-tag.idle{color:var(--muted)}
.status-tag.err{color:#b91c1c}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:12px}
.truncate{max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.view{display:none;flex-direction:column;gap:18px}
.view.active{display:flex}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.grid-2.single{grid-template-columns:1fr}
.stat-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.stat-item{background:var(--surface-alt);border:1px solid var(--border);border-radius:10px;padding:12px}
.stat-item .k{font-size:12px;color:var(--muted)}
.stat-item .v{font-size:18px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
.stat-item .v.sm{font-size:14px;overflow-wrap:anywhere}
.metrics-pre{margin:0;background:#0f172a;color:#e2e8f0;padding:14px;border-radius:10px;max-height:540px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;line-height:1.5;white-space:pre}
.form-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.banner{padding:10px 14px;border-radius:10px;background:var(--warn-soft);color:#92400e;font-size:13px;display:none}
.banner.show{display:block}
.banner.ok{background:var(--accent-soft);color:var(--accent-deep)}
.banner.err{background:var(--danger-soft);color:#b91c1c}
.pill.model{cursor:pointer}
.pill.model:hover{border-color:var(--accent)}
.seg-ctrl{display:inline-flex;background:var(--surface-alt);border:1px solid var(--border);border-radius:10px;padding:3px;gap:3px}
.seg-ctrl button{border:0;background:transparent;color:var(--muted);font:inherit;font-size:13px;font-weight:600;padding:6px 14px;border-radius:8px;cursor:pointer;transition:background .12s,color .12s}
.seg-ctrl button.active{background:var(--surface);color:var(--accent-deep);box-shadow:0 1px 2px rgba(15,23,42,.08)}
.model-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:10px}
.model-card{background:var(--surface-alt);border:1.5px solid var(--border);border-radius:10px;padding:12px 14px;cursor:pointer;display:flex;flex-direction:column;gap:6px;transition:border-color .12s,background .12s}
.model-card:hover{border-color:#94a3b8;background:var(--surface)}
.model-card.selected{border-color:var(--accent-deep);background:var(--accent-soft)}
.model-card .mc-title{font-weight:600;font-size:13.5px;color:var(--text);word-break:break-word}
.model-card .mc-meta{display:flex;flex-wrap:wrap;gap:5px;align-items:center;font-size:11.5px;color:var(--muted)}
.tag{display:inline-flex;align-items:center;padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.tag.acc{background:var(--accent-soft);border-color:#a7f3d0;color:var(--accent-deep)}
.tag.warn{background:var(--warn-soft);border-color:#fde68a;color:#b45309}
.preset-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:12px}
.preset-btn{background:var(--surface-alt);border:1px solid var(--border);border-radius:8px;padding:5px 10px;font:inherit;font-size:12px;font-weight:600;color:var(--text);cursor:pointer}
.preset-btn:hover{border-color:var(--accent-deep);color:var(--accent-deep);background:var(--accent-soft)}
.param-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.field{display:flex;flex-direction:column;gap:4px}
.field label{font-size:12px;font-weight:600;color:var(--text);display:flex;align-items:center;justify-content:space-between;gap:6px}
.field .hint{font-size:11px;color:var(--muted);font-weight:400}
.field input[type=number],.field input[type=text],.field select,.field textarea{width:100%;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font:inherit;font-size:13px;color:var(--text);outline:none}
.field textarea{resize:vertical;min-height:74px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.field input:focus,.field select:focus,.field textarea:focus{border-color:var(--accent)}
.check-row{display:flex;align-items:center;gap:8px;padding:8px 10px;background:var(--surface-alt);border:1px solid var(--border);border-radius:8px;font-size:12.5px;font-weight:500;cursor:pointer}
.check-row input[type=checkbox]{width:15px;height:15px;accent-color:var(--accent-deep);cursor:pointer}
.quick-pills{display:flex;flex-wrap:wrap;gap:4px;margin-top:2px}
.qpill{border:1px solid var(--border);background:var(--surface-alt);color:var(--muted);border-radius:6px;padding:2px 7px;font-size:11px;font-weight:600;cursor:pointer}
.qpill:hover,.qpill.active{border-color:var(--accent-deep);color:var(--accent-deep);background:var(--accent-soft)}
.cli-box{background:#0f172a;color:#e2e8f0;padding:12px 14px;border-radius:10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.5;overflow-x:auto;white-space:pre-wrap;word-break:break-all;margin:0}
.delta-good{color:var(--accent-deep);font-weight:700}
.delta-bad{color:#b91c1c;font-weight:700}
.lab-out{background:var(--surface-alt);border:1px solid var(--border);border-radius:10px;padding:12px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.5;max-height:210px;overflow:auto;white-space:pre-wrap;word-break:break-word;margin:0}
@media (max-width: 980px){.param-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width: 640px){.param-grid{grid-template-columns:1fr}}
@container (max-width: 560px){
  table{font-size:12px}
  thead th,tbody td,tbody th{padding:8px 8px}
}
@media (max-width: 980px){
  .app{grid-template-columns:1fr}
  .sidebar{position:static;height:auto;flex-direction:row;align-items:center;overflow-x:auto;padding:12px 14px}
  .nav{flex-direction:row}
  .sidebar-foot{display:none}
  .kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .grid-2{grid-template-columns:1fr}
}
@media (max-width: 560px){
  .main{padding:16px}
  .kpi-grid{grid-template-columns:1fr}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" aria-label="Primary navigation">
    <div class="brand">
      <svg viewBox="0 0 32 32" aria-hidden="true">
        <rect x="2" y="2" width="28" height="28" rx="8" fill="#e6f7f1"/>
        <path d="M9 10h14M9 16h14M9 22h14M10 9v14M16 9v14M22 9v14" stroke="#0d9488" stroke-width="1.6" stroke-linecap="round" opacity=".55"/>
        <circle cx="10" cy="10" r="2.2" fill="#10b981"/>
        <circle cx="16" cy="16" r="2.5" fill="#0d9488"/>
        <circle cx="22" cy="10" r="2.2" fill="#10b981"/>
        <circle cx="10" cy="22" r="2.2" fill="#10b981"/>
        <circle cx="22" cy="22" r="2.2" fill="#10b981"/>
      </svg>
      <span>Warpgrid</span>
    </div>
    <nav class="nav" id="nav">
      <button type="button" data-view="overview" class="active"><svg viewBox="0 0 24 24"><path d="M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/></svg>Overview</button>
      <button type="button" data-view="control"><svg viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="11" cy="18" r="2"/></svg>Models &amp; Expert</button>
      <button type="button" data-view="workers"><svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="6" rx="2"/><rect x="3" y="14" width="18" height="6" rx="2"/><path d="M7 7h.01M7 17h.01"/></svg>Workers</button>
      <button type="button" data-view="routers"><svg viewBox="0 0 24 24"><path d="M4 7h12m0 0-3-3m3 3-3 3M20 17H8m0 0 3-3m-3 3 3 3"/></svg>Routers</button>
      <button type="button" data-view="logs"><svg viewBox="0 0 24 24"><path d="M7 4h10l3 3v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"/><path d="M9 11h6M9 15h6"/></svg>Logs</button>
      <button type="button" data-view="metrics"><svg viewBox="0 0 24 24"><path d="M4 19h16M6 16l4-5 4 3 4-7"/></svg>Metrics</button>
      <button type="button" data-view="settings"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>Settings</button>
    </nav>
    <div class="sidebar-foot">
      <div id="foot-version">Version: —</div>
      <div id="foot-uptime">Uptime: —</div>
      <div id="foot-poll">Polling: 1.0s</div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="title-row">
        <h1>Inference Observability</h1>
        <span class="pill ver" id="version-pill" style="display:none"></span>
        <span class="pill model" id="model-pill" style="display:none"></span>
        <span class="pill" id="vision-pill" style="display:none">VISION</span>
        <span class="pill" id="cluster-pill"><span class="dot"></span><span id="cluster-pill-text">Connecting…</span></span>
      </div>
      <div class="controls">
        <select id="node-select" aria-label="Select cluster or node"></select>
        <button type="button" class="btn" id="pause-btn">Pause</button>
      </div>
    </header>

    <div class="banner" id="auth-banner"></div>

    <section class="view active" id="view-overview">
      <div class="kpi-grid">
        <div class="card">
          <div class="kpi-label">Throughput</div>
          <div class="kpi-row">
            <div><span class="kpi-val" id="kpi-tps">0</span><span class="kpi-unit">tok/s</span></div>
            <svg class="spark" id="kpi-spark" viewBox="0 0 76 28" aria-hidden="true"></svg>
          </div>
          <div class="kpi-sub up" id="kpi-tps-sub">Avg decode: —</div>
        </div>
        <div class="card">
          <div class="kpi-label">TTFT (Time to First Token)</div>
          <div class="kpi-row">
            <div><span class="kpi-val" id="kpi-ttft">0</span><span class="kpi-unit">ms</span></div>
          </div>
          <div class="kpi-sub" id="kpi-ttft-sub">Avg across completed requests</div>
        </div>
        <div class="card">
          <div class="kpi-label">KV Cache Utilization</div>
          <div class="kpi-row">
            <div><span class="kpi-val" id="kpi-kv">0.0%</span></div>
          </div>
          <div class="bar-track"><div class="bar-fill" id="kpi-kv-bar" style="width:0%"></div></div>
          <div class="kpi-sub" id="kpi-kv-sub">Prefix cache hit: —</div>
        </div>
        <div class="card">
          <div class="kpi-label">Active Batch Queue</div>
          <div class="kpi-row">
            <div><span class="kpi-val" id="kpi-queue">0</span><span class="kpi-unit" id="kpi-queue-cap">/ 0</span></div>
          </div>
          <div class="kpi-sub" id="kpi-queue-sub"><span class="dot"></span><span>Idle</span></div>
        </div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2 id="chart-title">Throughput (Last 30m)</h2>
          <div class="controls">
            <span class="mono" id="chart-peak" style="color:var(--muted)">Peak: 0.0 tok/s</span>
            <select id="window-select" aria-label="Throughput time window">
              <option value="1">1m</option>
              <option value="5">5m</option>
              <option value="15">15m</option>
              <option value="30" selected>30m</option>
              <option value="60">1h</option>
            </select>
          </div>
        </div>
        <div class="chart-wrap" id="chart-wrap">
          <svg id="area-chart" viewBox="0 0 900 220" preserveAspectRatio="none" role="img" aria-label="Throughput over the last 30 minutes"></svg>
          <div class="tooltip" id="chart-tip"></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card" id="overview-spec-card">
          <div class="section-head">
            <h2>Speculative Decoding</h2>
            <span class="pill neutral" id="dflash2-badge">DFlash 2 —</span>
          </div>
          <div class="stat-list" id="overview-spec-stats"></div>
        </div>
        <div class="card" id="overview-tokens-card">
          <div class="section-head">
            <h2>Tokens &amp; Prefix Cache</h2>
            <span class="pill" id="cache-hit-badge">Hit —</span>
          </div>
          <div class="stat-list" id="overview-tokens-stats"></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card" id="compression-card">
          <div class="section-head">
            <h2>Compression &amp; Memory Efficiency</h2>
            <span class="pill" id="kv-format-badge">KV —</span>
          </div>
          <div class="stat-list" id="compression-stats"></div>
          <div id="gpu-vram-wrap" style="display:none">
            <div class="kpi-sub" id="gpu-vram-label">GPU VRAM: —</div>
            <div class="bar-track"><div class="bar-fill" id="gpu-vram-bar" style="width:0%"></div></div>
          </div>
          <div id="gpu-gtt-wrap" style="display:none">
            <div class="kpi-sub" id="gpu-gtt-label">GPU GTT (UMA): —</div>
            <div class="bar-track"><div class="bar-fill" id="gpu-gtt-bar" style="width:0%"></div></div>
          </div>
          <div class="kpi-sub" id="host-mem-label">Host RAM available: —</div>
          <div class="bar-track"><div class="bar-fill" id="host-mem-bar" style="width:0%"></div></div>
        </div>
        <div class="card" id="hardware-card">
          <div class="section-head">
            <h2>Hardware &amp; Startup Calibration</h2>
            <span class="mono" id="hardware-node" style="color:var(--muted)">—</span>
          </div>
          <div class="stat-list" id="hardware-stats"></div>
        </div>
      </div>

      <div class="grid-2" id="tiering-storage-grid" style="display:none">
        <div class="card" id="cold-moe-card" style="display:none">
          <div class="section-head">
            <h2>Cold-MoE Expert Tiering</h2>
            <span class="pill neutral" id="cold-moe-badge">—</span>
          </div>
          <div class="stat-list" id="cold-moe-stats"></div>
        </div>
        <div class="card" id="cache-storage-card" style="display:none">
          <div class="section-head">
            <h2>Cache Storage (.wgrc / .wgcm)</h2>
            <span class="pill neutral" id="cache-storage-badge">—</span>
          </div>
          <div class="stat-list" id="cache-storage-stats"></div>
        </div>
      </div>

      <div class="card" id="warplink-transport-section" style="display:none">
        <div class="section-head">
          <h2>WarpLink Transport</h2>
          <span class="pill" id="warplink-transport-badge">Active</span>
        </div>
        <div class="stat-list" id="warplink-transport-stats"></div>
      </div>

      <div class="card" id="expert-pool-section" style="display:none">
        <div class="section-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>Expert Pool Cluster</h2>
            <span class="pill split-moe" id="expert-pool-split-badge">MoE Split</span>
          </div>
          <span class="pill" id="expert-pool-peers-badge">0/0 Online</span>
        </div>
        <div class="stat-list" id="expert-pool-totals-stats"></div>
        <div id="expert-pool-vram-wrap" style="margin-top:12px">
          <div class="kpi-sub" id="expert-pool-vram-label">Cluster GPU VRAM / GTT: —</div>
          <div class="bar-track"><div class="bar-fill" id="expert-pool-vram-bar" style="width:0%"></div></div>
        </div>
        <div tabindex="0" role="region" aria-label="Expert Pool Nodes" class="table-wrapper" style="margin-top:14px">
          <table>
            <thead>
              <tr>
                <th>Node / Role</th>
                <th>Backend</th>
                <th>Status</th>
                <th>Layers</th>
                <th>GPU VRAM / GTT</th>
                <th>Remote Hits</th>
                <th>Fallbacks</th>
                <th>Timeouts</th>
                <th>Wait EMA</th>
              </tr>
            </thead>
            <tbody id="expert-pool-nodes-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card" id="pipeline-parallel-section" style="display:none">
        <div class="section-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>Pipeline Parallel Cluster</h2>
            <span class="pill split-dense" id="pipeline-parallel-split-badge">Dense Split</span>
          </div>
          <span class="pill" id="pipeline-parallel-stages-badge">0/0 Ready</span>
        </div>
        <div class="stat-list" id="pipeline-parallel-totals-stats"></div>
        <div id="pipeline-parallel-vram-wrap" style="margin-top:12px">
          <div class="kpi-sub" id="pipeline-parallel-vram-label">Cluster GPU Memory: —</div>
          <div class="bar-track"><div class="bar-fill" id="pipeline-parallel-vram-bar" style="width:0%"></div></div>
        </div>
        <div tabindex="0" role="region" aria-label="Pipeline Parallel Stages" class="table-wrapper" style="margin-top:14px">
          <table>
            <thead>
              <tr>
                <th>Stage / Role</th>
                <th>Endpoint</th>
                <th>Backend</th>
                <th>Layers</th>
                <th>Status</th>
                <th>VRAM</th>
                <th>Handoffs</th>
                <th>TX / RX</th>
                <th>RTT EMA</th>
                <th>Fallbacks</th>
              </tr>
            </thead>
            <tbody id="pipeline-parallel-nodes-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2>GPU Worker Nodes</h2>
          <span style="font-size:12px;color:var(--muted)" id="nodes-count">1 node</span>
        </div>
        <div tabindex="0" role="region" aria-label="GPU Worker Nodes" class="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Version</th>
                <th>Model</th>
                <th>Backend</th>
                <th>Status</th>
                <th>KV Cache</th>
                <th>Slots</th>
                <th>Spec mean_a</th>
                <th>Throughput</th>
              </tr>
            </thead>
            <tbody id="nodes-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="view" id="view-control">
      <div class="banner" id="ctrl-banner"></div>

      <div class="card">
        <div class="section-head">
          <h2>Local Model Selector</h2>
          <div class="controls">
            <input type="search" id="ctrl-model-search" placeholder="Search model name, family, quant…">
            <select id="ctrl-format-filter" aria-label="Filter model format">
              <option value="all">All formats</option>
              <option value="safetensors">SafeTensors</option>
              <option value="gguf">GGUF</option>
            </select>
            <button type="button" class="btn" id="ctrl-refresh-btn">Rescan</button>
          </div>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:10px" id="ctrl-roots-info">Scanning local model roots…</div>
        <div class="model-grid" id="ctrl-model-grid"></div>
      </div>

      <div class="card">
        <div class="section-head">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
            <h2>Optimization &amp; Execution Mode</h2>
            <span class="pill neutral" id="ctrl-hw-pill">Hardware: —</span>
            <span class="pill" id="ctrl-lossy-pill" style="display:none"></span>
          </div>
          <div class="seg-ctrl" role="tablist" aria-label="Control mode">
            <button type="button" id="ctrl-mode-auto" class="active">Automatic (--auto)</button>
            <button type="button" id="ctrl-mode-expert">Expert Lab</button>
          </div>
        </div>

        <div id="ctrl-auto-panel">
          <div style="font-size:13px;color:var(--muted);margin-bottom:10px">
            Automatic mode uses WarpGrid's official hardware-aware optimizer (<span class="mono">--auto</span>) with zero silent precision downgrades on Qwen4/CUDA.
          </div>
          <div class="stat-list" id="ctrl-model-profile-stats" style="margin-bottom:12px"></div>
          <div class="table-wrapper" style="max-block-size:240px">
            <table>
              <thead><tr><th>Flag</th><th>Resolved Value</th><th>Rationale</th></tr></thead>
              <tbody id="ctrl-decisions-tbody"></tbody>
            </table>
          </div>
          <div id="ctrl-warnings-box" style="margin-top:10px"></div>
        </div>

        <div id="ctrl-expert-panel" style="display:none">
          <div class="preset-bar">
            <span style="font-size:12px;font-weight:600;color:var(--muted)">Presets:</span>
            <button type="button" class="preset-btn" data-preset="quality">Max Quality (Exact BF16)</button>
            <button type="button" class="preset-btn" data-preset="balanced">Balanced 64K (FP8 KV + HiCache)</button>
            <button type="button" class="preset-btn" data-preset="speed">Max Speed (Fast + Screen + N-gram)</button>
            <button type="button" class="preset-btn" data-preset="lowvram">Low-VRAM 6 GiB</button>
            <button type="button" class="preset-btn" data-preset="longctx">Long Context 131K</button>
            <button type="button" class="btn" id="ctrl-load-rec-btn" style="margin-left:auto;font-size:12px;padding:5px 10px">Load Recommended</button>
            <button type="button" class="btn" id="ctrl-load-cur-btn" style="font-size:12px;padding:5px 10px">Reset to Active</button>
          </div>

          <div style="display:flex;flex-direction:column;gap:14px">
            <div style="border-top:1px solid var(--border);padding-top:12px">
              <div style="font-size:13px;font-weight:700;margin-bottom:10px">1. Context, Batching &amp; 3-Tier HiCache</div>
              <div class="param-grid">
                <div class="field">
                  <label for="ex-max-seq">Context Window (--max-seq-len)<span class="hint">512–1M</span></label>
                  <input type="number" id="ex-max-seq" min="512" max="1048576" step="512" value="65536">
                  <div class="quick-pills" id="ex-seq-pills">
                    <button type="button" class="qpill" data-seq="8192">8K</button>
                    <button type="button" class="qpill" data-seq="16384">16K</button>
                    <button type="button" class="qpill" data-seq="32768">32K</button>
                    <button type="button" class="qpill" data-seq="65536">64K</button>
                    <button type="button" class="qpill" data-seq="131072">131K</button>
                  </div>
                </div>
                <div class="field">
                  <label for="ex-max-slots">Concurrent Slots (--max-slots)<span class="hint">1–64</span></label>
                  <input type="number" id="ex-max-slots" min="1" max="64" value="4">
                </div>
                <div class="field">
                  <label for="ex-max-chunk">Prefill Chunk (--max-chunk)<span class="hint">128–16384</span></label>
                  <input type="number" id="ex-max-chunk" min="128" max="16384" step="128" value="2048">
                </div>
                <div class="field">
                  <label for="ex-kv-dtype">KV Cache Precision<span class="hint">BF16 lossless / FP8 -49%</span></label>
                  <select id="ex-kv-dtype">
                    <option value="bf16">bf16 (Qwen4 CUDA lossless)</option>
                    <option value="fp8">fp8 (Qwen4 CUDA -49% KV VRAM)</option>
                    <option value="f16">f16 (GGUF lossless)</option>
                    <option value="q8">q8 (GGUF --kv-q8)</option>
                    <option value="q4">q4 (GGUF --kv-int4)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-hicache-ram">Tier-2 HiCache RAM GiB<span class="hint">-1=auto, 0=off</span></label>
                  <input type="number" id="ex-hicache-ram" min="-1" max="4096" step="0.5" value="-1">
                </div>
                <div class="field">
                  <label for="ex-ssd-dir">Tier-3 NVMe SSD Dir<span class="hint">allowed root</span></label>
                  <input type="text" id="ex-ssd-dir" placeholder="Empty = off (or startup / .warpgrid-ssd-cache)">
                </div>
                <div class="field">
                  <label for="ex-ssd-gb">Tier-3 SSD Quota GiB<span class="hint">0 = default</span></label>
                  <input type="number" id="ex-ssd-gb" min="0" max="65536" step="1" value="8">
                </div>
                <div class="field">
                  <label for="ex-vram-gb">VRAM Budget GiB<span class="hint">0 = auto</span></label>
                  <input type="number" id="ex-vram-gb" min="0" max="1024" step="0.25" value="0">
                </div>
                <div class="field">
                  <label for="ex-ram-gb">RAM Budget GiB<span class="hint">0 = auto</span></label>
                  <input type="number" id="ex-ram-gb" min="0" max="4096" step="1" value="0">
                </div>
              </div>
              <div class="form-row" style="margin-top:10px">
                <label class="check-row"><input type="checkbox" id="ex-low-mem"> Low-VRAM Mode (--low-mem)</label>
                <label class="check-row"><input type="checkbox" id="ex-no-vision"> Disable Vision (--no-vision, +VRAM pool)</label>
                <label class="check-row"><input type="checkbox" id="ex-prewarm-mmap"> OS Page Prewarm (--prewarm-mmap)</label>
              </div>
            </div>

            <div style="border-top:1px solid var(--border);padding-top:12px">
              <div style="font-size:13px;font-weight:700;margin-bottom:10px">2. Compute, Kernels &amp; Speculative Acceleration</div>
              <div class="param-grid">
                <div class="field">
                  <label for="ex-prefill-mode">Prefill Mode (--prefill-mode)</label>
                  <select id="ex-prefill-mode">
                    <option value="exact">exact (100% lossless)</option>
                    <option value="fast">fast (top-4 MoE prefill, exact decode)</option>
                    <option value="turbo">turbo (fast + scout chunk pruning)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-tc-dtype">Dense Tensor Core (--tc-dtype)</label>
                  <select id="ex-tc-dtype">
                    <option value="bf16">bf16 (default)</option>
                    <option value="fp16">fp16</option>
                    <option value="tf32">tf32</option>
                    <option value="off">off (exact SIMT)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-moe-tc-dtype">MoE Tensor Core (--moe-tc-dtype)</label>
                  <select id="ex-moe-tc-dtype">
                    <option value="fp16">fp16 (default)</option>
                    <option value="bf16">bf16</option>
                    <option value="off">off (exact SIMT)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-moe-tc-thresh">MoE TC Threshold (--moe-tc-thresh)</label>
                  <input type="number" id="ex-moe-tc-thresh" min="1" max="65536" value="8">
                </div>
                <div class="field">
                  <label for="ex-head-screen">Certified LM-Head Screen</label>
                  <select id="ex-head-screen">
                    <option value="off">off</option>
                    <option value="on">--head-screen (VRAM)</option>
                    <option value="offload">--head-screen-offload (Host RAM exact)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-head-bits">Screen Bitwidth (--head-screen-bits)</label>
                  <select id="ex-head-bits">
                    <option value="0">auto</option>
                    <option value="6">6 (Q6_G64)</option>
                    <option value="8">8 (Q8)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-draft-k">Speculative Draft K (--draft-k)<span class="hint">0 = auto</span></label>
                  <input type="number" id="ex-draft-k" min="0" max="16" value="0">
                </div>
                <div class="field">
                  <label for="ex-router-top-p">MoE Router Top-P<span class="hint">DeepSeek 0.01–1.0</span></label>
                  <input type="number" id="ex-router-top-p" min="0.01" max="1" step="0.01" value="1">
                </div>
                <div class="field">
                  <label for="ex-router-min-k">MoE Router Min-K<span class="hint">DeepSeek 0–64</span></label>
                  <input type="number" id="ex-router-min-k" min="0" max="64" value="0">
                </div>
                <div class="field">
                  <label for="ex-cpu-threads">CPU Prefill Threads<span class="hint">0 = auto</span></label>
                  <input type="number" id="ex-cpu-threads" min="0" max="512" value="0">
                </div>
                <div class="field">
                  <label for="ex-decode-threads">CPU Decode Threads<span class="hint">0 = auto</span></label>
                  <input type="number" id="ex-decode-threads" min="0" max="512" value="0">
                </div>
                <div class="field">
                  <label for="ex-cpu-isa">CPU ISA Override (--cpu-isa)</label>
                  <select id="ex-cpu-isa">
                    <option value="auto">auto</option>
                    <option value="avx2">avx2</option>
                    <option value="vnni">vnni</option>
                    <option value="avx512">avx512</option>
                    <option value="scalar">scalar</option>
                    <option value="sdot">sdot (ARM)</option>
                    <option value="i8mm">i8mm (ARM)</option>
                    <option value="sve2">sve2 (ARM)</option>
                    <option value="sme2">sme2 (ARM)</option>
                    <option value="rvv">rvv (RISC-V)</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-vk-dev">Vulkan Device (--vulkan-device)</label>
                  <input type="text" id="ex-vk-dev" placeholder="e.g. 0, rtx, intel, amd">
                </div>
                <div class="field">
                  <label for="ex-vk-devs">Vulkan Multi-GPU (--vulkan-devices)</label>
                  <input type="text" id="ex-vk-devs" placeholder="e.g. auto, all, 0,1">
                </div>
              </div>
              <div class="form-row" style="margin-top:10px">
                <label class="check-row"><input type="checkbox" id="ex-hybrid-cpu"> Hybrid AVX2 CPU-Miss MoE (--hybrid-cpu-miss)</label>
                <label class="check-row"><input type="checkbox" id="ex-spec-ngram"> Zero-VRAM N-gram Speculative (--spec-ngram)</label>
                <label class="check-row"><input type="checkbox" id="ex-fast-fp8"> Fast FP8/NVFP4 Quant (--fast-fp8)</label>
                <label class="check-row"><input type="checkbox" id="ex-cpu-pin" checked> Pin CPU Workers (--cpu-pin)</label>
                <label class="check-row"><input type="checkbox" id="ex-use-vulkan"> Enable Vulkan GGUF Offload (--vulkan)</label>
              </div>
            </div>

            <div style="border-top:1px solid var(--border);padding-top:12px">
              <div style="font-size:13px;font-weight:700;margin-bottom:10px">3. Sampling, Reasoning &amp; Loop Guard</div>
              <div class="param-grid">
                <div class="field">
                  <label for="ex-temp">Default Temperature<span class="hint">-1 = model default</span></label>
                  <input type="number" id="ex-temp" min="-1" max="5" step="0.05" value="-1">
                </div>
                <div class="field">
                  <label for="ex-top-p">Default Top-P<span class="hint">-1 = model default</span></label>
                  <input type="number" id="ex-top-p" min="-1" max="1" step="0.01" value="-1">
                </div>
                <div class="field">
                  <label for="ex-top-k">Default Top-K<span class="hint">0 = off</span></label>
                  <input type="number" id="ex-top-k" min="0" max="1000" value="0">
                </div>
                <div class="field">
                  <label for="ex-min-p">Default Min-P<span class="hint">0.0–1.0</span></label>
                  <input type="number" id="ex-min-p" min="0" max="1" step="0.01" value="0">
                </div>
                <div class="field">
                  <label for="ex-dry-mult">DRY Multiplier<span class="hint">0 = off</span></label>
                  <input type="number" id="ex-dry-mult" min="0" max="100" step="0.1" value="0">
                </div>
                <div class="field">
                  <label for="ex-dry-base">DRY Base<span class="hint">1.0–10.0</span></label>
                  <input type="number" id="ex-dry-base" min="1" max="10" step="0.05" value="1.75">
                </div>
                <div class="field">
                  <label for="ex-dry-len">DRY Allowed Len<span class="hint">1–64</span></label>
                  <input type="number" id="ex-dry-len" min="1" max="64" value="3">
                </div>
                <div class="field">
                  <label for="ex-dry-last">DRY Penalty Last N<span class="hint">0–8192</span></label>
                  <input type="number" id="ex-dry-last" min="0" max="8192" step="64" value="1024">
                </div>
                <div class="field">
                  <label for="ex-think-budget">Thinking Budget<span class="hint">0 = unlimited</span></label>
                  <input type="number" id="ex-think-budget" min="0" max="1048576" step="256" value="0">
                </div>
                <div class="field">
                  <label for="ex-reserve-ans">Reserve Answer Tokens<span class="hint">0–65536</span></label>
                  <input type="number" id="ex-reserve-ans" min="0" max="65536" step="64" value="0">
                </div>
                <div class="field">
                  <label for="ex-loop-action">Loop Action (--loop-action)</label>
                  <select id="ex-loop-action">
                    <option value="stop">stop</option>
                    <option value="compact-hint">compact-hint</option>
                    <option value="context-error">context-error</option>
                  </select>
                </div>
                <div class="field">
                  <label for="ex-loop-thresh">Loop Tool Threshold<span class="hint">2–64</span></label>
                  <input type="number" id="ex-loop-thresh" min="2" max="64" value="3">
                </div>
              </div>
              <div class="form-row" style="margin-top:10px">
                <label class="check-row"><input type="checkbox" id="ex-loop-stop" checked> Loop Guard Active (uncheck for --no-loop-stop)</label>
                <label class="check-row"><input type="checkbox" id="ex-loop-nudge"> Loop Nudge (--loop-nudge)</label>
              </div>
            </div>
          </div>
        </div>

        <div style="border-top:1px solid var(--border);margin-top:14px;padding-top:14px">
          <div class="section-head" style="margin-bottom:8px">
            <h2>Live Launch Command Preview</h2>
            <div class="controls">
              <button type="button" class="btn" id="ctrl-copy-cli-btn">Copy CLI</button>
              <button type="button" class="btn primary" id="ctrl-launch-btn">Apply &amp; Relaunch Server</button>
            </div>
          </div>
          <pre class="cli-box" id="ctrl-cli-preview">Select a model to preview launch command…</pre>
        </div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2>Expert Benchmark &amp; A/B Test Lab</h2>
          <div class="controls">
            <select id="lab-workload" aria-label="Benchmark workload">
              <option value="code">Code Generation (C++20 / algorithms)</option>
              <option value="reasoning">Analytical Reasoning</option>
              <option value="longprefill">Long Prefill (~3K tokens)</option>
              <option value="hicache">HiCache 2-Turn Repeat (Cold vs Warm)</option>
              <option value="custom">Custom Prompt</option>
            </select>
            <input type="number" id="lab-max-tokens" min="16" max="1024" value="128" style="width:92px" title="Max completion tokens">
            <input type="number" id="lab-temp" min="0" max="2" step="0.1" value="0" style="width:76px" title="Temperature">
            <button type="button" class="btn primary" id="lab-run-btn">Run Live Test</button>
            <button type="button" class="btn danger" id="lab-stop-btn" style="display:none">Stop</button>
          </div>
        </div>
        <div class="field" id="lab-custom-wrap" style="display:none;margin-bottom:10px">
          <label for="lab-custom-prompt">Custom Test Prompt</label>
          <textarea id="lab-custom-prompt" placeholder="Write any prompt to benchmark TTFT, prefill, decode tok/s, and output quality…"></textarea>
        </div>
        <div class="kpi-grid" style="margin-bottom:12px">
          <div class="stat-item"><div class="k">Live TTFT</div><div class="v" id="lab-kpi-ttft">—</div></div>
          <div class="stat-item"><div class="k">Live Decode</div><div class="v" id="lab-kpi-tps">—</div></div>
          <div class="stat-item"><div class="k">Prompt / Cached</div><div class="v" id="lab-kpi-cache">—</div></div>
          <div class="stat-item"><div class="k">Total Wall / Gen</div><div class="v" id="lab-kpi-wall">—</div></div>
        </div>
        <pre class="lab-out" id="lab-output">Click "Run Live Test" to benchmark the active model and compare A/B parameter changes below.</pre>

        <div class="section-head" style="margin-top:14px;margin-bottom:8px">
          <h2>A/B Experiment History</h2>
          <div class="controls">
            <button type="button" class="btn" id="lab-export-btn">Export JSON</button>
            <button type="button" class="btn danger" id="lab-clear-btn">Clear</button>
          </div>
        </div>
        <div tabindex="0" role="region" aria-label="A/B Experiment History" class="table-wrapper" style="max-block-size:260px">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Model &amp; Config Signature</th>
                <th>Workload</th>
                <th>TTFT (Δ vs Base)</th>
                <th>Decode tok/s (Δ vs Base)</th>
                <th>Cached / Prompt</th>
                <th>Wall</th>
                <th>Baseline</th>
              </tr>
            </thead>
            <tbody id="lab-history-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="view" id="view-workers">
      <div class="card">
        <div class="section-head">
          <h2>Active &amp; Idle KV Slots</h2>
          <span style="font-size:12px;color:var(--muted)" id="slots-summary">0 active</span>
        </div>
        <div tabindex="0" role="region" aria-label="KV Slots" class="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Slot</th>
                <th>Status</th>
                <th>Context Pos</th>
                <th>Cached</th>
                <th>Generated</th>
                <th>DFlash 2</th>
                <th>Temp</th>
                <th>Mode</th>
                <th>Tool Buf</th>
                <th>Recent Output</th>
              </tr>
            </thead>
            <tbody id="slots-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="view" id="view-routers">
      <div class="grid-2">
        <div class="card">
          <div class="section-head"><h2>Speculative Decoding (DFlash 2)</h2></div>
          <div class="stat-list" id="spec-stats"></div>
        </div>
        <div class="card">
          <div class="section-head"><h2>Requests &amp; Prefix Cache</h2></div>
          <div class="stat-list" id="req-stats"></div>
        </div>
      </div>
    </section>

    <section class="view" id="view-logs">
      <div class="card">
        <div class="section-head">
          <h2>Recent Completed Requests</h2>
          <input type="search" id="log-filter" placeholder="Filter by req_id, status, error…">
        </div>
        <div tabindex="0" role="region" aria-label="Recent Completed Requests" class="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Node</th>
                <th>Request ID</th>
                <th>Prompt (Cached)</th>
                <th>Generated</th>
                <th>TTFT</th>
                <th>Total</th>
                <th>Decode</th>
                <th>mean_a</th>
                <th>Finish</th>
              </tr>
            </thead>
            <tbody id="logs-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="view" id="view-metrics">
      <div class="card">
        <div class="section-head">
          <h2>Prometheus /metrics</h2>
          <div class="controls">
            <input type="search" id="metrics-filter" placeholder="Filter metric name…">
            <button type="button" class="btn" id="copy-metrics-btn">Copy</button>
          </div>
        </div>
        <pre class="metrics-pre" id="metrics-pre">Loading /metrics…</pre>
      </div>
    </section>

    <section class="view" id="view-settings">
      <div class="card">
        <div class="section-head"><h2>Cluster Nodes &amp; Polling</h2></div>
        <div class="form-row" style="margin-bottom:14px">
          <label for="poll-select" style="color:var(--muted);font-size:13px">Refresh interval:</label>
          <select id="poll-select">
            <option value="500">500 ms</option>
            <option value="1000" selected>1 s</option>
            <option value="2000">2 s</option>
            <option value="5000">5 s</option>
          </select>
          <button type="button" class="btn" id="export-btn">Export JSON Snapshot</button>
        </div>
        <form id="add-node-form" class="form-row" style="margin-bottom:16px">
          <input type="text" id="new-node-name" placeholder="Node name (e.g. MI350X-0)" required>
          <input type="text" id="new-node-url" placeholder="Base URL (e.g. http://192.168.1.10:8080)" required style="min-width:260px">
          <input type="password" id="new-node-key" placeholder="Bearer API key (optional)">
          <button type="submit" class="btn primary">Add Node</button>
        </form>
        <div tabindex="0" role="region" aria-label="Configured Nodes" class="table-wrapper">
          <table>
            <thead>
              <tr><th>Name</th><th>URL</th><th>Auth</th><th>Actions</th></tr>
            </thead>
            <tbody id="cfg-nodes-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>
</div>

<script>
(function(){
  const STORAGE_KEY = "warpgrid_obs_nodes_v1";
  const POLL_KEY = "warpgrid_obs_poll_ms_v1";
  const WIN_KEY = "warpgrid_obs_win_min_v1";
  let paused = false;
  let pollMs = 1000;
  let windowMin = 30;
  try { pollMs = parseInt(localStorage.getItem(POLL_KEY) || "1000", 10) || 1000; } catch(_){}
  try {
    const savedWin = parseInt(localStorage.getItem(WIN_KEY) || "30", 10);
    if ([1, 5, 15, 30, 60].includes(savedWin)) windowMin = savedWin;
  } catch(_){}
  let timer = null;
  let pollGen = 0;
  let selectedNodeId = "all";
  let lastSnapshots = {};
  let lastMetricsRaw = "";
  let lastMetricsError = "";
  let metricsReqSeq = 0;

  function loadNodes(){
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch(_){}
    return [{ id: "local", name: "Local Node", url: "", apiKey: "" }];
  }
  let nodes = loadNodes();
  function saveNodes(){
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(nodes)); } catch(_){}
  }

  function esc(s){
    return String(s == null ? "" : s)
      .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
      .replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  }
  function num(v){
    const n = Number(v);
    return Number.isFinite(n) ? n : 0;
  }
  function fmtNum(n, dec){
    const v = num(n);
    return v.toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec });
  }
  function fmtUptime(s){
    s = Math.max(0, Math.floor(s || 0));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    return h > 0 ? (h + "h " + m + "m") : (m > 0 ? (m + "m " + sec + "s") : (sec + "s"));
  }
  function fmtTime(tsMs){
    const d = new Date(tsMs);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function fmtBytes(bytes){
    const b = num(bytes);
    if (b <= 0) return "0 B";
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let v = b, u = 0;
    while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
    const dec = u === 0 ? 0 : (u <= 2 ? 1 : 2);
    return fmtNum(v, dec) + " " + units[u];
  }
  function fmtDurationMs(ms){
    const v = num(ms);
    if (v <= 0) return "—";
    return v >= 1000 ? (fmtNum(v / 1000, 2) + " s") : (fmtNum(v, 0) + " ms");
  }
  function modelDisplayName(d){
    const disp = (d && typeof d.model_display_name === "string") ? d.model_display_name.trim() : "";
    const base = (d && typeof d.model === "string") ? d.model.trim() : "";
    if (disp && base && disp !== base) {
      return disp.toLowerCase().includes(base.toLowerCase()) ? disp : (disp + " (" + base + ")");
    }
    return disp || base;
  }

  function rebuildNodeSelect(){
    const sel = document.getElementById("node-select");
    const prev = selectedNodeId;
    let opts = '<option value="all">Cluster (' + nodes.length + ' node' + (nodes.length === 1 ? '' : 's') + ')</option>';
    for (const n of nodes) {
      opts += '<option value="' + esc(n.id) + '">' + esc(n.name) + '</option>';
    }
    sel.innerHTML = opts;
    sel.value = nodes.some(n => n.id === prev) ? prev : "all";
    selectedNodeId = sel.value;
    renderCfgNodes();
  }

  function renderCfgNodes(){
    const tb = document.getElementById("cfg-nodes-tbody");
    tb.innerHTML = nodes.map(n =>
      '<tr><th>' + esc(n.name) + '</th>' +
      '<td class="mono">' + esc(n.url || window.location.origin) + '</td>' +
      '<td>' + (n.apiKey ? 'Bearer token set' : 'None') + '</td>' +
      '<td><button type="button" class="btn" data-edit-key="' + esc(n.id) + '">Set Key</button> ' +
      (n.id !== "local" ? '<button type="button" class="btn danger" data-del-node="' + esc(n.id) + '">Remove</button>' : '') +
      '</td></tr>'
    ).join("");
  }

  async function fetchNode(node){
    const base = (node.url || "").replace(/\/+$/,"");
    const headers = {};
    if (node.apiKey) headers["Authorization"] = "Bearer " + node.apiKey;
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), 3500);
    try {
      const resp = await fetch(base + "/status", { headers, signal: ctrl.signal });
      if (resp.status === 401) return { ok: false, authError: true, error: "401 Unauthorized" };
      if (!resp.ok) return { ok: false, error: "HTTP " + resp.status };
      const data = await resp.json();
      return { ok: true, data };
    } catch(e){
      return { ok: false, error: e && e.name === "AbortError" ? "Timeout" : "Offline" };
    } finally {
      clearTimeout(tid);
    }
  }

  async function fetchMetricsText(){
    const target = selectedNodeId === "all" ? nodes[0] : (nodes.find(n => n.id === selectedNodeId) || nodes[0]);
    const seq = ++metricsReqSeq;
    if (!target) {
      lastMetricsRaw = "";
      lastMetricsError = "No node configured.";
      renderMetricsText();
      return;
    }
    const base = (target.url || "").replace(/\/+$/,"");
    const headers = {};
    if (target.apiKey) headers["Authorization"] = "Bearer " + target.apiKey;
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), 3500);
    try {
      const resp = await fetch(base + "/metrics", { headers, signal: ctrl.signal });
      if (seq !== metricsReqSeq) return;
      if (resp.ok) {
        const txt = await resp.text();
        if (seq !== metricsReqSeq) return;
        lastMetricsRaw = txt;
        lastMetricsError = "";
      } else {
        lastMetricsRaw = "";
        lastMetricsError = "Failed to fetch /metrics from " + target.name + " (HTTP " + resp.status + ")";
      }
    } catch(e){
      if (seq !== metricsReqSeq) return;
      lastMetricsRaw = "";
      lastMetricsError = "Failed to fetch /metrics from " + target.name + " (" + (e && e.name === "AbortError" ? "Timeout" : "Offline") + ")";
    } finally {
      clearTimeout(tid);
    }
    renderMetricsText();
  }

  function renderMetricsText(){
    const q = (document.getElementById("metrics-filter").value || "").trim().toLowerCase();
    const pre = document.getElementById("metrics-pre");
    if (lastMetricsError) { pre.textContent = lastMetricsError; return; }
    if (!lastMetricsRaw) { pre.textContent = "No /metrics payload yet."; return; }
    if (!q) { pre.textContent = lastMetricsRaw; return; }
    const lines = lastMetricsRaw.split("\n").filter(l => l.toLowerCase().includes(q));
    pre.textContent = lines.length ? lines.join("\n") : "(no matching metrics)";
  }

  function renderSparkline(points){
    const svg = document.getElementById("kpi-spark");
    if (!points || points.length < 2) { svg.innerHTML = ""; return; }
    const vals = points.slice(-20).map(p => p.tok_per_sec || 0);
    const mx = Math.max(1, ...vals);
    const pts = vals.map((v, i) => {
      const x = (i / (vals.length - 1)) * 74 + 1;
      const y = 26 - (v / mx) * 22;
      return x.toFixed(1) + "," + y.toFixed(1);
    });
    svg.innerHTML =
      '<defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0%" stop-color="#10b981" stop-opacity=".35"/>' +
      '<stop offset="100%" stop-color="#10b981" stop-opacity="0"/></linearGradient></defs>' +
      '<polygon points="1,27 ' + pts.join(" ") + ' 75,27" fill="url(#sg)"/>' +
      '<polyline points="' + pts.join(" ") + '" fill="none" stroke="#0d9488" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>';
  }

  function renderAreaChart(bucketMap){
    const svg = document.getElementById("area-chart");
    const tip = document.getElementById("chart-tip");
    const W = 900, H = 220, padL = 62, padR = 16, padT = 16, padB = 28;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const stepMs = 5000;
    const windowMs = windowMin * 60 * 1000;
    const winLabel = windowMin === 60 ? "1h" : (windowMin + "m");
    document.getElementById("chart-title").textContent = "Throughput (Last " + winLabel + ")";
    const endBucket = Math.floor(Date.now() / stepMs) * stepMs;
    const startBucket = endBucket - windowMs;
    const series = [];
    let actualPeak = 0;
    for (let t = startBucket; t <= endBucket; t += stepMs) {
      const v = bucketMap.get(t) || 0;
      if (v > actualPeak) actualPeak = v;
      series.push({ ts_ms: t, tok_per_sec: v });
    }
    const yMax = Math.max(10, Math.ceil(actualPeak / 10) * 10);
    document.getElementById("chart-peak").textContent = "Peak: " + fmtNum(actualPeak, 1) + " tok/s";

    let grid = "";
    for (let i = 0; i <= 3; ++i) {
      const y = padT + (plotH * i) / 3;
      const val = yMax * (1 - i / 3);
      grid += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="#eef2f6" stroke-width="1"/>';
      grid += '<text x="' + (padL - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" fill="#64748b" font-size="11">' + fmtNum(val, 0) + ' tok/s</text>';
    }

    const coords = series.map((p, i) => {
      const x = padL + (i / (series.length - 1)) * plotW;
      const y = padT + plotH - (p.tok_per_sec / yMax) * plotH;
      return { x, y, p };
    });

    let linePath = "M" + coords[0].x.toFixed(1) + "," + coords[0].y.toFixed(1);
    for (let i = 1; i < coords.length; ++i) {
      linePath += " L" + coords[i].x.toFixed(1) + "," + coords[i].y.toFixed(1);
    }
    const areaPath = linePath + " L" + (W - padR).toFixed(1) + "," + (padT + plotH) + " L" + padL.toFixed(1) + "," + (padT + plotH) + " Z";

    const tickCount = windowMin === 1 ? 4 : (windowMin === 5 ? 5 : (windowMin === 15 ? 5 : 6));
    let xLabels = "";
    for (let i = 0; i <= tickCount; ++i) {
      const frac = i / tickCount;
      const t = startBucket + Math.round(frac * windowMs);
      const x = padL + frac * plotW;
      const d = new Date(t);
      const lbl = windowMin === 1
        ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
        : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      xLabels += '<text x="' + x.toFixed(1) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#64748b" font-size="11">' + esc(lbl) + '</text>';
    }

    svg.innerHTML =
      '<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0%" stop-color="#10b981" stop-opacity=".30"/>' +
      '<stop offset="100%" stop-color="#10b981" stop-opacity=".01"/></linearGradient></defs>' +
      grid +
      '<path d="' + areaPath + '" fill="url(#ag)"/>' +
      '<path d="' + linePath + '" fill="none" stroke="#0d9488" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>' +
      '<line id="hover-line" x1="0" y1="' + padT + '" x2="0" y2="' + (padT + plotH) + '" stroke="#94a3b8" stroke-dasharray="3 3" opacity="0"/>' +
      '<circle id="hover-dot" cx="0" cy="0" r="4.5" fill="#0d9488" stroke="#fff" stroke-width="2" opacity="0"/>' +
      xLabels;

    svg.onmousemove = function(ev){
      const rect = svg.getBoundingClientRect();
      const rx = ((ev.clientX - rect.left) / rect.width) * W;
      const idx = Math.max(0, Math.min(coords.length - 1, Math.round(((rx - padL) / plotW) * (coords.length - 1))));
      const best = coords[idx];
      const hl = document.getElementById("hover-line");
      const hd = document.getElementById("hover-dot");
      if (hl && hd) {
        hl.setAttribute("x1", best.x.toFixed(1));
        hl.setAttribute("x2", best.x.toFixed(1));
        hl.setAttribute("opacity", "1");
        hd.setAttribute("cx", best.x.toFixed(1));
        hd.setAttribute("cy", best.y.toFixed(1));
        hd.setAttribute("opacity", "1");
      }
      tip.textContent = fmtNum(best.p.tok_per_sec || 0, 1) + " tok/s · " + fmtTime(best.p.ts_ms);
      tip.style.left = ((best.x / W) * 100) + "%";
      tip.style.top = ((best.y / H) * 100) + "%";
      tip.style.opacity = "1";
    };
    svg.onmouseleave = function(){
      const hl = document.getElementById("hover-line");
      const hd = document.getElementById("hover-dot");
      if (hl) hl.setAttribute("opacity", "0");
      if (hd) hd.setAttribute("opacity", "0");
      tip.style.opacity = "0";
    };
  }

  function renderStatList(id, items){
    const els = items.map(([k, v, small]) => {
      const item = document.createElement("div");
      item.className = "stat-item";
      const kd = document.createElement("div");
      kd.className = "k";
      kd.textContent = k;
      const vd = document.createElement("div");
      vd.className = small ? "v sm" : "v";
      vd.textContent = v;
      item.append(kd, vd);
      return item;
    });
    document.getElementById(id).replaceChildren(...els);
  }

  function aggregateGpuNames(okSnaps){
    const counts = new Map();
    for (const { snap } of okSnaps) {
      const raw = ((snap.data.runtime_profile || {}).gpu_name || "").trim();
      if (!raw) continue;
      const m = raw.match(/^(\d+)x\s+(.+)$/);
      const cnt = m ? parseInt(m[1], 10) : 1;
      const name = m ? m[2].trim() : raw;
      counts.set(name, (counts.get(name) || 0) + cnt);
    }
    if (counts.size === 0) return "—";
    return Array.from(counts.entries()).map(([name, cnt]) => (cnt > 1 ? cnt + "x " : "") + name).join(" + ");
  }

  function renderRuntimeProfile(okSnaps){
    const first = okSnaps[0];
    const isCluster = okSnaps.length > 1;
    const d = first ? first.snap.data : {};
    const p = d.runtime_profile || {};
    const lat = d.latency || {};
    const has = p.available === true;
    const pos = v => num(v) > 0;
    document.getElementById("hardware-node").textContent = isCluster ? (okSnaps.length + " nodes (cluster)") : (first ? first.node.name : "—");
    document.getElementById("kv-format-badge").textContent = "KV " + (p.kv_format || "—");

    let kvMib = 0, memTot = 0, memAvail = 0, vramTot = 0, cpuThreads = 0, vramSlots = 0, totExperts = 0, maxSeq = 0;
    let gpuVramUsedMib = 0, gpuVramTotMib = 0, gpuGttUsedMib = 0, gpuGttTotMib = 0;
    let gpuVramBudgetOnly = true, gpuVramAny = false;
    for (const { snap } of okSnaps) {
      const sd = snap.data || {};
      const sp = sd.runtime_profile || {};
      const shm = sd.host_memory || {};
      const sgm = sd.gpu_memory || {};
      kvMib += num(sp.kv_total_mib);
      memTot += num(shm.total_mib);
      memAvail += num(shm.available_mib);
      vramTot += num(sp.vram_total_mib);
      const gmTot = num(sgm.vram_total_mib);
      if (gmTot > 0) {
        gpuVramAny = true;
        if (sgm.process_budget !== true) gpuVramBudgetOnly = false;
      }
      gpuVramUsedMib += num(sgm.vram_used_mib);
      gpuVramTotMib += gmTot;
      gpuGttUsedMib += num(sgm.gtt_used_mib);
      gpuGttTotMib += num(sgm.gtt_total_mib);
      cpuThreads += num(sp.cpu_threads);
      vramSlots += num(sp.vram_expert_slots);
      totExperts += num(sp.total_experts);
      const sq = num(sd.max_seq_len);
      if (sq > maxSeq) maxSeq = sq;
    }
    const kvBpt = num(p.kv_bytes_per_token);
    let kvFoot = "—";
    if (kvMib > 0) {
      kvFoot = fmtNum(kvMib, 0) + " MiB" + (!isCluster && kvBpt > 0 ? " · " + fmtNum(kvBpt / 1024, 1) + " KB/tok" : "");
    } else if (!isCluster && kvBpt > 0) {
      kvFoot = fmtNum(kvBpt / 1024, 1) + " KB/tok";
    }
    renderStatList("compression-stats", [
      ["KV Compression", pos(p.kv_compression_ratio) ? fmtNum(p.kv_compression_ratio, 2) + "x vs BF16" : "—"],
      ["KV Footprint", kvFoot, true],
      ["Weight Format", p.weight_format || "—", true],
      ["Model Load", pos(p.model_load_s) ? fmtNum(p.model_load_s, 1) + " s" : "—"],
      ["TTFT p50 / p95", pos(lat.ttft_p50_ms) ? fmtNum(lat.ttft_p50_ms, 0) + " / " + fmtNum(lat.ttft_p95_ms, 0) + " ms" : "—"],
      ["Max Context", maxSeq > 0 ? fmtNum(maxSeq, 0) + " tok" : "—"]
    ]);

    const gpuVramWrap = document.getElementById("gpu-vram-wrap");
    if (gpuVramTotMib > 0) {
      const vramPct = Math.min(100, 100 * gpuVramUsedMib / gpuVramTotMib);
      const vramFreeMib = Math.max(0, gpuVramTotMib - gpuVramUsedMib);
      gpuVramWrap.style.display = "";
      document.getElementById("gpu-vram-label").textContent = (gpuVramAny && gpuVramBudgetOnly)
        ? ("GPU Metal alloc: " + fmtNum(gpuVramUsedMib / 1024, 1) + " / " + fmtNum(gpuVramTotMib / 1024, 1) +
           " GiB budget (" + fmtNum(vramPct, 0) + "%)")
        : ("GPU VRAM: " + fmtNum(gpuVramUsedMib / 1024, 1) + " / " + fmtNum(gpuVramTotMib / 1024, 1) +
           " GiB used (" + fmtNum(vramPct, 0) + "% · " + fmtNum(vramFreeMib / 1024, 1) + " GiB free)");
      document.getElementById("gpu-vram-bar").style.width = vramPct.toFixed(1) + "%";
    } else {
      gpuVramWrap.style.display = "none";
      document.getElementById("gpu-vram-bar").style.width = "0%";
    }

    const gpuGttWrap = document.getElementById("gpu-gtt-wrap");
    if (gpuGttTotMib > 0) {
      const gttPct = Math.min(100, 100 * gpuGttUsedMib / gpuGttTotMib);
      const gttFreeMib = Math.max(0, gpuGttTotMib - gpuGttUsedMib);
      gpuGttWrap.style.display = "";
      document.getElementById("gpu-gtt-label").textContent =
        "GPU GTT (UMA): " + fmtNum(gpuGttUsedMib / 1024, 1) + " / " + fmtNum(gpuGttTotMib / 1024, 1) +
        " GiB used (" + fmtNum(gttPct, 0) + "% · " + fmtNum(gttFreeMib / 1024, 1) + " GiB free)";
      document.getElementById("gpu-gtt-bar").style.width = gttPct.toFixed(1) + "%";
    } else {
      gpuGttWrap.style.display = "none";
      document.getElementById("gpu-gtt-bar").style.width = "0%";
    }

    const memPct = memTot > 0 ? Math.min(100, 100 * memAvail / memTot) : 0;
    document.getElementById("host-mem-label").textContent = memTot > 0
      ? "Host RAM available: " + fmtNum(memAvail / 1024, 1) + " / " + fmtNum(memTot / 1024, 1) + " GiB (" + fmtNum(memPct, 0) + "%)"
      : "Host RAM available: —";
    document.getElementById("host-mem-bar").style.width = memPct.toFixed(1) + "%";

    const hwVramMib = vramTot > 0 ? vramTot : gpuVramTotMib;
    const hotPool = totExperts > 0
      ? fmtNum(vramSlots, 0) + " / " + fmtNum(totExperts, 0) + " experts"
      : (has ? (p.hybrid_moe ? "On" : "Off") : "—");
    renderStatList("hardware-stats", [
      ["GPU", aggregateGpuNames(okSnaps), true],
      ["VRAM", hwVramMib > 0 ? fmtNum(hwVramMib / 1024, 1) + " GiB" + (p.low_mem ? " · low-mem" : "") : "—"],
      ["CPU ISA / Threads", (p.cpu_isa || "—") + (cpuThreads > 0 ? " · " + fmtNum(cpuThreads, 0) + " thr" : ""), true],
      ["Hybrid MoE Hot Pool", hotPool, true],
      ["H2D per Expert", pos(p.cal_h2d_ms) ? fmtNum(p.cal_h2d_ms, 3) + " ms" : "—"],
      ["CPU M=1 / M=4", pos(p.cal_cpu_m1_ms) ? fmtNum(p.cal_cpu_m1_ms, 2) + " / " + fmtNum(p.cal_cpu_m4_ms, 2) + " ms" : "—"],
      ["PCIe Threshold", pos(p.cpu_pcie_threshold) ? "M \u2265 " + fmtNum(p.cpu_pcie_threshold, 0) + " · CPU split " + (p.parallel_cpu_split ? "ON" : "OFF") : "—", true],
      ["Snapshots / SSD Cache", (pos(p.prefix_snapshots) ? fmtNum(p.prefix_snapshots, 0) : "—") + " · SSD " + (p.ssd_cache_enabled ? "ON (" + fmtNum(p.ssd_cache_dirs, 0) + " dir)" : (has ? "OFF" : "—")), true]
    ]);
  }

  function renderSpecAndTokens(okSnaps, agg){
    let dflashOn = 0, otlpOn = 0;
    for (const { snap } of okSnaps) {
      const sd = snap.data || {};
      if (sd.dflash2_enabled === true) dflashOn++;
      if (sd.otlp_enabled === true) otlpOn++;
    }
    const single = okSnaps.length === 1 ? (okSnaps[0].snap.data || {}) : null;
    const singleSp = single ? (single.speculative || {}) : {};
    const singleTk = single ? (single.tokens || {}) : {};

    const acceptRatio = agg.specDrafted > 0
      ? (agg.specAccepted / agg.specDrafted)
      : num(singleSp.accept_ratio);
    const acceptPct = 100 * acceptRatio;
    const meanA = agg.specSteps > 0
      ? ((agg.specAccepted + agg.specSteps) / agg.specSteps)
      : num(singleSp.mean_tokens_per_step);
    const cacheHitRatio = agg.promptTot > 0
      ? (agg.cachedTot / agg.promptTot)
      : num(singleTk.cache_hit_ratio);
    const cacheHitPct = 100 * cacheHitRatio;

    const dfBadge = document.getElementById("dflash2-badge");
    if (okSnaps.length === 0) {
      dfBadge.className = "pill neutral";
      dfBadge.textContent = "DFlash 2 —";
    } else if (dflashOn === okSnaps.length) {
      dfBadge.className = "pill";
      dfBadge.textContent = "DFlash 2 ON";
    } else if (dflashOn > 0) {
      dfBadge.className = "pill warn";
      dfBadge.textContent = "DFlash 2 " + dflashOn + "/" + okSnaps.length;
    } else {
      dfBadge.className = "pill neutral";
      dfBadge.textContent = "DFlash 2 OFF";
    }

    const hasSpec = agg.specSteps > 0 || meanA > 0 || agg.specDrafted > 0;
    const specItems = [
      ["Mean tok/step (mean_a)", hasSpec ? fmtNum(meanA, 2) : "—"],
      ["Acceptance Ratio", hasSpec ? fmtNum(acceptPct, 1) + "%" : "—"],
      ["Accepted / Drafted", fmtNum(agg.specAccepted, 0) + " / " + fmtNum(agg.specDrafted, 0), true],
      ["Speculative Steps", fmtNum(agg.specSteps, 0)]
    ];
    renderStatList("overview-spec-stats", specItems);
    renderStatList("spec-stats", [
      ["DFlash 2", okSnaps.length === 0 ? "—" : (dflashOn === okSnaps.length ? "ON" : (dflashOn > 0 ? (dflashOn + "/" + okSnaps.length + " ON") : "OFF"))],
      ["Speculative Steps", fmtNum(agg.specSteps, 0)],
      ["Mean tok/step (mean_a)", hasSpec ? fmtNum(meanA, 2) : "—"],
      ["Acceptance Ratio", hasSpec ? fmtNum(acceptPct, 1) + "%" : "—"],
      ["Accepted / Drafted", fmtNum(agg.specAccepted, 0) + " / " + fmtNum(agg.specDrafted, 0), true],
      ["OTLP Tracing", okSnaps.length === 0 ? "—" : (otlpOn > 0 ? "ON" : "OFF")]
    ]);

    const hitBadge = document.getElementById("cache-hit-badge");
    hitBadge.className = okSnaps.length > 0 && cacheHitPct > 0 ? "pill" : "pill neutral";
    hitBadge.textContent = okSnaps.length > 0 ? ("Hit " + fmtNum(cacheHitPct, 1) + "%") : "Hit —";

    const otlpLabel = okSnaps.length === 0 ? "—" : (otlpOn > 0 ? "ON" : "OFF");
    renderStatList("overview-tokens-stats", [
      ["Prompt Tokens", fmtNum(agg.promptTot, 0)],
      ["Cached Tokens", fmtNum(agg.cachedTot, 0)],
      ["Generated Tokens", fmtNum(agg.genTot, 0)],
      ["Requests · OTLP", fmtNum(agg.reqTot, 0) + " (" + fmtNum(agg.reqCancel, 0) + "c / " + fmtNum(agg.reqErr, 0) + "e) · " + otlpLabel, true]
    ]);
    renderStatList("req-stats", [
      ["Completed Requests", fmtNum(agg.reqTot, 0)],
      ["Cancelled / Errors", fmtNum(agg.reqCancel, 0) + " / " + fmtNum(agg.reqErr, 0)],
      ["Prompt Tokens", fmtNum(agg.promptTot, 0)],
      ["Cached Tokens", fmtNum(agg.cachedTot, 0)],
      ["Generated Tokens", fmtNum(agg.genTot, 0)],
      ["Prefix Cache Hit", fmtNum(cacheHitPct, 1) + "%"]
    ]);
  }

  function renderColdMoe(okSnaps){
    let anyAvail = false, anyActive = false, anyMetal = false;
    let totalCalls = 0, vramHits = 0, cpuExec = 0, pcieStreams = 0;
    let vramPromos = 0, ramMisses = 0, lfuDecays = 0, ghostHits = 0, scanRej = 0;
    let metalHits = 0, metalMisses = 0, metalEvict = 0, nvmeBytes = 0;
    for (const { snap } of okSnaps) {
      const sd = snap.data || {};
      const cm = sd.cold_moe;
      if (!cm || (!cm.available && !cm.active)) continue;
      if (cm.available) anyAvail = true;
      if (cm.active) anyActive = true;
      totalCalls += num(cm.total_expert_calls);
      vramHits += num(cm.vram_hits);
      cpuExec += num(cm.cpu_executions);
      pcieStreams += num(cm.pcie_streams);
      vramPromos += num(cm.vram_promotions);
      ramMisses += num(cm.ram_lru_misses);
      lfuDecays += num(cm.lfu_decays);
      ghostHits += num(cm.ghost_hits);
      scanRej += num(cm.scan_rejections);
      metalHits += num(cm.metal_hits);
      metalMisses += num(cm.metal_misses);
      metalEvict += num(cm.metal_evictions);
      nvmeBytes += num(cm.nvme_bytes_read);
      if (sd.backend === "metal" || num(cm.metal_hits) > 0 || num(cm.metal_misses) > 0 || num(cm.metal_evictions) > 0) {
        anyMetal = true;
      }
    }
    const card = document.getElementById("cold-moe-card");
    const visible = anyAvail || anyActive;
    card.style.display = visible ? "" : "none";
    if (!visible) return false;

    const badge = document.getElementById("cold-moe-badge");
    badge.className = anyActive ? "pill" : "pill neutral";
    badge.textContent = anyActive ? "Active" : "Standby";

    const vramPct = totalCalls > 0 ? (100 * vramHits / totalCalls) : 0;
    const items = [
      ["Expert Calls", fmtNum(totalCalls, 0)],
      ["VRAM Hits", totalCalls > 0 ? fmtNum(vramHits, 0) + " (" + fmtNum(vramPct, 1) + "%)" : fmtNum(vramHits, 0), true],
      ["CPU Exec / PCIe Streams", fmtNum(cpuExec, 0) + " / " + fmtNum(pcieStreams, 0), true],
      ["VRAM Promos / RAM Misses", fmtNum(vramPromos, 0) + " / " + fmtNum(ramMisses, 0), true],
      ["Ghost Hits / Scan Rejects", fmtNum(ghostHits, 0) + " / " + fmtNum(scanRej, 0), true],
      ["LFU Decays / NVMe Read", fmtNum(lfuDecays, 0) + " · " + fmtBytes(nvmeBytes), true]
    ];
    if (anyMetal) {
      const mTot = metalHits + metalMisses;
      const mPct = mTot > 0 ? (100 * metalHits / mTot) : 0;
      items.push(["Metal Pool (Hit / Miss)", mTot > 0 ? fmtNum(metalHits, 0) + " / " + fmtNum(metalMisses, 0) + " (" + fmtNum(mPct, 1) + "%)" : "0 / 0", true]);
      items.push(["Metal Evictions", fmtNum(metalEvict, 0)]);
    }
    renderStatList("cold-moe-stats", items);
    return true;
  }

  function renderCacheStorage(okSnaps){
    let anyAvail = false;
    let wgrcFiles = 0, wgrcBytes = 0, wgcmFiles = 0, wgcmBytes = 0;
    let totalBytes = 0, diskFree = 0;
    let totRecFiles = 0, totRecBytes = 0;
    let lastRecTs = 0, lastRecFiles = 0, lastRecBytes = 0, lastRecTmps = 0, lastRecReason = "";
    const dirs = [];
    for (const { snap } of okSnaps) {
      const cs = (snap.data || {}).cache_storage;
      if (!cs || cs.available !== true) continue;
      anyAvail = true;
      wgrcFiles += num(cs.wgrc_files);
      wgrcBytes += num(cs.wgrc_bytes);
      wgcmFiles += num(cs.wgcm_files);
      wgcmBytes += num(cs.wgcm_bytes);
      totalBytes += num(cs.total_bytes);
      diskFree += num(cs.disk_free_bytes);
      totRecFiles += num(cs.total_reclaimed_files);
      totRecBytes += num(cs.total_reclaimed_bytes);
      const ts = num(cs.last_reclaim_ts_sec);
      if (ts > lastRecTs || (lastRecTs === 0 && cs.last_reclaim_reason)) {
        lastRecTs = ts;
        lastRecFiles = num(cs.last_reclaim_files);
        lastRecBytes = num(cs.last_reclaim_bytes);
        lastRecTmps = num(cs.last_reclaim_tmps);
        lastRecReason = typeof cs.last_reclaim_reason === "string" ? cs.last_reclaim_reason : "";
      }
      if (typeof cs.rank_cache_dir === "string" && cs.rank_cache_dir && !dirs.includes(cs.rank_cache_dir)) {
        dirs.push(cs.rank_cache_dir);
      }
      if (typeof cs.moe_nvme_dir === "string" && cs.moe_nvme_dir && !dirs.includes(cs.moe_nvme_dir)) {
        dirs.push(cs.moe_nvme_dir);
      }
    }
    const card = document.getElementById("cache-storage-card");
    card.style.display = anyAvail ? "" : "none";
    if (!anyAvail) return false;

    const badge = document.getElementById("cache-storage-badge");
    badge.className = "pill";
    badge.textContent = fmtBytes(totalBytes);

    let lastRecText = "—";
    if (lastRecTs > 0 || lastRecReason) {
      const parts = [];
      if (lastRecReason) parts.push(lastRecReason);
      parts.push(fmtNum(lastRecFiles, 0) + " files (" + fmtBytes(lastRecBytes) + ")");
      if (lastRecTmps > 0) parts.push(fmtNum(lastRecTmps, 0) + " tmp");
      if (lastRecTs > 0) parts.push(fmtTime(lastRecTs * 1000));
      lastRecText = parts.join(" · ");
    }

    renderStatList("cache-storage-stats", [
      ["Total Cache / Disk Free", fmtBytes(totalBytes) + " / " + (diskFree > 0 ? fmtBytes(diskFree) : "—"), true],
      ["Rank Cache (.wgrc)", fmtNum(wgrcFiles, 0) + " files · " + fmtBytes(wgrcBytes), true],
      ["Cold-MoE (.wgcm)", fmtNum(wgcmFiles, 0) + " files · " + fmtBytes(wgcmBytes), true],
      ["Total Reclaimed", fmtNum(totRecFiles, 0) + " files · " + fmtBytes(totRecBytes), true],
      ["Last Reclaim", lastRecText, true],
      ["Cache Dirs", dirs.length > 0 ? dirs.join(" · ") : "—", true]
    ]);
    return true;
  }

  function formatBackendBadge(raw){
    const s = String(raw || "").toLowerCase();
    if (s === "metal") return "Metal";
    if (s === "cuda") return "CUDA";
    if (s === "rocm" || s === "hip") return "ROCm";
    if (s === "cpu") return "CPU";
    return raw ? String(raw).toUpperCase() : "—";
  }

  function renderWarpLinkTransport(okSnaps){
    const section = document.getElementById("warplink-transport-section");
    let hasActive = false;
    let wireMode = "none";
    let wireRaw = 0, wireSent = 0, hedgeWins = 0, fecRec = 0, specAmort = 0;
    for (const { snap } of okSnaps) {
      const data = snap.data || {};
      const pp = data.pipeline_parallel;
      if (pp && pp.totals && num(pp.totals.stage_count) > 0) {
        hasActive = true;
        const t = pp.totals;
        const pm = String(t.wire_quant_mode || "none");
        if (wireMode === "none" && pm !== "none") wireMode = pm;
        wireRaw += num(t.wire_bytes_raw);
        wireSent += num(t.wire_bytes_sent);
        hedgeWins += num(t.hedge_wins);
        fecRec += num(t.udp_fec_recoveries);
        if (num(t.pp_spec_rtt_amortization) > specAmort) specAmort = num(t.pp_spec_rtt_amortization);
      }
      const ep = data.expert_pool;
      if (ep && ep.totals && num(ep.totals.total_peers) > 0) {
        hasActive = true;
        const t = ep.totals;
        const em = String(t.wire_quant_mode || "none");
        if (wireMode === "none" && em !== "none") wireMode = em;
        wireRaw += num(t.wire_bytes_raw);
        wireSent += num(t.wire_bytes_sent);
        hedgeWins += num(t.hedge_wins);
        fecRec += num(t.udp_fec_recoveries);
      }
    }
    if (!hasActive) {
      section.style.display = "none";
      return false;
    }
    section.style.display = "";
    const badge = document.getElementById("warplink-transport-badge");
    badge.textContent = wireMode !== "none" ? wireMode.toUpperCase() : "Active";
    badge.className = "pill";
    const wireRatio = (wireSent > 0 && wireRaw > 0) ? (wireRaw / wireSent) : 1;
    renderStatList("warplink-transport-stats", [
      ["Wire Quant Ratio", wireMode + (wireSent > 0 ? (" (" + fmtNum(wireRatio, 2) + "x · " + fmtBytes(wireSent) + " / " + fmtBytes(wireRaw) + ")") : ""), true],
      ["Hedge Race Wins", fmtNum(hedgeWins, 0)],
      ["UDP FEC Recoveries", fmtNum(fecRec, 0)],
      ["Spec RTT Amortization", specAmort > 0 ? (fmtNum(specAmort, 2) + "x") : "—"]
    ]);
    return true;
  }

  function renderExpertPool(okSnaps){
    const section = document.getElementById("expert-pool-section");
    let activeEp = null;
    for (const { snap } of okSnaps) {
      const ep = (snap.data || {}).expert_pool;
      if (ep && ep.totals && num(ep.totals.total_peers) > 0) {
        activeEp = ep;
        break;
      }
    }
    if (!activeEp) {
      section.style.display = "none";
      return false;
    }
    section.style.display = "";
    const t = activeEp.totals || {};
    const online = num(t.online_peers);
    const total = num(t.total_peers);
    const badge = document.getElementById("expert-pool-peers-badge");
    badge.textContent = online + "/" + total + " Online";
    badge.className = online === total ? "pill" : (online > 0 ? "pill warn" : "pill err");

    renderStatList("expert-pool-totals-stats", [
      ["Online Peers", fmtNum(online, 0) + " / " + fmtNum(total, 0)],
      ["Remote Hits", fmtNum(t.remote_hits, 0)],
      ["Local Fallbacks", fmtNum(t.local_fallbacks, 0)],
      ["Timeouts / Reconnects", fmtNum(t.timeouts, 0) + " / " + fmtNum(t.reconnects, 0), true],
      ["Exposed Wait EMA", fmtNum(t.exposed_wait_ms_ema, 2) + " ms"],
      ["Cluster Peer BW", num(t.cluster_bw_gbps) > 0 ? fmtNum(t.cluster_bw_gbps, 0) + " GB/s" : "—"]
    ]);

    const usedBytes = num(t.cluster_gpu_mem_used_bytes);
    const totalBytes = num(t.cluster_gpu_mem_total_bytes);
    const vramWrap = document.getElementById("expert-pool-vram-wrap");
    if (totalBytes > 0) {
      const pct = Math.min(100, 100 * usedBytes / totalBytes);
      vramWrap.style.display = "";
      document.getElementById("expert-pool-vram-label").textContent =
        "Cluster GPU VRAM / GTT: " + fmtBytes(usedBytes) + " / " + fmtBytes(totalBytes) + " (" + fmtNum(pct, 0) + "%)";
      document.getElementById("expert-pool-vram-bar").style.width = pct.toFixed(1) + "%";
    } else {
      vramWrap.style.display = "none";
      document.getElementById("expert-pool-vram-bar").style.width = "0%";
    }

    const tbody = document.getElementById("expert-pool-nodes-tbody");
    const epNodes = Array.isArray(activeEp.nodes) ? activeEp.nodes : [];
    const rows = epNodes.map(n => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = (n.role === "primary" ? "Primary (" + (n.address || "local") + ")" : (n.address || "peer"));
      tr.appendChild(th);

      const tdBackend = document.createElement("td");
      const bPill = document.createElement("span");
      bPill.className = "pill neutral";
      bPill.textContent = formatBackendBadge(n.backend);
      tdBackend.appendChild(bPill);
      tr.appendChild(tdBackend);

      const tdStatus = document.createElement("td");
      const st = String(n.status || "offline").toLowerCase();
      const sPill = document.createElement("span");
      sPill.className = st === "online" ? "pill" : (st === "degraded" ? "pill warn" : "pill err");
      sPill.textContent = st.toUpperCase();
      tdStatus.appendChild(sPill);
      tr.appendChild(tdStatus);

      const tdLayers = document.createElement("td");
      tdLayers.className = "mono";
      const ls = num(n.layer_start);
      const le = num(n.layer_end);
      tdLayers.textContent = (n.role === "primary" || le < ls) ? "Primary" : ("L" + ls + "\u2013" + le);
      tr.appendChild(tdLayers);

      const tdMem = document.createElement("td");
      const nu = num(n.gpu_mem_used_bytes);
      const nt = num(n.gpu_mem_total_bytes);
      if (nt > 0) {
        const npct = Math.min(100, 100 * nu / nt);
        const lbl = document.createElement("div");
        lbl.textContent = fmtBytes(nu) + " / " + fmtBytes(nt) + " (" + fmtNum(npct, 0) + "%)";
        const track = document.createElement("div");
        track.className = "bar-track";
        track.style.marginTop = "4px";
        const fill = document.createElement("div");
        fill.className = "bar-fill";
        fill.style.width = npct.toFixed(1) + "%";
        track.appendChild(fill);
        tdMem.append(lbl, track);
      } else {
        tdMem.textContent = "—";
      }
      tr.appendChild(tdMem);

      const tdHits = document.createElement("td");
      tdHits.textContent = n.role === "primary" ? "—" : fmtNum(n.remote_hits, 0);
      tr.appendChild(tdHits);

      const tdFb = document.createElement("td");
      tdFb.textContent = fmtNum(n.local_fallbacks, 0);
      tr.appendChild(tdFb);

      const tdTo = document.createElement("td");
      tdTo.textContent = n.role === "primary" ? "—" : fmtNum(n.timeouts, 0);
      tr.appendChild(tdTo);

      const tdWait = document.createElement("td");
      tdWait.textContent = fmtNum(n.exposed_wait_ms_ema, 2) + " ms";
      tr.appendChild(tdWait);
      return tr;
    });
    tbody.replaceChildren(...rows);
    return true;
  }

  function renderPipelineParallel(okSnaps){
    const section = document.getElementById("pipeline-parallel-section");
    let activePp = null;
    for (const { snap } of okSnaps) {
      const pp = (snap.data || {}).pipeline_parallel;
      if (pp && pp.totals && num(pp.totals.stage_count) > 0) {
        activePp = pp;
        break;
      }
    }
    if (!activePp) {
      section.style.display = "none";
      return false;
    }
    section.style.display = "";
    const t = activePp.totals || {};
    const ready = num(t.ready_stages);
    const total = num(t.stage_count);
    const fbStages = num(t.fallback_stages);
    const splitBadge = document.getElementById("pipeline-parallel-split-badge");
    const splitMode = String(activePp.split_mode || t.split_mode || "dense").toLowerCase();
    splitBadge.textContent = splitMode === "moe" ? "MoE Split" : "Dense Split";
    splitBadge.className = splitMode === "moe" ? "pill split-moe" : "pill split-dense";

    const badge = document.getElementById("pipeline-parallel-stages-badge");
    badge.textContent = fbStages > 0
      ? (ready + "/" + total + " Ready (" + fbStages + " Failover)")
      : (ready + "/" + total + " Ready");
    badge.className = (fbStages > 0) ? "pill err" : (ready === total ? "pill" : "pill warn");

    const usedBytes = num(t.cluster_gpu_mem_used_bytes);
    const totalBytes = num(t.cluster_gpu_mem_total_bytes);
    const vramPct = totalBytes > 0 ? Math.min(100, 100 * usedBytes / totalBytes) : 0;

    const wireMode = String(t.wire_quant_mode || "none");
    const wireRaw = num(t.wire_bytes_raw);
    const wireSent = num(t.wire_bytes_sent);
    const wireRatio = (wireSent > 0 && wireRaw > 0) ? (wireRaw / wireSent) : 1;
    renderStatList("pipeline-parallel-totals-stats", [
      ["Stages Ready", fmtNum(ready, 0) + " / " + fmtNum(total, 0) + (fbStages > 0 ? (" · " + fmtNum(fbStages, 0) + " failover") : ""), true],
      ["Total Layers", fmtNum(t.total_layers, 0)],
      ["Cluster GPU Memory", totalBytes > 0 ? (fmtBytes(usedBytes) + " / " + fmtBytes(totalBytes) + " (" + fmtNum(vramPct, 0) + "%)") : "—", true],
      ["Activation Handoffs", fmtNum(t.total_handoffs, 0)],
      ["Traffic (TX / RX)", fmtBytes(t.total_bytes_tx) + " / " + fmtBytes(t.total_bytes_rx), true],
      ["Wire Quant", wireMode + (wireMode !== "none" && wireSent > 0 ? (" (" + fmtNum(wireRatio, 2) + "x)") : "")],
      ["Stage RTT EMA", fmtNum(t.stage_rtt_ema_ms, 2) + " ms"],
      ["Failovers", fmtNum(t.total_fallbacks, 0)]
    ]);

    const vramWrap = document.getElementById("pipeline-parallel-vram-wrap");
    if (totalBytes > 0) {
      vramWrap.style.display = "";
      document.getElementById("pipeline-parallel-vram-label").textContent =
        "Cluster GPU Memory: " + fmtBytes(usedBytes) + " / " + fmtBytes(totalBytes) + " (" + fmtNum(vramPct, 0) + "%)";
      document.getElementById("pipeline-parallel-vram-bar").style.width = vramPct.toFixed(1) + "%";
    } else {
      vramWrap.style.display = "none";
      document.getElementById("pipeline-parallel-vram-bar").style.width = "0%";
    }

    const tbody = document.getElementById("pipeline-parallel-nodes-tbody");
    const ppNodes = Array.isArray(activePp.nodes) ? activePp.nodes : [];
    const rows = ppNodes.map(n => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      const roleStr = String(n.role || "stage");
      const roleLabel = roleStr.charAt(0).toUpperCase() + roleStr.slice(1);
      th.textContent = "Stage " + fmtNum(n.rank, 0) + " (" + roleLabel + ")";
      tr.appendChild(th);

      const tdEp = document.createElement("td");
      tdEp.className = "mono";
      tdEp.textContent = n.endpoint || "local";
      tr.appendChild(tdEp);

      const tdBackend = document.createElement("td");
      const bPill = document.createElement("span");
      bPill.className = "pill neutral";
      bPill.textContent = formatBackendBadge(n.backend);
      tdBackend.appendChild(bPill);
      tr.appendChild(tdBackend);

      const tdLayers = document.createElement("td");
      tdLayers.className = "mono";
      const ls = num(n.layer_start);
      const le = num(n.layer_end);
      const lc = num(n.layer_count);
      tdLayers.textContent = (le >= ls && lc > 0) ? ("L" + ls + "\u2013" + le + " (" + fmtNum(lc, 0) + ")") : "—";
      tr.appendChild(tdLayers);

      const tdStatus = document.createElement("td");
      const st = String(n.status || "DEGRADED").toUpperCase();
      const sPill = document.createElement("span");
      sPill.className = st === "READY" ? "pill" : (st === "FAILOVER" ? "pill err" : "pill warn");
      sPill.textContent = st;
      tdStatus.appendChild(sPill);
      tr.appendChild(tdStatus);

      const tdMem = document.createElement("td");
      const nu = num(n.gpu_mem_used_bytes);
      const nt = num(n.gpu_mem_total_bytes);
      if (nt > 0) {
        const npct = Math.min(100, 100 * nu / nt);
        const lbl = document.createElement("div");
        lbl.textContent = fmtBytes(nu) + " / " + fmtBytes(nt) + " (" + fmtNum(npct, 0) + "%)";
        const track = document.createElement("div");
        track.className = "bar-track";
        track.style.marginTop = "4px";
        const fill = document.createElement("div");
        fill.className = "bar-fill";
        fill.style.width = npct.toFixed(1) + "%";
        track.appendChild(fill);
        tdMem.append(lbl, track);
      } else {
        tdMem.textContent = "—";
      }
      tr.appendChild(tdMem);

      const tdHandoffs = document.createElement("td");
      tdHandoffs.textContent = fmtNum(n.handoffs, 0);
      tr.appendChild(tdHandoffs);

      const tdTraffic = document.createElement("td");
      tdTraffic.className = "mono";
      tdTraffic.textContent = fmtBytes(n.bytes_tx) + " / " + fmtBytes(n.bytes_rx);
      tr.appendChild(tdTraffic);

      const tdRtt = document.createElement("td");
      tdRtt.textContent = fmtNum(n.rtt_ema_ms, 2) + " ms";
      tr.appendChild(tdRtt);

      const tdFb = document.createElement("td");
      tdFb.textContent = fmtNum(n.fallbacks, 0);
      tr.appendChild(tdFb);
      return tr;
    });
    tbody.replaceChildren(...rows);
    return true;
  }

  function renderAll(){
    const activeList = selectedNodeId === "all" ? nodes : nodes.filter(n => n.id === selectedNodeId);
    const okSnaps = activeList.map(n => ({ node: n, snap: lastSnapshots[n.id] })).filter(x => x.snap && x.snap.ok);
    const authErrs = activeList.filter(n => lastSnapshots[n.id] && lastSnapshots[n.id].authError);

    const banner = document.getElementById("auth-banner");
    if (authErrs.length > 0) {
      banner.textContent = "Authentication required for: " + authErrs.map(n => n.name).join(", ") + ". Open Settings to set your Bearer API key.";
      banner.classList.add("show");
    } else {
      banner.classList.remove("show");
    }

    const pill = document.getElementById("cluster-pill");
    const pillText = document.getElementById("cluster-pill-text");
    pill.className = "pill";
    if (okSnaps.length === 0) {
      pill.classList.add("err");
      pillText.textContent = "Offline";
    } else if (okSnaps.length < activeList.length) {
      pill.classList.add("warn");
      pillText.textContent = okSnaps.length + "/" + activeList.length + " Nodes Operational";
    } else {
      pillText.textContent = activeList.length === 1 ? "Node Operational" : "All Nodes Operational";
    }

    let sumLiveTps = 0, sumDecTps = 0, ttftSum = 0, ttftN = 0;
    let kvUsed = 0, kvTot = 0, reqActive = 0, reqPending = 0, maxSlots = 0;
    let promptTot = 0, cachedTot = 0, genTot = 0, reqTot = 0, reqCancel = 0, reqErr = 0;
    let specSteps = 0, specDrafted = 0, specAccepted = 0, maxUptime = 0;
    let mergedHistory = [];
    let allLogs = [];
    let allSlots = [];
    const versions = [];
    const models = [];

    for (const { node, snap } of okSnaps) {
      const d = snap.data;
      if (typeof d.version === "string" && d.version.trim() && !versions.includes(d.version.trim())) {
        versions.push(d.version.trim());
      }
      const mDisp = modelDisplayName(d);
      if (mDisp && !models.includes(mDisp)) {
        models.push(mDisp);
      }
      const lat = d.latency || {};
      const kv = d.kv_cache || {};
      const rq = d.requests || {};
      const tk = d.tokens || {};
      const sp = d.speculative || {};
      sumLiveTps += lat.live_tok_per_sec || 0;
      sumDecTps += lat.decode_tok_per_sec || 0;
      if ((lat.ttft_count || 0) > 0) {
        ttftSum += (lat.ttft_ms_avg || 0) * lat.ttft_count;
        ttftN += lat.ttft_count;
      } else if ((lat.ttft_ms_avg || 0) > 0) {
        ttftSum += lat.ttft_ms_avg;
        ttftN++;
      }
      kvUsed += kv.blocks_used || 0;
      kvTot += kv.blocks_total || 0;
      reqActive += rq.active || 0;
      reqPending += rq.pending || 0;
      maxSlots += d.max_slots || 0;
      promptTot += tk.prompt_total || 0;
      cachedTot += tk.cached_total || 0;
      genTot += tk.generated_total || 0;
      reqTot += rq.total || 0;
      reqCancel += rq.cancelled || 0;
      reqErr += rq.error || 0;
      specSteps += sp.steps || 0;
      specDrafted += sp.drafted || 0;
      specAccepted += sp.accepted || 0;
      maxUptime = Math.max(maxUptime, d.uptime_s || 0);
      if (Array.isArray(d.history)) {
        for (const h of d.history) mergedHistory.push({ ts_ms: h.ts_ms, tok_per_sec: h.tok_per_sec });
      }
      if (Array.isArray(d.recent_requests)) {
        for (const r of d.recent_requests) allLogs.push(Object.assign({ nodeName: node.name }, r));
      }
      if (Array.isArray(d.slots)) {
        for (const s of d.slots) allSlots.push(Object.assign({ nodeName: node.name, maxSeq: d.max_seq_len || 0 }, s));
      }
    }

    document.getElementById("kpi-tps").textContent = fmtNum(sumLiveTps, sumLiveTps >= 100 ? 0 : 1);
    document.getElementById("kpi-tps-sub").textContent = "Avg decode: " + fmtNum(sumDecTps, 1) + " tok/s";
    document.getElementById("kpi-ttft").textContent = fmtNum(ttftN ? ttftSum / ttftN : 0, 1);
    const firstLat = okSnaps[0] ? (okSnaps[0].snap.data.latency || {}) : {};
    const ttftSubParts = [ttftN > 0 ? ("Avg across " + fmtNum(ttftN, 0) + " reqs") : "Avg across completed requests"];
    if (okSnaps.length === 1 && num(firstLat.ttft_p50_ms) > 0) {
      ttftSubParts.push("p50 " + fmtNum(firstLat.ttft_p50_ms, 0) + " / p95 " + fmtNum(firstLat.ttft_p95_ms, 0) + " ms");
    }
    document.getElementById("kpi-ttft-sub").textContent = ttftSubParts.join(" · ");
    const kvPct = kvTot > 0 ? (100 * kvUsed / kvTot) : 0;
    document.getElementById("kpi-kv").textContent = fmtNum(kvPct, 1) + "%";
    document.getElementById("kpi-kv-bar").style.width = Math.min(100, kvPct).toFixed(1) + "%";
    const cacheHitPct = promptTot > 0
      ? (100 * cachedTot / promptTot)
      : (okSnaps.length === 1 ? (100 * num((okSnaps[0].snap.data.tokens || {}).cache_hit_ratio)) : 0);
    document.getElementById("kpi-kv-sub").textContent = "Prefix hit: " + fmtNum(cacheHitPct, 1) + "% (" + kvUsed + "/" + kvTot + " blks)";
    document.getElementById("kpi-queue").textContent = String(reqActive + reqPending);
    document.getElementById("kpi-queue-cap").textContent = "/ " + maxSlots + " slots";
    const qState = reqPending > 0 ? ("Queued (" + reqPending + " waiting)") : (reqActive > 0 ? "Active" : "Stable");
    document.getElementById("kpi-queue-sub").innerHTML = '<span class="dot" style="color:' + (reqPending > 0 ? '#f59e0b' : '#10b981') + '"></span><span>' + esc(qState) + '</span>';
    const modelPill = document.getElementById("model-pill");
    const modelText = models.join(" · ");
    if (modelText) {
      modelPill.textContent = modelText;
      modelPill.title = modelText;
      modelPill.style.display = "";
    } else {
      modelPill.textContent = "";
      modelPill.title = "";
      modelPill.style.display = "none";
    }
    const visPill = document.getElementById("vision-pill");
    const hasVision = okSnaps.some(x => Boolean(x.snap.data.vision_enabled));
    visPill.style.display = hasVision ? "" : "none";
    const verPill = document.getElementById("version-pill");
    const verText = versions.join(" · ");
    if (verText) {
      verPill.textContent = verText;
      verPill.title = "WarpGrid " + verText;
      verPill.style.display = "";
      document.getElementById("foot-version").textContent = "Version: " + verText;
    } else {
      verPill.textContent = "";
      verPill.title = "";
      verPill.style.display = "none";
      document.getElementById("foot-version").textContent = "Version: —";
    }
    document.getElementById("foot-uptime").textContent = "Uptime: " + fmtUptime(maxUptime);
    renderRuntimeProfile(okSnaps);
    renderSpecAndTokens(okSnaps, {
      promptTot, cachedTot, genTot, reqTot, reqCancel, reqErr,
      specSteps, specDrafted, specAccepted
    });
    const coldVis = renderColdMoe(okSnaps);
    const csVis = renderCacheStorage(okSnaps);
    const tsGrid = document.getElementById("tiering-storage-grid");
    tsGrid.style.display = (coldVis || csVis) ? "" : "none";
    tsGrid.classList.toggle("single", (coldVis ? 1 : 0) + (csVis ? 1 : 0) === 1);
    renderWarpLinkTransport(okSnaps);
    renderExpertPool(okSnaps);
    renderPipelineParallel(okSnaps);

    const bucketMap = new Map();
    for (const h of mergedHistory) {
      const b = Math.floor(h.ts_ms / 5000) * 5000;
      bucketMap.set(b, (bucketMap.get(b) || 0) + (h.tok_per_sec || 0));
    }
    const sortedHist = Array.from(bucketMap.entries()).sort((a,b) => a[0] - b[0]).slice(-720).map(([ts_ms, tok_per_sec]) => ({ ts_ms, tok_per_sec }));
    renderSparkline(sortedHist);
    renderAreaChart(bucketMap);

    document.getElementById("nodes-count").textContent = nodes.length + " node" + (nodes.length === 1 ? "" : "s");
    document.getElementById("nodes-tbody").innerHTML = nodes.map(n => {
      const s = lastSnapshots[n.id];
      if (!s || !s.ok) {
        return '<tr><th>' + esc(n.name) + '</th><td>—</td><td>—</td><td>—</td>' +
          '<td><span class="status-tag err"><span class="dot"></span>' + esc(s ? s.error : "Connecting") + '</span></td>' +
          '<td>—</td><td>—</td><td>—</td><td>—</td></tr>';
      }
      const d = s.data;
      const kv = d.kv_cache || {};
      const rq = d.requests || {};
      const lat = d.latency || {};
      const sp = d.speculative || {};
      const tps = num(lat.live_tok_per_sec);
      return '<tr><th>' + esc(n.name) + '</th>' +
        '<td class="mono">' + esc(d.version || "—") + '</td>' +
        '<td>' + esc(modelDisplayName(d) || "—") + '</td>' +
        '<td class="mono">' + esc(d.backend || "—") + '</td>' +
        '<td><span class="status-tag ok"><span class="dot"></span>Active</span></td>' +
        '<td>' + fmtNum(kv.utilization_pct, 1) + '%</td>' +
        '<td>' + fmtNum(rq.active, 0) + ' / ' + fmtNum(d.max_slots, 0) + '</td>' +
        '<td>' + (num(sp.mean_tokens_per_step) > 0 ? fmtNum(sp.mean_tokens_per_step, 2) : "—") + '</td>' +
        '<td><strong>' + fmtNum(tps, 1) + ' tok/s</strong></td></tr>';
    }).join("");

    const activeSlotCount = allSlots.filter(s => s.active).length;
    document.getElementById("slots-summary").textContent = activeSlotCount + " active / " + allSlots.length + " total";
    document.getElementById("slots-tbody").innerHTML = allSlots.map(s =>
      '<tr><th>' + esc(s.nodeName) + '</th>' +
      '<td class="mono">#' + fmtNum(s.slot_id, 0) + '</td>' +
      '<td><span class="status-tag ' + (s.active ? 'ok' : 'idle') + '"><span class="dot"></span>' + (s.active ? 'Active' : 'Idle') + '</span></td>' +
      '<td>' + fmtNum(s.pos, 0) + ' / ' + fmtNum(s.maxSeq, 0) + '</td>' +
      '<td>' + fmtNum(s.cached_tokens, 0) + '</td>' +
      '<td>' + fmtNum(s.generated, 0) + '</td>' +
      '<td>' + (s.dflash2_active ? 'ON' : 'OFF') + '</td>' +
      '<td>' + fmtNum(s.temperature, 2) + '</td>' +
      '<td class="mono">' + esc(s.parse_mode || "—") + '</td>' +
      '<td class="mono">' + (num(s.tool_buf_bytes) > 0 ? esc(fmtBytes(s.tool_buf_bytes)) : "—") + '</td>' +
      '<td class="truncate mono">' + esc(s.recent_text || "") + '</td></tr>'
    ).join("");

    allLogs.sort((a,b) => (b.ts_ms || 0) - (a.ts_ms || 0));
    const logQ = (document.getElementById("log-filter").value || "").trim().toLowerCase();
    const filteredLogs = logQ ? allLogs.filter(r =>
      (r.req_id || "").toLowerCase().includes(logQ) ||
      (r.finish_reason || "").toLowerCase().includes(logQ) ||
      (r.error || "").toLowerCase().includes(logQ) ||
      (r.nodeName || "").toLowerCase().includes(logQ)
    ) : allLogs;
    document.getElementById("logs-tbody").innerHTML = filteredLogs.slice(0, 100).map(r =>
      '<tr><td class="mono">' + esc(fmtTime(num(r.ts_ms))) + '</td>' +
      '<th>' + esc(r.nodeName) + '</th>' +
      '<td class="mono">' + esc(r.req_id || "—") + '</td>' +
      '<td>' + fmtNum(r.prompt_tokens, 0) + ' (' + fmtNum(r.cached_tokens, 0) + ')</td>' +
      '<td>' + fmtNum(r.completion_tokens, 0) + '</td>' +
      '<td>' + fmtNum(r.ttft_ms, 1) + ' ms</td>' +
      '<td>' + esc(fmtDurationMs(r.total_ms)) + '</td>' +
      '<td>' + fmtNum(r.decode_tps, 1) + ' tok/s</td>' +
      '<td>' + (num(r.mean_a) > 0 ? fmtNum(r.mean_a, 2) : "—") + '</td>' +
      '<td>' + esc(r.error ? ("err: " + r.error) : (r.cancelled ? "cancelled" : (r.finish_reason || "ok"))) + '</td></tr>'
    ).join("");
  }

  async function tick(gen){
    if (paused || gen !== pollGen) return;
    const results = await Promise.all(nodes.map(async n => [n.id, await fetchNode(n)]));
    if (gen !== pollGen) return;
    for (const [id, res] of results) lastSnapshots[id] = res;
    renderAll();
    if (document.getElementById("view-metrics").classList.contains("active")) {
      await fetchMetricsText();
      if (gen !== pollGen) return;
    }
    if (!paused && gen === pollGen) {
      timer = setTimeout(() => tick(gen), pollMs);
    }
  }

  function restartTimer(){
    if (timer) clearTimeout(timer);
    timer = null;
    const gen = ++pollGen;
    document.getElementById("foot-poll").textContent = "Polling: " + (pollMs / 1000).toFixed(1) + "s";
    if (!paused) tick(gen);
  }

  document.getElementById("nav").addEventListener("click", function(ev){
    const btn = ev.target.closest("button[data-view]");
    if (!btn) return;
    const view = btn.getAttribute("data-view");
    document.querySelectorAll("#nav button").forEach(b => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + view));
    if (view === "metrics") fetchMetricsText();
    if (view === "control") loadControlPlane();
  });

  // Clicking the active model pill in the topbar jumps straight to Models & Expert Lab
  const topModelPill = document.getElementById("model-pill");
  if (topModelPill) {
    topModelPill.title = "Click to switch model or tune Expert parameters";
    topModelPill.addEventListener("click", function(){
      const btn = document.querySelector('#nav button[data-view="control"]');
      if (btn) btn.click();
    });
  }

  // ============================================================================
  // Control Plane v2 & Expert Benchmark Lab
  // ============================================================================
  const LAB_STORAGE_KEY = "warpgrid_ab_lab_runs_v1";
  let ctrlModels = [];
  let ctrlRoots = [];
  let ctrlSelectedModel = "";
  let ctrlMode = "auto";
  let ctrlActiveConfig = null;
  let ctrlRecommendedConfig = null;
  let ctrlLastPreview = null;
  let ctrlLoadedOnce = false;
  let ctrlPreviewTimer = null;
  let labAbort = null;
  let labRuns = [];
  let labBaseId = null;
  try {
    const savedLab = JSON.parse(localStorage.getItem(LAB_STORAGE_KEY) || "null");
    if (savedLab && Array.isArray(savedLab.runs)) {
      labRuns = savedLab.runs;
      labBaseId = savedLab.baseId || (labRuns.length ? labRuns[0].id : null);
    }
  } catch(_){}

  function saveLabRuns(){
    try { localStorage.setItem(LAB_STORAGE_KEY, JSON.stringify({ baseId: labBaseId, runs: labRuns.slice(0, 40) })); } catch(_){}
  }

  function localAuthHeaders(extra){
    const localNode = nodes.find(n => n.id === "local") || { apiKey: "" };
    const h = Object.assign({}, extra || {});
    if (localNode.apiKey) h["Authorization"] = "Bearer " + localNode.apiKey;
    return h;
  }

  function setCtrlBanner(msg, kind){
    const b = document.getElementById("ctrl-banner");
    if (!msg) { b.className = "banner"; b.textContent = ""; return; }
    b.className = "banner show" + (kind ? " " + kind : "");
    b.textContent = msg;
  }

  function applyConfigToExpertForm(c){
    if (!c) return;
    const setVal = (id, v) => { const el = document.getElementById(id); if (el && v !== undefined && v !== null) el.value = String(v); };
    const setChk = (id, v) => { const el = document.getElementById(id); if (el) el.checked = !!v; };
    setVal("ex-max-seq", c.max_seq_len || 32768);
    setVal("ex-max-slots", c.max_slots || 4);
    setVal("ex-max-chunk", c.max_chunk || 2048);
    setVal("ex-kv-dtype", c.kv_dtype || "bf16");
    setVal("ex-hicache-ram", c.hicache_ram_gb !== undefined ? c.hicache_ram_gb : -1);
    setVal("ex-ssd-dir", c.ssd_cache_dir || "");
    setVal("ex-ssd-gb", c.ssd_cache_gb !== undefined ? c.ssd_cache_gb : 8);
    setVal("ex-vram-gb", c.vram_budget_gb || 0);
    setVal("ex-ram-gb", c.ram_budget_gb || 0);
    setChk("ex-low-mem", c.low_mem);
    setChk("ex-no-vision", c.disable_vision);
    setChk("ex-prewarm-mmap", c.prewarm_mmap);
    setVal("ex-prefill-mode", c.prefill_mode || "exact");
    setVal("ex-tc-dtype", c.tc_dtype || "bf16");
    setVal("ex-moe-tc-dtype", c.moe_tc_dtype || "fp16");
    setVal("ex-moe-tc-thresh", c.moe_tc_thresh || 8);
    setVal("ex-head-screen", c.head_screen || "off");
    setVal("ex-head-bits", c.head_screen_bits || 0);
    setVal("ex-draft-k", c.draft_k || 0);
    setVal("ex-router-top-p", c.router_top_p !== undefined ? c.router_top_p : 1);
    setVal("ex-router-min-k", c.router_min_k || 0);
    setVal("ex-cpu-threads", c.cpu_threads || 0);
    setVal("ex-decode-threads", c.decode_threads || 0);
    setVal("ex-cpu-isa", c.cpu_isa || "auto");
    setVal("ex-vk-dev", c.vulkan_device || "");
    setVal("ex-vk-devs", c.vulkan_devices || "");
    setChk("ex-hybrid-cpu", c.hybrid_cpu_miss);
    setChk("ex-spec-ngram", c.spec_ngram);
    setChk("ex-fast-fp8", c.fast_fp8);
    setChk("ex-cpu-pin", c.cpu_pin !== false);
    setChk("ex-use-vulkan", c.use_vulkan);
    setVal("ex-temp", c.default_temp !== undefined ? c.default_temp : -1);
    setVal("ex-top-p", c.default_top_p !== undefined ? c.default_top_p : -1);
    setVal("ex-top-k", c.default_top_k || 0);
    setVal("ex-min-p", c.default_min_p || 0);
    setVal("ex-dry-mult", c.dry_multiplier || 0);
    setVal("ex-dry-base", c.dry_base || 1.75);
    setVal("ex-dry-len", c.dry_allowed_length || 3);
    setVal("ex-dry-last", c.dry_penalty_last_n !== undefined ? c.dry_penalty_last_n : 1024);
    setVal("ex-think-budget", c.default_thinking_budget || 0);
    setVal("ex-reserve-ans", c.reserve_answer_tokens || 0);
    setVal("ex-loop-action", c.loop_action || "stop");
    setVal("ex-loop-thresh", c.loop_tool_threshold || 3);
    setChk("ex-loop-stop", c.loop_stop !== false);
    setChk("ex-loop-nudge", c.loop_nudge);
    syncSeqPills();
    updateLossyBadge();
  }

  function readExpertFormPayload(){
    const nVal = (id, def) => { const v = Number(document.getElementById(id).value); return Number.isFinite(v) ? v : def; };
    const iVal = (id, def) => { const v = parseInt(document.getElementById(id).value, 10); return Number.isFinite(v) ? v : def; };
    const sVal = (id) => String(document.getElementById(id).value || "").trim();
    const bVal = (id) => !!document.getElementById(id).checked;
    return {
      model_path: ctrlSelectedModel,
      mode: ctrlMode,
      max_seq_len: iVal("ex-max-seq", 32768),
      max_slots: iVal("ex-max-slots", 4),
      max_chunk: iVal("ex-max-chunk", 2048),
      kv_dtype: sVal("ex-kv-dtype"),
      hicache_ram_gb: nVal("ex-hicache-ram", -1),
      ssd_cache_dir: sVal("ex-ssd-dir"),
      ssd_cache_gb: nVal("ex-ssd-gb", 8),
      vram_budget_gb: nVal("ex-vram-gb", 0),
      ram_budget_gb: nVal("ex-ram-gb", 0),
      low_mem: bVal("ex-low-mem"),
      disable_vision: bVal("ex-no-vision"),
      prewarm_mmap: bVal("ex-prewarm-mmap"),
      prefill_mode: sVal("ex-prefill-mode"),
      tc_dtype: sVal("ex-tc-dtype"),
      moe_tc_dtype: sVal("ex-moe-tc-dtype"),
      moe_tc_thresh: iVal("ex-moe-tc-thresh", 8),
      head_screen: sVal("ex-head-screen"),
      head_screen_bits: iVal("ex-head-bits", 0),
      hybrid_cpu_miss: bVal("ex-hybrid-cpu"),
      fast_fp8: bVal("ex-fast-fp8"),
      spec_ngram: bVal("ex-spec-ngram"),
      draft_k: iVal("ex-draft-k", 0),
      router_top_p: nVal("ex-router-top-p", 1.0),
      router_min_k: iVal("ex-router-min-k", 0),
      cpu_threads: iVal("ex-cpu-threads", 0),
      decode_threads: iVal("ex-decode-threads", 0),
      cpu_pin: bVal("ex-cpu-pin"),
      cpu_isa: sVal("ex-cpu-isa"),
      use_vulkan: bVal("ex-use-vulkan"),
      vulkan_device: sVal("ex-vk-dev"),
      vulkan_devices: sVal("ex-vk-devs"),
      default_temp: nVal("ex-temp", -1),
      default_top_p: nVal("ex-top-p", -1),
      default_top_k: iVal("ex-top-k", 0),
      default_min_p: nVal("ex-min-p", 0),
      dry_multiplier: nVal("ex-dry-mult", 0),
      dry_base: nVal("ex-dry-base", 1.75),
      dry_allowed_length: iVal("ex-dry-len", 3),
      dry_penalty_last_n: iVal("ex-dry-last", 1024),
      default_thinking_budget: iVal("ex-think-budget", 0),
      reserve_answer_tokens: iVal("ex-reserve-ans", 0),
      loop_stop: bVal("ex-loop-stop"),
      loop_action: sVal("ex-loop-action"),
      loop_nudge: bVal("ex-loop-nudge"),
      loop_tool_threshold: iVal("ex-loop-thresh", 3)
    };
  }

  function syncSeqPills(){
    const cur = String(document.getElementById("ex-max-seq").value);
    document.querySelectorAll("#ex-seq-pills .qpill").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-seq") === cur);
    });
  }

  function updateLossyBadge(){
    const pill = document.getElementById("ctrl-lossy-pill");
    if (ctrlMode !== "expert") { pill.style.display = "none"; return; }
    const p = readExpertFormPayload();
    const notes = [];
    if (p.kv_dtype === "fp8" || p.kv_dtype === "q8" || p.kv_dtype === "q4") notes.push("KV=" + p.kv_dtype.toUpperCase());
    if (p.prefill_mode !== "exact") notes.push("prefill=" + p.prefill_mode);
    if (p.fast_fp8) notes.push("fast-fp8");
    if (notes.length > 0) {
      pill.className = "pill warn";
      pill.textContent = "Opt-in approx: " + notes.join(" · ");
      pill.style.display = "inline-flex";
    } else {
      pill.className = "pill";
      pill.textContent = "100% Lossless Path";
      pill.style.display = "inline-flex";
    }
  }

  function setCtrlMode(mode){
    ctrlMode = (mode === "expert") ? "expert" : "auto";
    document.getElementById("ctrl-mode-auto").classList.toggle("active", ctrlMode === "auto");
    document.getElementById("ctrl-mode-expert").classList.toggle("active", ctrlMode === "expert");
    document.getElementById("ctrl-auto-panel").style.display = ctrlMode === "auto" ? "" : "none";
    document.getElementById("ctrl-expert-panel").style.display = ctrlMode === "expert" ? "" : "none";
    updateLossyBadge();
    schedulePreview();
  }

  function renderLocalModels(){
    const grid = document.getElementById("ctrl-model-grid");
    const q = (document.getElementById("ctrl-model-search").value || "").toLowerCase();
    const fmt = document.getElementById("ctrl-format-filter").value;
    document.getElementById("ctrl-roots-info").textContent =
      "Roots: " + (ctrlRoots.length ? ctrlRoots.join(", ") : "parent of active model") + " (" + ctrlModels.length + " model" + (ctrlModels.length === 1 ? "" : "s") + " found)";
    const filtered = ctrlModels.filter(m => {
      if (fmt !== "all" && m.format !== fmt) return false;
      if (q && !(m.name.toLowerCase().includes(q) || m.family_guess.toLowerCase().includes(q) || (m.quant_hint || "").toLowerCase().includes(q))) return false;
      return true;
    });
    if (!filtered.length) {
      grid.innerHTML = '<div style="color:var(--muted);font-size:13px;padding:8px 0">No matching local models. Start WarpGrid with <span class="mono">--models-dir &lt;path&gt;</span> to scan additional folders.</div>';
      return;
    }
    grid.innerHTML = filtered.map(m => {
      const sel = m.path === ctrlSelectedModel;
      return '<div class="model-card' + (sel ? ' selected' : '') + '" data-model-path="' + esc(m.path) + '">' +
        '<div class="mc-title">' + esc(m.name) + '</div>' +
        '<div class="mc-meta">' +
          (m.active ? '<span class="tag acc">RUNNING</span>' : '') +
          '<span class="tag">' + esc(m.family_guess) + '</span>' +
          '<span class="tag">' + esc(m.format.toUpperCase()) + '</span>' +
          (m.quant_hint ? '<span class="tag">' + esc(m.quant_hint) + '</span>' : '') +
          (m.has_vision ? '<span class="tag acc">VISION</span>' : '') +
          '<span class="mono" style="margin-left:auto">' + esc(fmtBytes(m.size_bytes)) + '</span>' +
        '</div>' +
      '</div>';
    }).join("");
  }

  function renderPreviewData(data){
    if (!data) return;
    ctrlLastPreview = data;
    ctrlRecommendedConfig = data.recommended || null;
    const hw = data.hardware || {};
    const mp = data.model_profile || {};
    document.getElementById("ctrl-hw-pill").textContent =
      "HW: " + (hw.gpu_name || hw.backend || "CPU") + " · " +
      (hw.gpu_vram_bytes > 0 ? fmtBytes(hw.gpu_vram_bytes) + (hw.unified_memory ? " UMA" : " VRAM") : fmtBytes(hw.ram_total_bytes) + " RAM") +
      " · " + (hw.cpu_threads || 0) + "T";
    document.getElementById("ctrl-model-profile-stats").innerHTML =
      '<div class="stat-item"><div class="k">Architecture</div><div class="v sm">' + esc(mp.arch || "—") + (mp.quant_method ? ' (' + esc(mp.quant_method) + ')' : '') + '</div></div>' +
      '<div class="stat-item"><div class="k">Weights / Layers</div><div class="v sm">' + esc(fmtBytes(mp.weight_bytes)) + (mp.num_layers ? ' · ' + esc(mp.num_layers) + 'L' : '') + (mp.is_moe ? ' MoE' : '') + '</div></div>' +
      '<div class="stat-item"><div class="k">Native Context</div><div class="v sm">' + esc(mp.native_context_len ? fmtNum(mp.native_context_len, 0) + ' tok' : '—') + '</div></div>' +
      '<div class="stat-item"><div class="k">Detected Drafter</div><div class="v sm">' + esc(mp.drafter || "none") + '</div></div>';
    const decs = Array.isArray(data.decisions) ? data.decisions : [];
    document.getElementById("ctrl-decisions-tbody").innerHTML = decs.length
      ? decs.map(d => '<tr><td class="mono">' + esc(d.flag) + '</td><td class="mono">' + esc(d.value) + '</td><td>' + esc(d.reason) + '</td></tr>').join("")
      : '<tr><td colspan="3" style="color:var(--muted)">Default safe configuration</td></tr>';
    const warns = Array.isArray(data.warnings) ? data.warnings : [];
    document.getElementById("ctrl-warnings-box").innerHTML = warns.map(w => '<div class="banner show" style="margin-bottom:6px">' + esc(w) + '</div>').join("");
    document.getElementById("ctrl-cli-preview").textContent = data.cli_preview || "";
    const launchBtn = document.getElementById("ctrl-launch-btn");
    if (data.control_enabled === false) {
      launchBtn.disabled = true;
      launchBtn.title = "Control launch is disabled (e.g. multi-rank TP)";
    } else {
      launchBtn.disabled = false;
      launchBtn.title = "";
    }
  }

  function schedulePreview(){
    if (ctrlPreviewTimer) clearTimeout(ctrlPreviewTimer);
    ctrlPreviewTimer = setTimeout(fetchControlPreview, 180);
  }

  function buildControlPayload(){
    if (ctrlMode === "expert") return readExpertFormPayload();
    return {
      model_path: ctrlSelectedModel,
      mode: "auto",
      ssd_cache_dir: String(document.getElementById("ex-ssd-dir").value || "").trim(),
      ssd_cache_gb: Number(document.getElementById("ex-ssd-gb").value) || 0
    };
  }

  async function fetchControlPreview(){
    if (!ctrlSelectedModel) return;
    try {
      const payload = buildControlPayload();
      const r = await fetch("/api/control/preview", {
        method: "POST",
        headers: localAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(payload)
      });
      const j = await r.json();
      if (!r.ok) {
        setCtrlBanner((j.error && j.error.message) || j.error || ("Preview error HTTP " + r.status), "err");
        return;
      }
      setCtrlBanner("", "");
      renderPreviewData(j);
    } catch (e) {
      setCtrlBanner("Preview request failed: " + e.message, "err");
    }
  }

  async function loadControlPlane(){
    try {
      const [mr, cr] = await Promise.all([
        fetch("/api/models/local", { headers: localAuthHeaders() }),
        fetch("/api/config", { headers: localAuthHeaders() })
      ]);
      if (!mr.ok || !cr.ok) {
        const msg = mr.status === 401 || cr.status === 401
          ? "Control plane requires Bearer API key (configure Local Node key in Settings)."
          : "Control plane unavailable (HTTP " + mr.status + "/" + cr.status + ").";
        setCtrlBanner(msg, "err");
        return;
      }
      const mj = await mr.json();
      const cj = await cr.json();
      setCtrlBanner("", "");
      ctrlRoots = Array.isArray(mj.models_dirs) ? mj.models_dirs : [];
      ctrlModels = Array.isArray(mj.models) ? mj.models : [];
      ctrlActiveConfig = cj.current || null;
      ctrlRecommendedConfig = cj.recommended || null;
      if (!ctrlSelectedModel || !ctrlModels.some(m => m.path === ctrlSelectedModel)) {
        ctrlSelectedModel = cj.active_model || (ctrlModels[0] ? ctrlModels[0].path : "");
      }
      if (!ctrlLoadedOnce) {
        ctrlLoadedOnce = true;
        applyConfigToExpertForm(ctrlActiveConfig || ctrlRecommendedConfig);
        setCtrlMode(cj.mode === "expert" ? "expert" : "auto");
      }
      renderLocalModels();
      renderPreviewData(cj);
      renderLabHistory();
    } catch (e) {
      setCtrlBanner("Failed to load control plane: " + e.message, "err");
    }
  }

  document.getElementById("ctrl-refresh-btn").addEventListener("click", loadControlPlane);
  document.getElementById("ctrl-model-search").addEventListener("input", renderLocalModels);
  document.getElementById("ctrl-format-filter").addEventListener("change", renderLocalModels);
  document.getElementById("ctrl-model-grid").addEventListener("click", function(ev){
    const card = ev.target.closest(".model-card[data-model-path]");
    if (!card) return;
    ctrlSelectedModel = card.getAttribute("data-model-path");
    renderLocalModels();
    fetchControlPreview();
  });
  document.getElementById("ctrl-mode-auto").addEventListener("click", () => setCtrlMode("auto"));
  document.getElementById("ctrl-mode-expert").addEventListener("click", () => setCtrlMode("expert"));

  document.getElementById("ex-seq-pills").addEventListener("click", function(ev){
    const b = ev.target.closest("button[data-seq]");
    if (!b) return;
    document.getElementById("ex-max-seq").value = b.getAttribute("data-seq");
    syncSeqPills();
    schedulePreview();
  });

  document.getElementById("ctrl-expert-panel").addEventListener("input", function(){
    syncSeqPills();
    updateLossyBadge();
    schedulePreview();
  });
  document.getElementById("ctrl-expert-panel").addEventListener("change", function(){
    syncSeqPills();
    updateLossyBadge();
    schedulePreview();
  });

  document.querySelectorAll(".preset-btn[data-preset]").forEach(btn => {
    btn.addEventListener("click", function(){
      const p = btn.getAttribute("data-preset");
      const base = Object.assign({}, ctrlActiveConfig || ctrlRecommendedConfig || {});
      base.mode = "expert";
      if (p === "quality") {
        Object.assign(base, { max_seq_len: 32768, kv_dtype: "bf16", prefill_mode: "exact", tc_dtype: "bf16", moe_tc_dtype: "bf16", head_screen: "off", fast_fp8: false, hicache_ram_gb: -1, default_temp: 0.0 });
      } else if (p === "balanced") {
        Object.assign(base, { max_seq_len: 65536, max_slots: 4, max_chunk: 2048, kv_dtype: "fp8", prefill_mode: "exact", tc_dtype: "bf16", moe_tc_dtype: "fp16", head_screen: "offload", head_screen_bits: 6, hybrid_cpu_miss: true, hicache_ram_gb: -1, fast_fp8: false });
      } else if (p === "speed") {
        Object.assign(base, { max_seq_len: 65536, max_chunk: 2048, kv_dtype: "fp8", prefill_mode: "fast", tc_dtype: "fp16", moe_tc_dtype: "fp16", head_screen: "offload", head_screen_bits: 6, hybrid_cpu_miss: true, spec_ngram: true, hicache_ram_gb: -1 });
      } else if (p === "lowvram") {
        Object.assign(base, { max_seq_len: 65536, max_slots: 1, max_chunk: 2048, kv_dtype: "fp8", low_mem: true, disable_vision: true, head_screen: "offload", head_screen_bits: 6, hybrid_cpu_miss: true, hicache_ram_gb: -1 });
      } else if (p === "longctx") {
        Object.assign(base, { max_seq_len: 131072, max_slots: 1, max_chunk: 2048, kv_dtype: "fp8", low_mem: true, disable_vision: true, head_screen: "offload", head_screen_bits: 6, hybrid_cpu_miss: true, hicache_ram_gb: -1 });
      }
      applyConfigToExpertForm(base);
      schedulePreview();
    });
  });

  document.getElementById("ctrl-load-rec-btn").addEventListener("click", function(){
    if (ctrlRecommendedConfig) { applyConfigToExpertForm(ctrlRecommendedConfig); schedulePreview(); }
  });
  document.getElementById("ctrl-load-cur-btn").addEventListener("click", function(){
    if (ctrlActiveConfig) { applyConfigToExpertForm(ctrlActiveConfig); schedulePreview(); }
  });
  document.getElementById("ctrl-copy-cli-btn").addEventListener("click", function(){
    const txt = document.getElementById("ctrl-cli-preview").textContent || "";
    if (navigator.clipboard && txt) navigator.clipboard.writeText(txt);
  });

  document.getElementById("ctrl-launch-btn").addEventListener("click", async function(){
    if (!ctrlSelectedModel) return;
    const btn = document.getElementById("ctrl-launch-btn");
    btn.disabled = true;
    const payload = buildControlPayload();
    setCtrlBanner("Relaunching WarpGrid with selected model and parameters…", "");
    try {
      const r = await fetch("/api/control/launch", {
        method: "POST",
        headers: localAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(payload)
      });
      const j = await r.json();
      if (!r.ok) {
        setCtrlBanner((j.error && j.error.message) || j.error || ("Launch rejected HTTP " + r.status), "err");
        btn.disabled = false;
        return;
      }
      setCtrlBanner("Server accepted relaunch (" + j.mode + "). Waiting for model reload on /health…", "");
      // Poll /health until new server is ready (up to 180s)
      const deadline = Date.now() + 180000;
      await new Promise(res => setTimeout(res, 1500));
      while (Date.now() < deadline) {
        try {
          const hr = await fetch("/health", { cache: "no-store" });
          if (hr.ok) {
            ctrlLoadedOnce = false;
            await loadControlPlane();
            setCtrlBanner("WarpGrid relaunched successfully with the new configuration!", "ok");
            btn.disabled = false;
            return;
          }
        } catch(_){}
        await new Promise(res => setTimeout(res, 1000));
      }
      setCtrlBanner("Timed out waiting for server /health after relaunch. Check server logs.", "err");
    } catch (e) {
      setCtrlBanner("Launch error: " + e.message, "err");
    }
    btn.disabled = false;
  });

  // --- Built-in Expert Benchmark & A/B Test Lab ---
  document.getElementById("lab-workload").addEventListener("change", function(ev){
    document.getElementById("lab-custom-wrap").style.display = ev.target.value === "custom" ? "" : "none";
  });

  function buildLabMessages(kind){
    if (kind === "code") {
      return [{ role: "user", content: "Write a clean, lock-free C++20 SPSC ring buffer with power-of-two capacity and brief complexity notes." }];
    }
    if (kind === "reasoning") {
      return [{ role: "user", content: "A GPU has 6 GiB VRAM and 64 GiB DDR5 RAM. A 35B MoE model uses 16 GiB weights (3B active) and 131K FP8 KV cache uses 1.8 GiB. Explain step-by-step how to partition VRAM, DDR5, and NVMe for maximum decode tok/s and minimum TTFT." }];
    }
    if (kind === "longprefill") {
      const block = "WarpGrid distributed inference telemetry specification: KV block size 16 tokens, FP8 E4M3 per-head dynamic scales, DeltaNet recurrent boundary snapshots, async pinned DMA ring.\n";
      return [
        { role: "system", content: block.repeat(95) },
        { role: "user", content: "Summarize the 4 architectural components listed in the specification in 4 crisp bullet points." }
      ];
    }
    const custom = (document.getElementById("lab-custom-prompt").value || "").trim();
    return [{ role: "user", content: custom || "Explain Mixture-of-Experts (MoE) inference bottlenecks in 3 concise sentences." }];
  }

  function currentConfigSignature(){
    const snap = lastSnapshots["local"] || {};
    const mName = (snap.data && snap.data.model) || (ctrlSelectedModel ? ctrlSelectedModel.split(/[\\/]/).pop() : "active");
    const c = ctrlActiveConfig || {};
    const parts = [mName];
    if (c.max_seq_len) parts.push(Math.round(c.max_seq_len / 1024) + "K");
    if (c.kv_dtype) parts.push(c.kv_dtype);
    if (c.prefill_mode && c.prefill_mode !== "exact") parts.push("pf=" + c.prefill_mode);
    if (c.head_screen && c.head_screen !== "off") parts.push("scr=" + c.head_screen);
    if (c.hybrid_cpu_miss) parts.push("cpu-miss");
    if (c.spec_ngram) parts.push("ngram");
    if (c.hicache_ram_gb === 0) parts.push("hicache=off");
    return parts.join(" · ");
  }

  async function runSingleStreamProbe(messages, maxTokens, temp, signal, outEl){
    const t0 = performance.now();
    let ttftMs = 0;
    let text = "";
    let usage = null;
    let chunks = 0;
    const r = await fetch("/v1/chat/completions", {
      method: "POST",
      signal,
      headers: localAuthHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        model: (lastSnapshots["local"] && lastSnapshots["local"].data && lastSnapshots["local"].data.model) || "default",
        messages,
        max_tokens: maxTokens,
        temperature: temp,
        stream: true,
        stream_options: { include_usage: true }
      })
    });
    if (!r.ok) throw new Error("HTTP " + r.status + ": " + (await r.text()).slice(0, 200));
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line.startsWith("event:") && line.slice(6).trim() === "error") {
          throw new Error("SSE error event received from server");
        }
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const obj = JSON.parse(payload);
          if (obj.error) {
            throw new Error(obj.error.message || obj.error.type || "server error in SSE stream");
          }
          if (obj.usage) usage = obj.usage;
          const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (delta) {
            const piece = (delta.content || "") + (delta.reasoning_content || "");
            if (piece) {
              if (!ttftMs) ttftMs = performance.now() - t0;
              chunks++;
              text += piece;
              if (outEl) outEl.textContent = text;
            }
          }
        } catch(e){ if (e.message && !e.message.startsWith("Unexpected")) throw e; }
      }
    }
    const wallMs = performance.now() - t0;
    const promptTok = (usage && usage.prompt_tokens) || 0;
    const cachedTok = (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0;
    const genTok = (usage && usage.completion_tokens) || chunks;
    const decMs = Math.max(1, wallMs - (ttftMs || wallMs));
    const tps = genTok > 1 ? ((genTok - 1) / (decMs / 1000)) : (genTok / (wallMs / 1000));
    return { ttftMs: ttftMs || wallMs, wallMs, promptTok, cachedTok, genTok, tps, text };
  }

  function renderLabHistory(){
    const tb = document.getElementById("lab-history-tbody");
    if (!labRuns.length) {
      tb.innerHTML = '<tr><td colspan="8" style="color:var(--muted)">No benchmark runs yet. Run a test, tweak Expert parameters, relaunch, and compare deltas here.</td></tr>';
      return;
    }
    const base = labRuns.find(r => r.id === labBaseId) || labRuns[0];
    const fmtDelta = (val, ref, lowerIsBetter) => {
      if (!ref || !val || val === ref) return "";
      const pct = ((val - ref) / ref) * 100;
      const good = lowerIsBetter ? (pct < 0) : (pct > 0);
      const sign = pct > 0 ? "+" : "";
      return ' <span class="' + (good ? 'delta-good' : 'delta-bad') + '">(' + sign + pct.toFixed(1) + '%)</span>';
    };
    tb.innerHTML = labRuns.map(r => {
      const isBase = base && r.id === base.id;
      const ttftDelta = (!isBase && base) ? fmtDelta(r.ttftMs, base.ttftMs, true) : "";
      const tpsDelta = (!isBase && base) ? fmtDelta(r.tps, base.tps, false) : "";
      return '<tr>' +
        '<td class="mono">' + esc(fmtTime(r.ts)) + '</td>' +
        '<td class="mono">' + esc(r.sig) + '</td>' +
        '<td>' + esc(r.workload) + '</td>' +
        '<td class="mono">' + esc(fmtDurationMs(r.ttftMs)) + ttftDelta + '</td>' +
        '<td class="mono">' + esc(fmtNum(r.tps, 2)) + ' tok/s' + tpsDelta + '</td>' +
        '<td class="mono">' + esc(r.cachedTok + ' / ' + r.promptTok) + '</td>' +
        '<td class="mono">' + esc(fmtDurationMs(r.wallMs)) + '</td>' +
        '<td>' + (isBase ? '<span class="tag acc">BASE</span>' : '<button type="button" class="qpill" data-pin-base="' + esc(r.id) + '">Set Base</button>') + '</td>' +
      '</tr>';
    }).join("");
  }

  document.getElementById("lab-history-tbody").addEventListener("click", function(ev){
    const id = ev.target.getAttribute("data-pin-base");
    if (id) { labBaseId = id; saveLabRuns(); renderLabHistory(); }
  });
  document.getElementById("lab-clear-btn").addEventListener("click", function(){
    labRuns = []; labBaseId = null; saveLabRuns(); renderLabHistory();
  });
  document.getElementById("lab-export-btn").addEventListener("click", function(){
    const blob = new Blob([JSON.stringify({ exported_at: new Date().toISOString(), baseline_id: labBaseId, runs: labRuns }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "warpgrid-expert-ab-results.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById("lab-stop-btn").addEventListener("click", function(){
    if (labAbort) labAbort.abort();
  });

  document.getElementById("lab-run-btn").addEventListener("click", async function(){
    const runBtn = document.getElementById("lab-run-btn");
    const stopBtn = document.getElementById("lab-stop-btn");
    const outEl = document.getElementById("lab-output");
    const workload = document.getElementById("lab-workload").value;
    const maxTok = Math.max(16, Math.min(1024, parseInt(document.getElementById("lab-max-tokens").value, 10) || 128));
    const temp = Math.max(0, Math.min(2, Number(document.getElementById("lab-temp").value) || 0));
    labAbort = new AbortController();
    runBtn.disabled = true;
    stopBtn.style.display = "";
    outEl.textContent = "Running benchmark…";
    try {
      const sig = currentConfigSignature();
      if (workload === "hicache") {
        const prefix = "WarpGrid SPEC-23 3-Tier HiCache benchmark context block with unique token diversity #" + (Date.now() % 10000) + ". " +
          "Tier-1 VRAM serves active slots; Tier-2 pinned host DDR5 stores FP8 KV blocks and DeltaNet boundary snapshots; Tier-3 NVMe persists across restarts.\n";
        const sys = prefix.repeat(55);
        outEl.textContent = "[Turn 1 — Cold Prefill] Running…";
        const r1 = await runSingleStreamProbe([
          { role: "system", content: sys },
          { role: "user", content: "List the 3 tiers in one sentence." }
        ], Math.min(maxTok, 64), temp, labAbort.signal, outEl);
        labRuns.unshift({ id: "r-" + Date.now() + "-1", ts: Date.now(), sig, workload: "hicache (cold)", ...r1 });
        outEl.textContent = "[Turn 2 — Warm HiCache Hit] Running…";
        const r2 = await runSingleStreamProbe([
          { role: "system", content: sys },
          { role: "user", content: "Which tier survives restarts?" }
        ], Math.min(maxTok, 64), temp, labAbort.signal, outEl);
        labRuns.unshift({ id: "r-" + Date.now() + "-2", ts: Date.now(), sig, workload: "hicache (warm)", ...r2 });
        if (!labBaseId) labBaseId = labRuns[1].id;
        document.getElementById("lab-kpi-ttft").textContent = fmtDurationMs(r1.ttftMs) + " → " + fmtDurationMs(r2.ttftMs);
        document.getElementById("lab-kpi-tps").textContent = fmtNum(r2.tps, 2) + " tok/s";
        document.getElementById("lab-kpi-cache").textContent = r2.cachedTok + " / " + r2.promptTok;
        document.getElementById("lab-kpi-wall").textContent = fmtDurationMs(r2.wallMs) + " (" + r2.genTok + " tok)";
      } else {
        const res = await runSingleStreamProbe(buildLabMessages(workload), maxTok, temp, labAbort.signal, outEl);
        const rec = { id: "r-" + Date.now(), ts: Date.now(), sig, workload, ...res };
        labRuns.unshift(rec);
        if (!labBaseId) labBaseId = rec.id;
        document.getElementById("lab-kpi-ttft").textContent = fmtDurationMs(res.ttftMs);
        document.getElementById("lab-kpi-tps").textContent = fmtNum(res.tps, 2) + " tok/s";
        document.getElementById("lab-kpi-cache").textContent = res.cachedTok + " / " + res.promptTok;
        document.getElementById("lab-kpi-wall").textContent = fmtDurationMs(res.wallMs) + " (" + res.genTok + " tok)";
      }
      saveLabRuns();
      renderLabHistory();
    } catch (e) {
      outEl.textContent = (e.name === "AbortError") ? "Benchmark cancelled." : ("Benchmark error: " + e.message);
    }
    labAbort = null;
    runBtn.disabled = false;
    stopBtn.style.display = "none";
  });

  document.getElementById("node-select").addEventListener("change", function(ev){
    selectedNodeId = ev.target.value;
    lastMetricsRaw = "";
    lastMetricsError = "";
    renderMetricsText();
    renderAll();
    if (document.getElementById("view-metrics").classList.contains("active")) fetchMetricsText();
  });

  document.getElementById("pause-btn").addEventListener("click", function(ev){
    paused = !paused;
    ev.target.textContent = paused ? "Resume" : "Pause";
    restartTimer();
  });

  document.getElementById("log-filter").addEventListener("input", renderAll);
  document.getElementById("metrics-filter").addEventListener("input", renderMetricsText);
  document.getElementById("copy-metrics-btn").addEventListener("click", function(){
    if (navigator.clipboard && lastMetricsRaw) navigator.clipboard.writeText(lastMetricsRaw);
  });

  document.getElementById("window-select").value = String(windowMin);
  document.getElementById("window-select").addEventListener("change", function(ev){
    const val = parseInt(ev.target.value, 10);
    if ([1, 5, 15, 30, 60].includes(val)) {
      windowMin = val;
      try { localStorage.setItem(WIN_KEY, String(windowMin)); } catch(_){}
      renderAll();
    }
  });

  document.getElementById("poll-select").value = String(pollMs);
  document.getElementById("poll-select").addEventListener("change", function(ev){
    pollMs = parseInt(ev.target.value, 10) || 1000;
    try { localStorage.setItem(POLL_KEY, String(pollMs)); } catch(_){}
    restartTimer();
  });

  document.getElementById("export-btn").addEventListener("click", function(){
    const blob = new Blob([JSON.stringify({ exported_at: new Date().toISOString(), snapshots: lastSnapshots }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "warpgrid-observability-snapshot.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById("add-node-form").addEventListener("submit", function(ev){
    ev.preventDefault();
    const name = document.getElementById("new-node-name").value.trim();
    const url = document.getElementById("new-node-url").value.trim().replace(/\/+$/,"");
    const apiKey = document.getElementById("new-node-key").value.trim();
    if (!name || !url) return;
    nodes.push({ id: "node-" + Date.now(), name, url, apiKey });
    saveNodes();
    rebuildNodeSelect();
    ev.target.reset();
    restartTimer();
  });

  document.getElementById("cfg-nodes-tbody").addEventListener("click", function(ev){
    const delId = ev.target.getAttribute("data-del-node");
    if (delId) {
      nodes = nodes.filter(n => n.id !== delId);
      delete lastSnapshots[delId];
      saveNodes();
      rebuildNodeSelect();
      renderAll();
      return;
    }
    const editId = ev.target.getAttribute("data-edit-key");
    if (editId) {
      const node = nodes.find(n => n.id === editId);
      if (!node) return;
      const next = window.prompt("Enter Bearer API key for " + node.name + " (leave blank to clear):", node.apiKey || "");
      if (next !== null) {
        node.apiKey = next.trim();
        saveNodes();
        renderCfgNodes();
        restartTimer();
      }
    }
  });

  rebuildNodeSelect();
  restartTimer();
})();
</script>
</body>
</html>
)WG_DASH";

}
