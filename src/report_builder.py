"""Module 6b: Generate self-contained report.html with inlined Mine + Pro JSON (zero D&D)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def _safe_embed_json(obj: Any) -> str:
    """Serialize JSON safely for inline <script type='application/json'> tags."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def build_report_html(
    analysis_data: Dict[str, Any],
    pro_template: Optional[Dict[str, Any]] = None,
    output_html_path: Optional[str | Path] = None,
) -> str:
    """Build a zero-dependency single-file interactive HTML report with embedded JSON data."""
    meta = analysis_data.get("meta", {})
    clip_id = meta.get("clip_id", "hockey_clip")
    mine_json = _safe_embed_json(analysis_data)
    pro_json = _safe_embed_json(pro_template or {})

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{clip_id} — ホッケー動作解析レポート</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230e2433'/%3E%3Cpath d='M6 23h11c3 0 5-2 5.7-5L26 6' fill='none' stroke='%2322d3ee' stroke-width='3' stroke-linecap='round'/%3E%3Ccircle cx='11' cy='18' r='3' fill='%234ade80'/%3E%3C/svg%3E" />
  <style>
    :root {{
      --bg: #0b0f14; --surface: #121821; --elev: #19222f; --inp: #0d121a;
      --border: rgba(255,255,255,0.09); --border-hi: rgba(255,255,255,0.18);
      --text: #f1f5f9; --sub: #94a3b8; --muted: #64748b;
      --mine: #22d3ee; --pro: #fb923c; --puck: #4ade80;
      --ok: #34d399; --ok-bg: rgba(52,211,153,0.13);
      --warn: #fbbf24; --warn-bg: rgba(251,191,36,0.14);
      --crit: #f87171; --crit-bg: rgba(248,113,113,0.15);
      --sans: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Yu Gothic UI", "Segoe UI", sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.45; }}
    .mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
    header {{
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
      padding: 12px 18px; background: var(--surface); border-bottom: 1px solid var(--border);
    }}
    .title {{ font-size: 16px; font-weight: 800; }}
    .sub {{ font-size: 11.5px; color: var(--sub); display: flex; gap: 8px; flex-wrap: wrap; margin-top: 2px; }}
    .pill {{ font-size: 11px; padding: 2px 8px; border-radius: 6px; background: var(--elev); border: 1px solid var(--border); color: var(--sub); }}
    .warn-banner {{
      margin: 12px 18px 0; padding: 10px 14px; border-radius: 10px;
      background: var(--warn-bg); border: 1px solid rgba(251,191,36,0.35); color: var(--warn); font-size: 12.5px; font-weight: 600;
    }}
    main {{
      display: grid; grid-template-columns: minmax(0, 1fr) 370px; gap: 14px;
      padding: 14px 18px 20px; max-width: 1580px; margin: 0 auto;
    }}
    .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }}
    .p-head {{
      display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
      padding: 10px 14px; border-bottom: 1px solid var(--border);
    }}
    .p-title {{ font-size: 13px; font-weight: 700; }}
    .seg {{ display: inline-flex; background: var(--inp); border: 1px solid var(--border); border-radius: 7px; padding: 2px; gap: 2px; }}
    .seg button {{ border: none; background: transparent; color: var(--sub); font-size: 12px; font-weight: 700; padding: 5px 10px; border-radius: 5px; cursor: pointer; }}
    .seg button.active {{ background: var(--elev); color: var(--text); }}
    .btn {{
      border: 1px solid var(--border-hi); background: var(--elev); color: var(--text);
      padding: 6px 11px; border-radius: 7px; font-size: 12px; font-weight: 700; cursor: pointer;
    }}
    .btn:hover {{ background: #243042; }}
    .btn-primary {{ background: #0891b2; border-color: #06b6d4; color: #fff; }}
    .stage {{ position: relative; height: clamp(300px, 52vh, 460px); background: #070a0f; }}
    .stage canvas {{ width: 100%; height: 100%; display: block; }}
    .hud {{
      position: absolute; top: 10px; right: 10px; padding: 7px 10px; border-radius: 8px;
      background: rgba(11,15,20,0.84); border: 1px solid var(--border); font-size: 11.5px; color: var(--sub);
      display: flex; flex-direction: column; gap: 3px; min-width: 145px; pointer-events: none;
    }}
    .hud div {{ display: flex; justify-content: space-between; gap: 10px; }}
    .hud strong {{ color: var(--text); }}
    .badge-tl {{
      position: absolute; top: 10px; left: 10px; padding: 4px 9px; border-radius: 6px;
      background: rgba(11,15,20,0.84); border: 1px solid var(--border); font-size: 11.5px; font-weight: 700;
    }}
    .transport {{ padding: 10px 14px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }}
    input[type="range"].tl {{ width: 100%; accent-color: var(--mine); cursor: pointer; }}
    .t-row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
    .t-grp {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
    .chart-wrap {{ padding: 10px 14px 14px; }}
    .chart-box {{ height: 185px; background: #090d13; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
    #chart {{ width: 100%; height: 100%; display: block; cursor: crosshair; }}
    .chart-foot {{ display: flex; justify-content: space-between; margin-top: 7px; font-size: 11.5px; color: var(--sub); }}
    .kpis {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 12px 14px; }}
    .kpi {{ background: var(--inp); border: 1px solid var(--border); border-radius: 10px; padding: 9px 10px; }}
    .kpi-l {{ font-size: 11px; color: var(--sub); }}
    .kpi-v {{ font-size: 19px; font-weight: 800; margin-top: 2px; }}
    .kpi-p {{ font-size: 11px; color: var(--pro); }}
    .diffs {{ display: flex; flex-direction: column; gap: 8px; padding: 0 14px 14px; max-height: 460px; overflow-y: auto; }}
    .diff {{
      text-align: left; width: 100%; background: var(--inp); border: 1px solid var(--border);
      border-left: 3px solid var(--ok); border-radius: 10px; padding: 9px 11px; cursor: pointer;
    }}
    .diff.warn {{ border-left-color: var(--warn); }}
    .diff.critical {{ border-left-color: var(--crit); }}
    .diff:hover {{ background: var(--elev); }}
    .d-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
    .d-name {{ font-size: 12.5px; font-weight: 700; color: var(--text); }}
    .sev {{ font-size: 10px; font-weight: 800; padding: 2px 7px; border-radius: 999px; }}
    .sev.ok {{ background: var(--ok-bg); color: var(--ok); }}
    .sev.warn {{ background: var(--warn-bg); color: var(--warn); }}
    .sev.critical {{ background: var(--crit-bg); color: var(--crit); }}
    .d-msg {{ font-size: 12px; color: #cbd5e1; margin-bottom: 5px; }}
    .d-foot {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }}
    .jump {{ color: var(--mine); font-weight: 700; }}
    .left-col {{ display: flex; flex-direction: column; gap: 14px; }}
    @media (max-width: 980px) {{ main {{ grid-template-columns: 1fr; padding: 10px; }} }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">🏒 {clip_id} — 自動解析レポート</div>
      <div class="sub" id="meta-pills"></div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button class="btn" id="btn-dl-json" type="button">data.json を保存 (PWA互換)</button>
      <a class="btn btn-primary" style="text-decoration:none;" target="_blank" rel="noopener"
         href="https://colab.research.google.com/github/kentotanaka22209/hockey-motion-auto-colab/blob/main/run_all.ipynb">
        Colab (run_all.ipynb) を開く
      </a>
    </div>
  </header>

  <div class="warn-banner" id="manual-fix-banner" hidden></div>

  <main>
    <div class="left-col">
      <section class="panel">
        <div class="p-head">
          <div class="seg" id="mode-seg">
            <button type="button" class="active" data-mode="overlay">Overlay 骨格比較</button>
            <button type="button" data-mode="sbs">Side-by-Side 同期</button>
          </div>
          <div class="t-grp">
            <button type="button" class="btn" id="btn-dtw">DTW同期: ON</button>
            <label style="font-size:11.5px;color:var(--sub);display:flex;align-items:center;gap:6px;">
              ズレ <input type="range" id="offset" min="-30" max="30" value="0" style="width:80px;accent-color:var(--pro);" />
              <span class="mono" id="offset-val" style="color:var(--pro);min-width:28px;">0f</span>
            </label>
          </div>
        </div>
        <div class="stage">
          <canvas id="stage-canvas"></canvas>
          <div class="badge-tl"><span style="color:var(--mine)">● 自分</span> vs <span style="color:var(--pro)">● プロ</span></div>
          <div class="hud mono">
            <div><span>膝 L/R</span><strong id="hud-knee">--</strong></div>
            <div><span>プロ膝</span><strong id="hud-pknee" style="color:var(--pro)">--</strong></div>
            <div><span>上体前傾</span><strong id="hud-lean">--</strong></div>
            <div><span>パックX</span><strong id="hud-puck" style="color:var(--puck)">--</strong></div>
            <div><span>視線</span><strong id="hud-head">--</strong></div>
          </div>
        </div>
        <div class="transport">
          <input type="range" class="tl" id="slider" min="0" max="1" value="0" />
          <div class="t-row">
            <div class="t-grp">
              <button type="button" class="btn btn-primary" id="btn-play">▶ 再生</button>
              <button type="button" class="btn" id="btn-prev">◀ -1f</button>
              <button type="button" class="btn" id="btn-next">+1f ▶</button>
              <span class="mono" style="font-size:12px;color:var(--sub);"><strong id="tc-f" style="color:var(--text)">0</strong>/<span id="tc-n">0</span>f</span>
            </div>
            <div class="seg" id="speed-seg">
              <button type="button" data-sp="0.25">0.25x</button>
              <button type="button" data-sp="0.5" class="active">0.5x</button>
              <button type="button" data-sp="1">1.0x</button>
            </div>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="p-head">
          <div class="p-title">時系列波形グラフ（クリック／ドラッグでフレーム移動）</div>
          <div class="seg" id="metric-seg">
            <button type="button" class="active" data-m="knee">膝角</button>
            <button type="button" data-m="puck_x">パックX</button>
            <button type="button" data-m="torso_lean">上体前傾</button>
            <button type="button" data-m="shin">すね傾き</button>
            <button type="button" data-m="head_pitch">ルックアップ</button>
          </div>
        </div>
        <div class="chart-wrap">
          <div class="chart-box"><canvas id="chart"></canvas></div>
          <div class="chart-foot">
            <span><span style="color:var(--mine)">━</span> 自分 &nbsp; <span style="color:var(--pro)">╌</span> プロ (DTW同期)</span>
            <span class="mono" id="chart-val">--</span>
          </div>
        </div>
      </section>
    </div>

    <aside class="panel">
      <div class="p-head">
        <div class="p-title">メトリクスサマリー &amp; 差分診断</div>
        <span class="pill" id="pro-id-pill">Pro</span>
      </div>
      <div class="kpis" id="kpis"></div>
      <div class="diffs" id="diffs"></div>
    </aside>
  </main>

  <script id="embedded-mine" type="application/json">{mine_json}</script>
  <script id="embedded-pro" type="application/json">{pro_json}</script>
  <script>
    (() => {{
      const MINE = JSON.parse(document.getElementById("embedded-mine").textContent);
      const PRO = JSON.parse(document.getElementById("embedded-pro").textContent);
      const EDGES = [
        ["l_shoulder","r_shoulder"],["l_shoulder","l_hip"],["r_shoulder","r_hip"],["l_hip","r_hip"],
        ["l_shoulder","l_elbow"],["l_elbow","l_wrist"],["r_shoulder","r_elbow"],["r_elbow","r_wrist"],
        ["l_hip","l_knee"],["l_knee","l_ankle"],["l_ankle","l_foot"],
        ["r_hip","r_knee"],["r_knee","r_ankle"],["r_ankle","r_foot"],
        ["l_ear","l_eye"],["l_eye","nose"],["nose","r_eye"],["r_eye","r_ear"]
      ];
      const STICK = [["stick_top","stick_mid"],["stick_mid","blade_heel"],["blade_heel","blade_toe"]];

      const st = {{ mode: "overlay", metric: "knee", f: 0, playing: false, speed: 0.5, dtw: true, offset: 0, lastMs: 0, acc: 0 }};
      const frames = MINE.frames || [];
      const proFrames = PRO.frames || [];
      const align = MINE.comparison?.dtw_align_map || [];
      const fps = MINE.meta?.fps || 30;

      const stageCanvas = document.getElementById("stage-canvas");
      const chartCanvas = document.getElementById("chart");
      const slider = document.getElementById("slider");
      slider.max = Math.max(0, frames.length - 1);
      document.getElementById("tc-n").textContent = frames.length;

      // Render meta pills & manual-fix banner
      const m = MINE.meta || {{}};
      const techJa = {{ stickhandling: "ハンドリング", forward_stride: "フォワードストライド", crossover: "クロスオーバー" }}[m.technique] || m.technique;
      const pills = [
        `種目: ${{techJa}}`,
        `アングル: ${{m.camera_angle === "side" ? "横" : "正面"}}`,
        `利き手: ${{m.handedness === "left" ? "左" : "右"}}${{m.mirrored ? " (自動反転)" : ""}}`,
        `環境: ${{m.surface === "ice" ? "氷上" : "インライン"}}`,
        `${{fps}}fps · ${{frames.length}}f`
      ];
      document.getElementById("meta-pills").innerHTML = pills.map(t => `<span class="pill">${{t}}</span>`).join("");
      document.getElementById("pro-id-pill").textContent = PRO.meta?.clip_id || "Pro";

      if (m.needs_manual_fix) {{
        const b = document.getElementById("manual-fix-banner");
        b.hidden = false;
        b.textContent = `⚠ 自動ロック注意: ${{m.manual_fix_reason || "骨格比較のみで出力しました"}}（必要な場合は run_all.ipynb のセル4で手動補正できます）`;
      }}

      // Render KPIs & diffs
      const ms = MINE.summary || {{}}, ps = PRO.summary || {{}};
      const kpis = [];
      const addK = (l, v, p, fn) => {{ if (v != null) kpis.push({{ l, v: fn(v), p: p != null ? "プロ " + fn(p) : "" }}); }};
      addK("平均 膝屈曲角", ms.avg_knee_angle, ps.avg_knee_angle, v => v.toFixed(1) + "°");
      if (m.technique === "stickhandling") {{
        addK("ルックアップ率", ms.look_up_ratio, ps.look_up_ratio, v => Math.round(v * 100) + "%");
        addK("パック可動幅", ms.puck_zone_width, ps.puck_zone_width, v => v.toFixed(2) + "x");
        addK("切り返しテンポ", ms.dribble_hz, ps.dribble_hz, v => v.toFixed(2) + " Hz");
      }} else {{
        addK("上体前傾角", ms.avg_torso_lean_deg, ps.avg_torso_lean_deg, v => v.toFixed(1) + "°");
        addK("すね傾き", ms.avg_shin_angle_deg, ps.avg_shin_angle_deg, v => v.toFixed(1) + "°");
        addK("重心上下動", ms.hip_vertical_std, ps.hip_vertical_std, v => v.toFixed(3));
      }}
      document.getElementById("kpis").innerHTML = kpis.slice(0, 4).map(k =>
        `<div class="kpi"><div class="kpi-l">${{k.l}}</div><div class="kpi-v mono">${{k.v}}</div><div class="kpi-p mono">${{k.p}}</div></div>`
      ).join("");

      const sevJa = {{ critical: "要改善", warn: "注意", ok: "良好" }};
      const diffsEl = document.getElementById("diffs");
      diffsEl.innerHTML = (MINE.comparison?.diffs || []).map(d => {{
        const wf = Math.max(0, Math.min(frames.length - 1, d.worst_frame ?? 0));
        return `<button class="diff ${{d.severity || "ok"}}" data-jump="${{wf}}">
          <div class="d-top"><span class="d-name">${{d.label || d.metric}}</span><span class="sev ${{d.severity || "ok"}}">${{sevJa[d.severity] || "確認"}}</span></div>
          <div class="d-msg">${{d.message}}</div>
          <div class="d-foot mono"><span>自分:${{d.mine ?? "-"}} / プロ:${{d.pro ?? "-"}}</span><span class="jump">F${{wf}} へジャンプ →</span></div>
        </button>`;
      }}).join("");
      diffsEl.querySelectorAll(".diff").forEach(b => b.addEventListener("click", () => {{
        setPlay(false); st.f = Number(b.dataset.jump) || 0; render();
      }}));

      function getProIdx(i) {{
        if (!proFrames.length) return 0;
        const base = st.dtw && align.length > i ? align[i] : Math.round((i / Math.max(1, frames.length - 1)) * (proFrames.length - 1));
        return Math.max(0, Math.min(proFrames.length - 1, base + st.offset));
      }}

      function fit(c) {{
        const r = c.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
        if (c.width !== w || c.height !== h) {{ c.width = w; c.height = h; }}
        const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return {{ ctx, w: r.width, h: r.height }};
      }}

      function drawFig(ctx, frame, cx, cy, unit, col, isMine, trailSrc, endIdx) {{
        if (!frame) return;
        const toXY = pt => [cx + pt[0] * unit, cy + pt[1] * unit];
        if (trailSrc) {{
          const s0 = Math.max(0, endIdx - 32);
          for (let k = s0 + 1; k <= endIdx; k++) {{
            const a = trailSrc[k - 1]?.tracks_norm?.puck, b = trailSrc[k]?.tracks_norm?.puck;
            if (!a || !b) continue;
            const al = ((k - s0) / Math.max(1, endIdx - s0)) * 0.85;
            const [x1, y1] = toXY(a), [x2, y2] = toXY(b);
            ctx.strokeStyle = isMine ? `rgba(74,222,128,${{al.toFixed(2)}})` : `rgba(251,146,60,${{al.toFixed(2)}})`;
            ctx.lineWidth = 1.5 + al * 2.2; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          }}
        }}
        const pose = frame.pose_norm || {{}}, tr = frame.tracks_norm || {{}};
        ctx.save();
        ctx.strokeStyle = isMine ? "#e2e8f0" : "rgba(251,146,60,0.72)"; ctx.lineWidth = isMine ? 3.2 : 2.3;
        STICK.forEach(([a, b]) => {{ if (tr[a] && tr[b]) {{ const [x1,y1]=toXY(tr[a]),[x2,y2]=toXY(tr[b]); ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke(); }} }});
        ctx.strokeStyle = col; ctx.lineWidth = isMine ? 3 : 2.2;
        if (!isMine) ctx.setLineDash([5, 4]);
        EDGES.forEach(([a, b]) => {{ if (pose[a] && pose[b]) {{ const [x1,y1]=toXY(pose[a]),[x2,y2]=toXY(pose[b]); ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke(); }} }});
        ctx.setLineDash([]);
        ctx.fillStyle = col;
        Object.entries(pose).forEach(([k, pt]) => {{ if (k.includes("eye")||k.includes("ear")) return; const [x,y]=toXY(pt); ctx.beginPath(); ctx.arc(x,y,isMine?3.8:2.8,0,Math.PI*2); ctx.fill(); }});
        if (tr.puck) {{ const [px,py]=toXY(tr.puck); ctx.fillStyle = isMine ? "#4ade80" : "#fb923c"; ctx.beginPath(); ctx.ellipse(px,py,7.5,4.5,0,0,Math.PI*2); ctx.fill(); }}
        ctx.restore();
      }}

      function drawStage() {{
        const {{ ctx, w, h }} = fit(stageCanvas);
        ctx.fillStyle = "#080b10"; ctx.fillRect(0, 0, w, h);
        const pi = getProIdx(st.f);
        const drawGuides = (cx, cy, unit, x0, x1) => {{
          ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.setLineDash([4,4]);
          ctx.beginPath(); ctx.moveTo(x0, cy); ctx.lineTo(x1, cy); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(cx, h*0.1); ctx.lineTo(cx, h*0.9); ctx.stroke();
          ctx.setLineDash([]);
          ctx.strokeStyle = "rgba(148,163,184,0.22)";
          ctx.beginPath(); ctx.moveTo(x0, cy + 1.48 * unit); ctx.lineTo(x1, cy + 1.48 * unit); ctx.stroke();
        }};

        if (st.mode === "overlay") {{
          const cx = w * 0.5, cy = h * 0.47, u = Math.min(w, h) * 0.255;
          drawGuides(cx, cy, u, w * 0.1, w * 0.9);
          drawFig(ctx, proFrames[pi], cx, cy, u, "#fb923c", false, proFrames, pi);
          drawFig(ctx, frames[st.f], cx, cy, u, "#22d3ee", true, frames, st.f);
        }} else {{
          const cy = h * 0.47, u = Math.min(w * 0.5, h) * 0.24;
          drawGuides(w * 0.25, cy, u, w * 0.04, w * 0.46);
          drawGuides(w * 0.75, cy, u, w * 0.54, w * 0.96);
          ctx.strokeStyle = "rgba(255,255,255,0.12)"; ctx.beginPath(); ctx.moveTo(w*0.5, 0); ctx.lineTo(w*0.5, h); ctx.stroke();
          drawFig(ctx, frames[st.f], w * 0.25, cy, u, "#22d3ee", true, frames, st.f);
          drawFig(ctx, proFrames[pi], w * 0.75, cy, u, "#fb923c", false, proFrames, pi);
        }}
      }}

      function getVal(f, key) {{
        if (!f) return null;
        if (key === "knee") {{ const l=f.metrics?.l_knee_angle, r=f.metrics?.r_knee_angle; return l!=null&&r!=null?0.5*(l+r):(l??r??null); }}
        if (key === "puck_x") return f.tracks_norm?.puck?.[0] ?? f.metrics?.puck_x ?? null;
        if (key === "torso_lean") return f.metrics?.torso_lean_deg ?? null;
        if (key === "shin") return f.metrics?.shin_angle_deg ?? null;
        if (key === "head_pitch") return f.metrics?.head_pitch_deg ?? null;
        return null;
      }}

      function drawChart() {{
        const {{ ctx, w, h }} = fit(chartCanvas);
        ctx.clearRect(0, 0, w, h);
        const mv = frames.map(f => getVal(f, st.metric));
        const pv = frames.map((_, i) => getVal(proFrames[getProIdx(i)], st.metric));
        const all = [...mv, ...pv].filter(v => v != null && Number.isFinite(v));
        if (!all.length) {{ ctx.fillStyle="#64748b"; ctx.fillText("データなし", w*0.45, h*0.5); return; }}
        let lo = Math.min(...all), hi = Math.max(...all);
        const pad = Math.max(0.05, (hi - lo) * 0.14); lo -= pad; hi += pad;
        const pL = 40, pR = 12, pT = 12, pB = 16;
        const xOf = i => pL + (i / Math.max(1, frames.length - 1)) * (w - pL - pR);
        const yOf = v => pT + (1 - (v - lo) / Math.max(1e-6, hi - lo)) * (h - pT - pB);
        if (st.metric === "head_pitch") {{
          ctx.fillStyle = "rgba(248,113,113,0.16)";
          frames.forEach((f, i) => {{ if (f.metrics?.head_down) ctx.fillRect(xOf(i), pT, Math.max(2, (w-pL-pR)/frames.length+1), h-pT-pB); }});
        }}
        const line = (arr, col, dash) => {{
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = dash ? 1.8 : 2.3; if (dash) ctx.setLineDash([4,4]);
          ctx.beginPath(); let s = false;
          arr.forEach((v, i) => {{ if (v==null) {{ s=false; return; }} const x=xOf(i), y=yOf(v); if (!s) {{ ctx.moveTo(x,y); s=true; }} else ctx.lineTo(x,y); }});
          ctx.stroke(); ctx.restore();
        }};
        line(pv, "#fb923c", true); line(mv, "#22d3ee", false);
        const cx = xOf(st.f); ctx.strokeStyle = "rgba(241,245,249,0.75)"; ctx.beginPath(); ctx.moveTo(cx, pT); ctx.lineTo(cx, h - pB); ctx.stroke();
        const fmt = v => v == null ? "--" : (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
        document.getElementById("chart-val").textContent = `自分: ${{fmt(mv[st.f])}} / プロ: ${{fmt(pv[st.f])}}`;
      }}

      function render() {{
        slider.value = st.f;
        document.getElementById("tc-f").textContent = st.f;
        const mf = frames[st.f], pf = proFrames[getProIdx(st.f)];
        const lk = mf?.metrics?.l_knee_angle, rk = mf?.metrics?.r_knee_angle;
        document.getElementById("hud-knee").textContent = lk!=null&&rk!=null ? `${{Math.round(lk)}}°/${{Math.round(rk)}}°` : "--";
        const plk = pf?.metrics?.l_knee_angle, prk = pf?.metrics?.r_knee_angle;
        document.getElementById("hud-pknee").textContent = plk!=null&&prk!=null ? `${{Math.round(0.5*(plk+prk))}}°` : "--";
        document.getElementById("hud-lean").textContent = mf?.metrics?.torso_lean_deg != null ? mf.metrics.torso_lean_deg.toFixed(1) + "°" : "--";
        document.getElementById("hud-puck").textContent = mf?.tracks_norm?.puck ? mf.tracks_norm.puck[0].toFixed(2) : "--";
        const hd = mf?.metrics?.head_down;
        const hEl = document.getElementById("hud-head");
        hEl.textContent = hd == null ? "--" : (hd ? "HEAD DOWN" : "HEAD UP");
        hEl.style.color = hd ? "#f87171" : "#34d399";
        drawStage(); drawChart();
      }}

      function setPlay(v) {{
        st.playing = v;
        document.getElementById("btn-play").textContent = v ? "⏸ 停止" : "▶ 再生";
        if (v) {{ st.lastMs = performance.now(); st.acc = 0; requestAnimationFrame(tick); }}
      }}
      function tick(now) {{
        if (!st.playing) return;
        st.acc += Math.min(0.1, (now - st.lastMs) / 1000) * fps * st.speed;
        st.lastMs = now;
        if (st.acc >= 1) {{ const k = Math.floor(st.acc); st.acc -= k; st.f = (st.f + k) % Math.max(1, frames.length); render(); }}
        requestAnimationFrame(tick);
      }}

      document.getElementById("btn-play").onclick = () => setPlay(!st.playing);
      document.getElementById("btn-prev").onclick = () => {{ setPlay(false); st.f = (st.f - 1 + frames.length) % frames.length; render(); }};
      document.getElementById("btn-next").onclick = () => {{ setPlay(false); st.f = (st.f + 1) % frames.length; render(); }};
      slider.oninput = () => {{ setPlay(false); st.f = Number(slider.value); render(); }};
      document.getElementById("btn-dtw").onclick = e => {{ st.dtw = !st.dtw; e.target.textContent = `DTW同期: ${{st.dtw ? "ON" : "OFF"}}`; render(); }};
      document.getElementById("offset").oninput = e => {{ st.offset = Number(e.target.value); document.getElementById("offset-val").textContent = `${{st.offset >= 0 ? "+" : ""}}${{st.offset}}f`; render(); }};
      document.querySelectorAll("#mode-seg button").forEach(b => b.onclick = () => {{ st.mode = b.dataset.mode; document.querySelectorAll("#mode-seg button").forEach(x => x.classList.toggle("active", x===b)); render(); }});
      document.querySelectorAll("#speed-seg button").forEach(b => b.onclick = () => {{ st.speed = Number(b.dataset.sp); document.querySelectorAll("#speed-seg button").forEach(x => x.classList.toggle("active", x===b)); }});
      document.querySelectorAll("#metric-seg button").forEach(b => b.onclick = () => {{ st.metric = b.dataset.m; document.querySelectorAll("#metric-seg button").forEach(x => x.classList.toggle("active", x===b)); drawChart(); }});

      let drag = false;
      const scrub = e => {{
        const r = chartCanvas.getBoundingClientRect();
        const rel = Math.max(0, Math.min(1, (e.clientX - r.left - 40) / Math.max(1, r.width - 52)));
        setPlay(false); st.f = Math.round(rel * Math.max(0, frames.length - 1)); render();
      }};
      chartCanvas.onpointerdown = e => {{ drag = true; chartCanvas.setPointerCapture(e.pointerId); scrub(e); }};
      chartCanvas.onpointermove = e => {{ if (drag) scrub(e); }};
      chartCanvas.onpointerup = () => {{ drag = false; }};

      document.getElementById("btn-dl-json").onclick = () => {{
        const blob = new Blob([JSON.stringify(MINE, null, 2)], {{ type: "application/json" }});
        const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "{clip_id}_data.json"; a.click();
      }};

      window.addEventListener("resize", render);
      render();
    }})();
  </script>
</body>
</html>
"""
    if output_html_path is not None:
        out = Path(output_html_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html
