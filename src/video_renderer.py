"""Module 6a: Render customizable smartphone-ready compare.mp4 (H.264 yuv420p faststart).

Supports:
- Real Video + Skeleton Overlay on BOTH Mine (left) AND Pro (right) when pro_video_path is provided!
- 3 layouts: "side_by_side" (Mine Real+Skel | Pro Real+Skel), "overlay_on_mine", and "triple_view"
- Customizable playback speed (0.25x / 0.5x / 1.0x), colors, line thickness, trail length, and HUD toggles
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .user_config import RenderConfig, hex_to_bgr

SKELETON_EDGES = [
    ("l_shoulder", "r_shoulder"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"), ("l_hip", "r_hip"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_foot"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_foot"),
    ("l_ear", "l_eye"), ("l_eye", "nose"), ("nose", "r_eye"), ("r_eye", "r_ear"),
]
STICK_EDGES = [
    ("stick_top", "stick_mid"), ("stick_mid", "blade_heel"), ("blade_heel", "blade_toe"),
]


def _letterbox_bgr(frame: np.ndarray, target_w: int, target_h: int) -> Tuple[np.ndarray, float, int, int]:
    import cv2

    h, w = frame.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((target_h, target_w, 3), (14, 11, 8), dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    out[oy : oy + nh, ox : ox + nw] = resized
    return out, scale, ox, oy


def _preload_pro_video_frames(
    pro_video_path: Path,
    needed_indices: Set[int],
    pane_w: int,
    pane_h: int,
) -> Tuple[Dict[int, np.ndarray], Tuple[float, int, int, int]]:
    """Sequentially decode and letterbox only the Pro video frames referenced by DTW alignment."""
    import cv2

    cap = cv2.VideoCapture(str(pro_video_path))
    if not cap.isOpened():
        return {}, (1.0, 0, 0, pane_w)

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or pane_w)
    cache: Dict[int, np.ndarray] = {}
    geom = (1.0, 0, 0, src_w)
    max_needed = max(needed_indices) if needed_indices else -1
    idx = 0
    try:
        while idx <= max_needed:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in needed_indices:
                lb, scale, ox, oy = _letterbox_bgr(bgr, pane_w, pane_h)
                cache[idx] = lb
                geom = (scale, ox, oy, src_w)
            idx += 1
    finally:
        cap.release()
    return cache, geom


def _draw_overlay_on_pane(
    pane: np.ndarray,
    frames_data: List[Dict[str, Any]],
    frame_idx: int,
    to_pt,
    skel_bgr: Tuple[int, int, int],
    puck_bgr: Tuple[int, int, int],
    cfg: RenderConfig,
    label: str,
    stick_bgr: Tuple[int, int, int] = (240, 240, 245),
    dashed: bool = False,
) -> None:
    """Burn skeleton, stick, puck trail, and real-time HUD onto a BGR video pane."""
    import cv2

    if not frames_data or frame_idx < 0 or frame_idx >= len(frames_data):
        return

    mf = frames_data[frame_idx]
    ppx = mf.get("pose_px", {})
    tpx = mf.get("tracks_px", {})
    lw = max(1, int(cfg.line_thickness))

    # Stick
    if cfg.show_stick and tpx:
        for a, b in STICK_EDGES:
            if a in tpx and b in tpx:
                cv2.line(pane, to_pt(tpx[a]), to_pt(tpx[b]), stick_bgr, max(2, lw), cv2.LINE_AA)

    # Skeleton
    if cfg.show_skeleton and ppx:
        for a, b in SKELETON_EDGES:
            if a in ppx and b in ppx:
                p1, p2 = to_pt(ppx[a]), to_pt(ppx[b])
                if dashed:
                    _draw_dashed_line(pane, p1, p2, skel_bgr, max(1, lw - 1))
                else:
                    cv2.line(pane, p1, p2, skel_bgr, lw, cv2.LINE_AA)
        for k, pt in ppx.items():
            if "eye" in k or "ear" in k:
                continue
            cv2.circle(pane, to_pt(pt), max(3, lw + 1), skel_bgr, -1, cv2.LINE_AA)

    # Puck & fading trail
    if cfg.show_puck_trail:
        start = max(0, frame_idx - max(2, int(cfg.trail_frames)))
        trail_pts = []
        for k in range(start, frame_idx + 1):
            pk = frames_data[k].get("tracks_px", {}).get("puck")
            if pk:
                trail_pts.append(to_pt(pk))
        for k in range(1, len(trail_pts)):
            alpha = k / len(trail_pts)
            col = (int(puck_bgr[0] * alpha), int(puck_bgr[1] * alpha), int(puck_bgr[2] * alpha))
            cv2.line(pane, trail_pts[k - 1], trail_pts[k], col, max(2, lw), cv2.LINE_AA)
        if "puck" in tpx:
            cv2.circle(pane, to_pt(tpx["puck"]), max(5, lw + 3), puck_bgr, -1, cv2.LINE_AA)
            cv2.circle(pane, to_pt(tpx["puck"]), max(5, lw + 3), (12, 12, 12), 1, cv2.LINE_AA)

    # Real-time HUD box
    if cfg.show_hud:
        m = mf.get("metrics", {})
        lk, rk = m.get("l_knee_angle"), m.get("r_knee_angle")
        k_str = f"{0.5 * (lk + rk):.0f} deg" if (lk is not None and rk is not None) else "--"
        lean_str = f"{m['torso_lean_deg']:.0f} deg" if m.get("torso_lean_deg") is not None else "--"
        box_h = 84 if m.get("head_down") is not None else 62
        overlay = pane.copy()
        cv2.rectangle(overlay, (8, 8), (288, 8 + box_h), (14, 18, 24), -1)
        cv2.addWeighted(overlay, 0.78, pane, 0.22, 0, pane)
        cv2.putText(pane, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, skel_bgr, 2, cv2.LINE_AA)
        cv2.putText(pane, f"KNEE: {k_str} | LEAN: {lean_str}", (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 240, 248), 1, cv2.LINE_AA)
        if m.get("head_down") is not None:
            h_txt = "HEAD DOWN" if m["head_down"] else "HEAD UP"
            h_col = (113, 113, 248) if m["head_down"] else (153, 211, 52)
            cv2.putText(pane, h_txt, (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.49, h_col, 2, cv2.LINE_AA)


def _draw_dashed_line(img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int], thickness: int) -> None:
    import cv2

    dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if dist < 6:
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)
        return
    steps = max(2, int(dist // 10))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        a = (int(round(p1[0] + (p2[0] - p1[0]) * t0)), int(round(p1[1] + (p2[1] - p1[1]) * t0)))
        b = (int(round(p1[0] + (p2[0] - p1[0]) * t1)), int(round(p1[1] + (p2[1] - p1[1]) * t1)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def _draw_normalized_pane(
    pane_w: int,
    pane_h: int,
    mine_frames: Optional[List[Dict[str, Any]]],
    mine_idx: int,
    pro_frames: Optional[List[Dict[str, Any]]],
    pro_idx: int,
    cfg: RenderConfig,
    title: str,
) -> np.ndarray:
    """Render pelvis-normalized skeleton(s) on a dark biomechanics canvas (Pro fallback or Overlay pane)."""
    import cv2

    canvas = np.full((pane_h, pane_w, 3), (18, 13, 9), dtype=np.uint8)
    cx, cy = pane_w // 2, int(pane_h * 0.46)
    unit = min(pane_w, pane_h) * 0.255

    cv2.line(canvas, (int(pane_w * 0.08), cy), (int(pane_w * 0.92), cy), (42, 36, 30), 1)
    cv2.line(canvas, (cx, int(pane_h * 0.08)), (cx, int(pane_h * 0.92)), (42, 36, 30), 1)
    cv2.line(canvas, (int(pane_w * 0.1), int(cy + 1.48 * unit)), (int(pane_w * 0.9), int(cy + 1.48 * unit)), (64, 56, 48), 1)

    mine_bgr = hex_to_bgr(cfg.mine_color, (238, 211, 34))
    pro_bgr = hex_to_bgr(cfg.pro_color, (60, 146, 251))
    puck_bgr = hex_to_bgr(cfg.puck_color, (128, 222, 74))
    lw = max(1, int(cfg.line_thickness))

    def to_xy(pt):
        return (int(round(cx + pt[0] * unit)), int(round(cy + pt[1] * unit)))

    def draw_one(frames, idx, col, p_col, is_mine):
        if not frames or idx < 0 or idx >= len(frames):
            return
        if cfg.show_puck_trail:
            s0 = max(0, idx - max(2, int(cfg.trail_frames)))
            for k in range(s0 + 1, idx + 1):
                a = frames[k - 1].get("tracks_norm", {}).get("puck")
                b = frames[k].get("tracks_norm", {}).get("puck")
                if a and b:
                    al = (k - s0) / max(1, idx - s0)
                    c = (int(p_col[0] * al), int(p_col[1] * al), int(p_col[2] * al))
                    cv2.line(canvas, to_xy(a), to_xy(b), c, max(2, lw), cv2.LINE_AA)
        fr = frames[idx]
        pose = fr.get("pose_norm", {})
        tr = fr.get("tracks_norm", {})
        if cfg.show_stick:
            s_col = (240, 240, 245) if is_mine else (140, 185, 240)
            for a, b in STICK_EDGES:
                if a in tr and b in tr:
                    cv2.line(canvas, to_xy(tr[a]), to_xy(tr[b]), s_col, max(2, lw), cv2.LINE_AA)
        if cfg.show_skeleton:
            for a, b in SKELETON_EDGES:
                if a in pose and b in pose:
                    if not is_mine:
                        _draw_dashed_line(canvas, to_xy(pose[a]), to_xy(pose[b]), col, max(1, lw - 1))
                    else:
                        cv2.line(canvas, to_xy(pose[a]), to_xy(pose[b]), col, lw, cv2.LINE_AA)
            for k, pt in pose.items():
                if "eye" in k or "ear" in k:
                    continue
                cv2.circle(canvas, to_xy(pt), max(3, lw), col, -1, cv2.LINE_AA)
        if "puck" in tr:
            cv2.ellipse(canvas, to_xy(tr["puck"]), (8, 5), 0, 0, 360, p_col, -1, cv2.LINE_AA)

    draw_one(pro_frames, pro_idx, pro_bgr, pro_bgr, False)
    draw_one(mine_frames, mine_idx, mine_bgr, puck_bgr, True)

    if cfg.show_hud:
        cv2.putText(canvas, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, pro_bgr if mine_frames is None else (230, 238, 245), 2, cv2.LINE_AA)
        if pro_frames and 0 <= pro_idx < len(pro_frames):
            pm = pro_frames[pro_idx].get("metrics", {})
            lk, rk = pm.get("l_knee_angle"), pm.get("r_knee_angle")
            if lk is not None and rk is not None:
                cv2.putText(canvas, f"PRO KNEE: {0.5 * (lk + rk):.0f} deg", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (220, 230, 240), 1, cv2.LINE_AA)
    return canvas


def _project_pro_onto_mine_pane(
    pane: np.ndarray,
    mine_frame: Dict[str, Any],
    pro_frames: List[Dict[str, Any]],
    pro_idx: int,
    to_mine_pt,
    scale: float,
    mirrored: bool,
    cfg: RenderConfig,
) -> None:
    """Project DTW-aligned Pro normalized skeleton directly onto Mine's pelvis & torso scale on the video."""
    import cv2

    if not pro_frames or pro_idx < 0 or pro_idx >= len(pro_frames):
        return
    ppx = mine_frame.get("pose_px", {})
    lh, rh = ppx.get("l_hip"), ppx.get("r_hip")
    ls, rs = ppx.get("l_shoulder"), ppx.get("r_shoulder")
    if not (lh and rh and ls and rs):
        return

    hc_px = (0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1]))
    sc_px = (0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1]))
    torso_px = max(20.0, float(np.hypot(sc_px[0] - hc_px[0], sc_px[1] - hc_px[1])))
    hx, hy = to_mine_pt(hc_px)
    unit = torso_px * scale

    pro_bgr = hex_to_bgr(cfg.pro_color, (60, 146, 251))
    lw = max(1, int(cfg.line_thickness))

    def pro_to_pane(pt):
        # Pro normalized coords are already aligned with mirrored user coordinates!
        return (int(round(hx + pt[0] * unit)), int(round(hy + pt[1] * unit)))

    overlay = pane.copy()
    pf = pro_frames[pro_idx]
    pose = pf.get("pose_norm", {})
    tr = pf.get("tracks_norm", {})

    if cfg.show_stick:
        for a, b in STICK_EDGES:
            if a in tr and b in tr:
                _draw_dashed_line(overlay, pro_to_pane(tr[a]), pro_to_pane(tr[b]), pro_bgr, max(2, lw - 1))
    if cfg.show_skeleton:
        for a, b in SKELETON_EDGES:
            if a in pose and b in pose:
                _draw_dashed_line(overlay, pro_to_pane(pose[a]), pro_to_pane(pose[b]), pro_bgr, max(2, lw - 1))
        for k, pt in pose.items():
            if "eye" in k or "ear" in k:
                continue
            cv2.circle(overlay, pro_to_pane(pt), max(3, lw), pro_bgr, -1, cv2.LINE_AA)
    if cfg.show_puck_trail:
        s0 = max(0, pro_idx - max(2, int(cfg.trail_frames)))
        for k in range(s0 + 1, pro_idx + 1):
            a = pro_frames[k - 1].get("tracks_norm", {}).get("puck")
            b = pro_frames[k].get("tracks_norm", {}).get("puck")
            if a and b:
                cv2.line(overlay, pro_to_pane(a), pro_to_pane(b), pro_bgr, 2, cv2.LINE_AA)

    alpha = float(np.clip(cfg.pro_overlay_alpha, 0.2, 1.0))
    cv2.addWeighted(overlay, alpha, pane, 1.0 - alpha, 0, pane)


def render_comparison_mp4(
    source_video_path: str | Path,
    analysis_data: Dict[str, Any],
    pro_template: Optional[Dict[str, Any]],
    output_mp4_path: str | Path,
    pro_video_path: Optional[str | Path] = None,
    render_config: Optional[RenderConfig] = None,
) -> Path:
    """Render customizable H.264 compare.mp4 with BOTH Mine & Pro Real Video + Skeleton Overlay."""
    import cv2

    cfg = render_config or RenderConfig()
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_path.with_suffix(".raw.mp4")

    meta = analysis_data.get("meta", {})
    frames_data = analysis_data.get("frames", [])
    fps = float(meta.get("fps", 30.0)) or 30.0
    mirrored = bool(meta.get("mirrored", False))
    pro_frames = pro_template.get("frames", []) if pro_template else []
    align_map = analysis_data.get("comparison", {}).get("dtw_align_map", [])
    diffs = analysis_data.get("comparison", {}).get("diffs", [])

    layout = cfg.layout if cfg.layout in ("side_by_side", "overlay_on_mine", "triple_view") else "side_by_side"
    BAR_H = 110 if cfg.show_summary_bar else 0
    PANE_H = 610 if cfg.show_summary_bar else 720

    if layout == "triple_view":
        PANE_W = 500
        W, H = PANE_W * 3, PANE_H + BAR_H
    elif layout == "overlay_on_mine":
        PANE_W = 1280
        W, H = 1280, PANE_H + BAR_H
    else:
        PANE_W = 640
        W, H = 1280, PANE_H + BAR_H

    # Resolve Pro real video path if available and enabled
    pro_vid_cache: Dict[int, np.ndarray] = {}
    pro_geom = (1.0, 0, 0, PANE_W)
    resolved_pro_video = Path(pro_video_path) if pro_video_path else None
    if (
        cfg.show_pro_real_video
        and resolved_pro_video
        and resolved_pro_video.is_file()
        and layout in ("side_by_side", "triple_view")
        and pro_frames
    ):
        needed = {
            max(0, min(len(pro_frames) - 1, align_map[i] if i < len(align_map) else i))
            for i in range(len(frames_data))
        }
        pro_vid_cache, pro_geom = _preload_pro_video_frames(resolved_pro_video, needed, PANE_W, PANE_H)

    # Smooth playback speed handling (duplicate frames if slowed below 24fps for smooth iOS playback)
    speed = float(np.clip(cfg.playback_speed, 0.2, 2.0))
    eff_fps = fps * speed
    repeat_n = 1
    while eff_fps < 24.0 and repeat_n < 4:
        repeat_n *= 2
        eff_fps *= 2.0
    out_fps = min(60.0, max(24.0, eff_fps))

    cap = cv2.VideoCapture(str(source_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video for rendering: {source_video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)

    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))

    mine_bgr = hex_to_bgr(cfg.mine_color, (238, 211, 34))
    pro_bgr = hex_to_bgr(cfg.pro_color, (60, 146, 251))
    puck_bgr = hex_to_bgr(cfg.puck_color, (128, 222, 74))

    s = analysis_data.get("summary", {})
    ps = pro_template.get("summary", {}) if pro_template else {}
    top_warn = next((d for d in diffs if d.get("severity") in ("critical", "warn")), None)
    tech = meta.get("technique", "unknown").upper()
    angle = meta.get("camera_angle", "-").upper()
    needs_fix = bool(meta.get("needs_manual_fix", False))

    try:
        for i, mf in enumerate(frames_data):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if mirrored:
                frame_bgr = cv2.flip(frame_bgr, 1)

            pro_idx = max(0, min(len(pro_frames) - 1, align_map[i] if i < len(align_map) else i)) if pro_frames else 0

            # Left / Main Mine pane: Real Video + Skeleton Overlay
            mine_pane, m_scale, m_ox, m_oy = _letterbox_bgr(frame_bgr, PANE_W, PANE_H)

            def to_mine(pt):
                x = (src_w - pt[0]) if mirrored else pt[0]
                return (int(round(m_ox + x * m_scale)), int(round(m_oy + pt[1] * m_scale)))

            _draw_overlay_on_pane(
                mine_pane,
                frames_data,
                i,
                to_mine,
                skel_bgr=mine_bgr,
                puck_bgr=puck_bgr,
                cfg=cfg,
                label=f"MINE (F{i}) {tech}/{angle}",
            )

            full = np.full((H, W, 3), (18, 14, 10), dtype=np.uint8)

            if layout == "overlay_on_mine":
                _project_pro_onto_mine_pane(mine_pane, mf, pro_frames, pro_idx, to_mine, m_scale, mirrored, cfg)
                full[:PANE_H, :W] = mine_pane
            else:
                # Build Pro pane: REAL Pro video + Pro skeleton overlay if available, else dark biomechanics canvas!
                if pro_idx in pro_vid_cache:
                    pro_pane = pro_vid_cache[pro_idx].copy()
                    p_scale, p_ox, p_oy, _ = pro_geom

                    def to_pro(pt):
                        return (int(round(p_ox + pt[0] * p_scale)), int(round(p_oy + pt[1] * p_scale)))

                    _draw_overlay_on_pane(
                        pro_pane,
                        pro_frames,
                        pro_idx,
                        to_pro,
                        skel_bgr=pro_bgr,
                        puck_bgr=pro_bgr,
                        cfg=cfg,
                        label=f"PRO REAL+SKEL (F{pro_idx})",
                        stick_bgr=(160, 200, 250),
                        dashed=False,
                    )
                else:
                    pro_pane = _draw_normalized_pane(
                        PANE_W, PANE_H, None, 0, pro_frames, pro_idx, cfg, title=f"PRO SKELETON (F{pro_idx})"
                    )

                if layout == "triple_view":
                    mid_pane = _draw_normalized_pane(
                        PANE_W, PANE_H, frames_data, i, pro_frames, pro_idx, cfg, title="PELVIS OVERLAY"
                    )
                    full[:PANE_H, :PANE_W] = mine_pane
                    full[:PANE_H, PANE_W : PANE_W * 2] = mid_pane
                    full[:PANE_H, PANE_W * 2 :] = pro_pane
                    cv2.line(full, (PANE_W, 0), (PANE_W, PANE_H), (55, 50, 45), 2)
                    cv2.line(full, (PANE_W * 2, 0), (PANE_W * 2, PANE_H), (55, 50, 45), 2)
                else:
                    full[:PANE_H, :PANE_W] = mine_pane
                    full[:PANE_H, PANE_W:] = pro_pane
                    cv2.line(full, (PANE_W, 0), (PANE_W, PANE_H), (55, 50, 45), 2)

            if cfg.show_summary_bar:
                cv2.line(full, (0, PANE_H), (W, PANE_H), (60, 55, 50), 2)
                speed_tag = f"[{cfg.playback_speed}x]"
                pro_mode_tag = "PRO:REAL+SKEL" if pro_vid_cache else "PRO:SKELETON"
                knee_line = (
                    f"{speed_tag} {pro_mode_tag}  |  AVG KNEE: {s.get('avg_knee_angle', '--')} deg "
                    f"(PRO: {ps.get('avg_knee_angle', '--')})  |  "
                    f"LOOK-UP: {int(round(s.get('look_up_ratio', 0) * 100))}%  |  "
                    f"PUCK ZONE: {s.get('puck_zone_width', '--')}x"
                )
                cv2.putText(full, knee_line, (18, PANE_H + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 242, 250), 1, cv2.LINE_AA)

                if top_warn:
                    alert = f"TOP FOCUS [{top_warn.get('metric', '')}]: mine={top_warn.get('mine')} vs pro={top_warn.get('pro')} (worst F{top_warn.get('worst_frame', 0)})"
                    col = (113, 113, 248) if top_warn.get("severity") == "critical" else (36, 191, 251)
                else:
                    alert = "FORM SUMMARY: All tracked metrics within target range!"
                    col = (153, 211, 52)
                cv2.putText(full, alert, (18, PANE_H + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)

                if needs_fix:
                    cv2.putText(
                        full,
                        "NOTE: Puck auto-lock low confidence - use Cell 4 if manual fix needed",
                        (18, PANE_H + 98),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (36, 191, 251),
                        1,
                        cv2.LINE_AA,
                    )

            for _ in range(repeat_n):
                writer.write(full)
    finally:
        cap.release()
        writer.release()

    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and out_path.is_file():
            raw_mp4.unlink(missing_ok=True)
            return out_path

    raw_mp4.replace(out_path)
    return out_path
