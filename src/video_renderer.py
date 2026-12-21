"""Module 6a: Render smartphone-ready DTW-synced compare.mp4 (H.264 yuv420p faststart)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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


def _draw_pro_pane(
    pane_w: int,
    pane_h: int,
    pro_frames: List[Dict[str, Any]],
    pro_idx: int,
) -> np.ndarray:
    """Render Pro's pelvis-normalized skeleton, stick, and puck trail onto a BGR canvas."""
    import cv2

    canvas = np.full((pane_h, pane_w, 3), (18, 13, 9), dtype=np.uint8)  # Deep dark slate BGR
    cx, cy = pane_w // 2, int(pane_h * 0.46)
    unit = min(pane_w, pane_h) * 0.255

    # Subtle pelvis & floor reference lines
    cv2.line(canvas, (int(pane_w * 0.1), cy), (int(pane_w * 0.9), cy), (45, 38, 32), 1)
    cv2.line(canvas, (cx, int(pane_h * 0.1)), (cx, int(pane_h * 0.9)), (45, 38, 32), 1)
    floor_y = int(cy + 1.48 * unit)
    cv2.line(canvas, (int(pane_w * 0.1), floor_y), (int(pane_w * 0.9), floor_y), (68, 58, 48), 1)

    if not pro_frames or pro_idx >= len(pro_frames):
        return canvas

    def to_xy(pt):
        return (int(round(cx + pt[0] * unit)), int(round(cy + pt[1] * unit)))

    # Puck trail (orange-amber BGR = (60, 146, 251))
    start = max(0, pro_idx - 30)
    for k in range(start + 1, pro_idx + 1):
        p0 = pro_frames[k - 1].get("tracks_norm", {}).get("puck")
        p1 = pro_frames[k].get("tracks_norm", {}).get("puck")
        if p0 and p1:
            alpha = (k - start) / max(1, pro_idx - start)
            col = (int(60 * alpha), int(146 * alpha), int(251 * alpha))
            cv2.line(canvas, to_xy(p0), to_xy(p1), col, 2, cv2.LINE_AA)

    pf = pro_frames[pro_idx]
    pose = pf.get("pose_norm", {})
    tracks = pf.get("tracks_norm", {})

    # Stick
    for a, b in STICK_EDGES:
        if a in tracks and b in tracks:
            cv2.line(canvas, to_xy(tracks[a]), to_xy(tracks[b]), (140, 185, 240), 3, cv2.LINE_AA)

    # Skeleton
    for a, b in SKELETON_EDGES:
        if a in pose and b in pose:
            cv2.line(canvas, to_xy(pose[a]), to_xy(pose[b]), (60, 146, 251), 3, cv2.LINE_AA)
    for k, pt in pose.items():
        if "eye" in k or "ear" in k:
            continue
        cv2.circle(canvas, to_xy(pt), 4, (80, 170, 255), -1, cv2.LINE_AA)

    if "puck" in tracks:
        cv2.ellipse(canvas, to_xy(tracks["puck"]), (9, 5), 0, 0, 360, (60, 146, 251), -1, cv2.LINE_AA)

    # HUD
    pm = pf.get("metrics", {})
    lk, rk = pm.get("l_knee_angle"), pm.get("r_knee_angle")
    k_str = f"{0.5 * (lk + rk):.0f} deg" if (lk is not None and rk is not None) else "--"
    cv2.putText(canvas, f"PRO TEMPLATE (F{pro_idx})", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 165, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"KNEE: {k_str}", (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 230, 240), 1, cv2.LINE_AA)
    return canvas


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


def render_comparison_mp4(
    source_video_path: str | Path,
    analysis_data: Dict[str, Any],
    pro_template: Optional[Dict[str, Any]],
    output_mp4_path: str | Path,
) -> Path:
    """Render a 1280x720 DTW-synced comparison MP4 with burned-in skeleton, puck trail, HUD, and summary bar."""
    import cv2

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

    W, H = 1280, 720
    PANE_W, PANE_H = 640, 610
    BAR_H = H - PANE_H

    cap = cv2.VideoCapture(str(source_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video for rendering: {source_video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)

    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # Prepare ASCII-safe telemetry summary for bottom bar
    s = analysis_data.get("summary", {})
    ps = pro_template.get("summary", {}) if pro_template else {}
    top_warn = next((d for d in diffs if d.get("severity") in ("critical", "warn")), None)
    tech = meta.get("technique", "unknown").upper()
    angle = meta.get("camera_angle", "-").upper()
    needs_fix = bool(meta.get("needs_manual_fix", False))

    puck_trail_px: List[Tuple[int, int]] = []
    try:
        for i, mf in enumerate(frames_data):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if mirrored:
                frame_bgr = cv2.flip(frame_bgr, 1)

            left_pane, scale, ox, oy = _letterbox_bgr(frame_bgr, PANE_W, PANE_H)

            def to_left(pt):
                x = (src_w - pt[0]) if mirrored else pt[0]
                return (int(round(ox + x * scale)), int(round(oy + pt[1] * scale)))

            ppx = mf.get("pose_px", {})
            tpx = mf.get("tracks_px", {})

            # Stick
            for a, b in STICK_EDGES:
                if a in tpx and b in tpx:
                    cv2.line(left_pane, to_left(tpx[a]), to_left(tpx[b]), (240, 240, 245), 3, cv2.LINE_AA)

            # User Skeleton (Cyan BGR = (238, 211, 34))
            for a, b in SKELETON_EDGES:
                if a in ppx and b in ppx:
                    cv2.line(left_pane, to_left(ppx[a]), to_left(ppx[b]), (238, 211, 34), 2, cv2.LINE_AA)
            for k, pt in ppx.items():
                if "eye" in k or "ear" in k:
                    continue
                cv2.circle(left_pane, to_left(pt), 4, (238, 211, 34), -1, cv2.LINE_AA)

            # Puck & Trail (Neon Green BGR = (128, 222, 74))
            if "puck" in tpx:
                ppt = to_left(tpx["puck"])
                puck_trail_px.append(ppt)
                puck_trail_px = puck_trail_px[-32:]
                for k in range(1, len(puck_trail_px)):
                    alpha = k / len(puck_trail_px)
                    cv2.line(
                        left_pane,
                        puck_trail_px[k - 1],
                        puck_trail_px[k],
                        (int(128 * alpha), int(222 * alpha), int(74 * alpha)),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.circle(left_pane, ppt, 6, (128, 222, 74), -1, cv2.LINE_AA)

            # Left HUD
            m = mf.get("metrics", {})
            lk, rk = m.get("l_knee_angle"), m.get("r_knee_angle")
            k_str = f"{0.5 * (lk + rk):.0f} deg" if (lk is not None and rk is not None) else "--"
            lean_str = f"{m['torso_lean_deg']:.0f} deg" if m.get("torso_lean_deg") is not None else "--"
            cv2.rectangle(left_pane, (8, 8), (275, 86), (14, 18, 24), -1)
            cv2.putText(left_pane, f"MINE (F{i}) {tech}/{angle}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (238, 211, 34), 2, cv2.LINE_AA)
            cv2.putText(left_pane, f"KNEE: {k_str} | LEAN: {lean_str}", (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
            if m.get("head_down") is not None:
                h_txt = "HEAD DOWN" if m["head_down"] else "HEAD UP"
                h_col = (113, 113, 248) if m["head_down"] else (153, 211, 52)
                cv2.putText(left_pane, h_txt, (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.50, h_col, 2, cv2.LINE_AA)

            # Right pane: Pro synchronized skeleton
            pro_idx = align_map[i] if i < len(align_map) else min(len(pro_frames) - 1, i)
            right_pane = _draw_pro_pane(PANE_W, PANE_H, pro_frames, max(0, pro_idx))

            # Compose frame + bottom telemetry strip
            full = np.full((H, W, 3), (18, 14, 10), dtype=np.uint8)
            full[:PANE_H, :PANE_W] = left_pane
            full[:PANE_H, PANE_W:] = right_pane
            cv2.line(full, (PANE_W, 0), (PANE_W, PANE_H), (55, 50, 45), 2)
            cv2.line(full, (0, PANE_H), (W, PANE_H), (60, 55, 50), 2)

            # Summary telemetry bar
            knee_line = (
                f"AVG KNEE: {s.get('avg_knee_angle', '--')} deg (PRO: {ps.get('avg_knee_angle', '--')} deg)   |   "
                f"LOOK-UP: {int(round(s.get('look_up_ratio', 0) * 100))}%   |   "
                f"PUCK ZONE: {s.get('puck_zone_width', '--')}x   |   "
                f"TEMPO: {s.get('dribble_hz', '--')} Hz"
            )
            cv2.putText(full, knee_line, (20, PANE_H + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 242, 250), 1, cv2.LINE_AA)

            if top_warn:
                alert = f"TOP FOCUS [{top_warn.get('metric', '')}]: mine={top_warn.get('mine')} vs pro={top_warn.get('pro')} (worst F{top_warn.get('worst_frame', 0)})"
                col = (113, 113, 248) if top_warn.get("severity") == "critical" else (36, 191, 251)
            else:
                alert = "FORM SUMMARY: All tracked metrics within Pro reference range!"
                col = (153, 211, 52)
            cv2.putText(full, alert, (20, PANE_H + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

            if needs_fix:
                cv2.putText(
                    full,
                    "NOTE: Puck auto-lock low confidence (skeleton-only) - use Cell 4 if manual fix needed",
                    (20, PANE_H + 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (36, 191, 251),
                    1,
                    cv2.LINE_AA,
                )

            writer.write(full)
    finally:
        cap.release()
        writer.release()

    # Re-encode to H.264 yuv420p +faststart for native iPhone / iPad / Google Drive playback
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and out_path.is_file():
            raw_mp4.unlink(missing_ok=True)
            return out_path

    raw_mp4.replace(out_path)
    return out_path
