"""Module 2: Automatic camera angle, handedness, surface, and technique classification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _normalize_folder_hint(folder_hint: Optional[str]) -> Optional[str]:
    if not folder_hint:
        return None
    h = folder_hint.lower().strip()
    if h in ("handling", "stickhandling"):
        return "stickhandling"
    if h in ("skating", "forward_stride", "stride"):
        return "forward_stride"
    if h in ("crossover", "edgework"):
        return "crossover"
    return None


def classify_clip_attributes(
    pose_frames_px: Sequence[Dict[str, Sequence[float]]],
    fps: float = 60.0,
    folder_hint: Optional[str] = None,
    first_frame_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Automatically infer camera_angle, handedness, technique, and surface.

    Rules (per Route B design spec):
    - Camera angle: median(|r_shoulder.x - l_shoulder.x| / torso_length)
      < 0.36 -> "side", otherwise "front".
    - Handedness: top hand is the wrist with smaller Y (higher on screen).
      l_wrist higher -> "right" shot; r_wrist higher -> "left" shot.
    - Technique: subfolder hint (inputs/skating/, inputs/handling/) takes priority;
      otherwise inferred from hip travel distance, wrist oscillation frequency,
      ankle crossing ratio, and camera angle.
    """
    sh_ratios: List[float] = []
    torso_lens: List[float] = []
    hip_xs: List[float] = []
    wrist_rel_xs: List[float] = []
    left_higher = 0
    right_higher = 0
    ankle_crosses = 0
    ankle_valid = 0

    for p in pose_frames_px:
        ls, rs = p.get("l_shoulder"), p.get("r_shoulder")
        lh, rh = p.get("l_hip"), p.get("r_hip")
        lw, rw = p.get("l_wrist"), p.get("r_wrist")
        la, ra = p.get("l_ankle"), p.get("r_ankle")

        hc = None
        tl = None
        if lh is not None and rh is not None:
            hc = 0.5 * (np.array(lh[:2], dtype=np.float64) + np.array(rh[:2], dtype=np.float64))
            hip_xs.append(float(hc[0]))
            if ls is not None and rs is not None:
                sc = 0.5 * (np.array(ls[:2], dtype=np.float64) + np.array(rs[:2], dtype=np.float64))
                tl = float(np.linalg.norm(sc - hc))
                if tl > 8.0:
                    torso_lens.append(tl)
                    sh_ratios.append(abs(float(rs[0]) - float(ls[0])) / tl)

        if lw is not None and rw is not None:
            dy = float(lw[1]) - float(rw[1])
            if dy < -4.0:
                left_higher += 1
            elif dy > 4.0:
                right_higher += 1
            if hc is not None and tl and tl > 8.0:
                wmid_x = 0.5 * (float(lw[0]) + float(rw[0]))
                wrist_rel_xs.append((wmid_x - float(hc[0])) / tl)

        if la is not None and ra is not None and lh is not None and rh is not None:
            hip_sign = np.sign(float(rh[0]) - float(lh[0]))
            ank_sign = np.sign(float(ra[0]) - float(la[0]))
            if hip_sign != 0 and ank_sign != 0:
                ankle_valid += 1
                if hip_sign != ank_sign:
                    ankle_crosses += 1

    med_sh_ratio = float(np.median(sh_ratios)) if sh_ratios else 0.58
    camera_angle = "side" if med_sh_ratio < 0.36 else "front"
    handedness = "left" if right_higher > left_higher * 1.15 else "right"

    # Measure hip travel (in torso lengths) and wrist oscillation frequency (Hz)
    med_torso = float(np.median(torso_lens)) if torso_lens else 120.0
    hip_travel = (
        float(np.percentile(hip_xs, 95) - np.percentile(hip_xs, 5)) / max(med_torso, 1.0)
        if len(hip_xs) >= 5
        else 0.0
    )

    wrist_osc_hz = 0.0
    if len(wrist_rel_xs) >= 12 and fps > 0:
        wx = np.array(wrist_rel_xs, dtype=np.float64)
        wx = wx - float(np.mean(wx))
        if float(np.std(wx)) > 0.04:
            vx = np.gradient(wx) * fps
            reversals = 0
            st = 0
            for v in vx:
                if v > 0.25:
                    if st == -1:
                        reversals += 1
                    st = 1
                elif v < -0.25:
                    if st == 1:
                        reversals += 1
                    st = -1
            dur = max(1e-4, (len(wx) - 1) / fps)
            wrist_osc_hz = reversals / dur

    cross_ratio = ankle_crosses / max(1, ankle_valid)

    # Technique decision: subfolder hint overrides auto-inference
    hint_tech = _normalize_folder_hint(folder_hint)
    if hint_tech is not None:
        technique = hint_tech
        if technique == "forward_stride" and camera_angle == "front" and cross_ratio > 0.12:
            # Inside inputs/skating/ with front angle + ankle crossing -> crossover!
            technique = "crossover"
        decision_source = f"folder_hint:{folder_hint}"
    else:
        if camera_angle == "side":
            technique = "forward_stride"
        elif cross_ratio > 0.14:
            technique = "crossover"
        elif wrist_osc_hz >= 1.2 and hip_travel < 2.2:
            technique = "stickhandling"
        elif hip_travel >= 2.2 and wrist_osc_hz < 1.0:
            technique = "crossover"
        else:
            technique = "stickhandling"
        decision_source = "auto"

    # Surface heuristic (bright white low-saturation floor -> ice; darker/colorful floor -> inline)
    surface = "inline"
    if first_frame_rgb is not None and first_frame_rgb.size > 0:
        h = first_frame_rgb.shape[0]
        bottom_band = first_frame_rgb[int(h * 0.65):, :, :]
        mean_val = float(np.mean(bottom_band)) / 255.0
        # Saturation proxy = (max - min) / max per pixel
        mx = np.max(bottom_band, axis=2).astype(np.float32) + 1e-5
        mn = np.min(bottom_band, axis=2).astype(np.float32)
        mean_sat = float(np.mean((mx - mn) / mx))
        if mean_val > 0.68 and mean_sat < 0.18:
            surface = "ice"

    return {
        "camera_angle": camera_angle,
        "handedness": handedness,
        "technique": technique,
        "surface": surface,
        "decision_source": decision_source,
        "diagnostics": {
            "shoulder_torso_ratio": round(med_sh_ratio, 3),
            "hip_travel_torsos": round(hip_travel, 2),
            "wrist_osc_hz": round(wrist_osc_hz, 2),
            "ankle_cross_ratio": round(cross_ratio, 3),
        },
    }
