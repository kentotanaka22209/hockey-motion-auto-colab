"""Module 3: Zero-click automatic stick (LSD/Hough) and puck (3-frame diff + HSV) initial point locking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class AutoLockResult:
    """Result of automatic stick & puck initial point detection."""

    points: Dict[str, List[float]]  # e.g. {"stick_top": [x, y], ..., "puck": [x, y]}
    stick_confidence: float
    puck_confidence: float
    needs_manual_fix: bool
    manual_fix_reason: Optional[str] = None


def _rgb_to_hsv_arrays(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB (0..255) -> H (0..360), S (0..1), V (0..1)."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn

    h = np.zeros_like(mx)
    nz = d > 1e-6
    r_m = nz & (mx == r)
    g_m = nz & (mx == g) & (~r_m)
    b_m = nz & (~r_m) & (~g_m)

    h[r_m] = (60.0 * (((g[r_m] - b[r_m]) / d[r_m]) % 6.0))
    h[g_m] = (60.0 * (((b[g_m] - r[g_m]) / d[g_m]) + 2.0))
    h[b_m] = (60.0 * (((r[b_m] - g[b_m]) / d[b_m]) + 4.0))
    h = np.mod(h, 360.0)

    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def score_puck_color_map(rgb_patch: np.ndarray, surface: str = "auto") -> np.ndarray:
    """Compute per-pixel puck likelihood (0..1) for Green Biscuit, Orange Ball, or Black Ice Puck."""
    h, s, v = _rgb_to_hsv_arrays(rgb_patch)

    # 1. Green Biscuit (Hue ~85..168, S>=0.26, V>=0.20)
    green_mask = (h >= 82.0) & (h <= 168.0) & (s >= 0.26) & (v >= 0.20)
    green_score = np.where(green_mask, np.clip(1.0 - np.abs(h - 128.0) / 55.0, 0.2, 1.0) * (0.55 + 0.45 * s), 0.0)

    # 2. Orange inline ball/puck (Hue near 20 deg)
    hd_orange = np.minimum(np.abs(h - 20.0), 360.0 - np.abs(h - 20.0))
    orange_mask = (hd_orange <= 24.0) & (s >= 0.40) & (v >= 0.30)
    orange_score = np.where(orange_mask, np.clip(1.0 - hd_orange / 28.0, 0.2, 1.0) * (0.55 + 0.45 * s), 0.0)

    # 3. Black ice hockey puck (low V, low S)
    black_mask = (v <= 0.26) & (s <= 0.42)
    black_score = np.where(black_mask, np.clip((0.28 - v) * 3.2, 0.2, 1.0), 0.0)

    if surface == "ice":
        return np.maximum(black_score * 1.15, np.maximum(green_score * 0.5, orange_score * 0.5))
    if surface == "inline":
        return np.maximum(np.maximum(green_score * 1.15, orange_score * 1.1), black_score * 0.45)
    return np.maximum(np.maximum(green_score * 1.15, orange_score * 1.1), black_score * 0.75)


def auto_lock_stick_points(
    frame_rgb: np.ndarray,
    pose_px: Dict[str, Sequence[float]],
) -> Tuple[Dict[str, List[float]], float]:
    """Locate stick_top, stick_mid, blade_heel, blade_toe via hand vector + LSD/Hough line refinement."""
    lw = pose_px.get("l_wrist")
    rw = pose_px.get("r_wrist")
    if lw is None or rw is None:
        return {}, 0.0

    h_img, w_img = frame_rgb.shape[:2]
    # Top hand has smaller Y (higher on screen)
    top_hand = np.array(lw[:2] if lw[1] <= rw[1] else rw[:2], dtype=np.float64)
    bot_hand = np.array(rw[:2] if lw[1] <= rw[1] else lw[:2], dtype=np.float64)

    vec = bot_hand - top_hand
    hand_dist = float(np.linalg.norm(vec))
    if hand_dist < 4.0:
        return {}, 0.0
    u_vec = vec / hand_dist

    # Estimate torso length and floor Y from ankles/feet
    lh, rh = pose_px.get("l_hip"), pose_px.get("r_hip")
    ls, rs = pose_px.get("l_shoulder"), pose_px.get("r_shoulder")
    torso = float(h_img * 0.24)
    if lh is not None and rh is not None and ls is not None and rs is not None:
        hc = 0.5 * (np.array(lh[:2]) + np.array(rh[:2]))
        sc = 0.5 * (np.array(ls[:2]) + np.array(rs[:2]))
        torso = max(24.0, float(np.linalg.norm(sc - hc)))

    foot_ys = [
        float(pose_px[k][1])
        for k in ("l_foot", "r_foot", "l_ankle", "r_ankle")
        if pose_px.get(k) is not None
    ]
    floor_y = max(foot_ys) if foot_ys else float(bot_hand[1] + torso * 1.1)

    base_angle = float(np.arctan2(u_vec[1], u_vec[0]))
    best_angle = base_angle
    confidence = 0.55

    # Refine shaft angle using OpenCV LSD (fallback to HoughLinesP) near the projected ray
    try:
        import cv2

        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        est_len = max(torso * 1.1, min(torso * 2.1, (floor_y - bot_hand[1]) / max(0.3, abs(u_vec[1]))))
        end_est = bot_hand + u_vec * est_len
        pad = int(max(30, torso * 0.45))
        x0 = max(0, int(min(top_hand[0], end_est[0]) - pad))
        y0 = max(0, int(min(top_hand[1], end_est[1]) - pad))
        x1 = min(w_img, int(max(top_hand[0], end_est[0]) + pad))
        y1 = min(h_img, int(max(top_hand[1], end_est[1]) + pad))

        if (x1 - x0) > 20 and (y1 - y0) > 20:
            roi_gray = gray[y0:y1, x0:x1]
            segments: List[Tuple[float, float, float, float]] = []
            try:
                lsd = cv2.createLineSegmentDetector(0)
                lines, _, _, _ = lsd.detect(roi_gray)
                if lines is not None:
                    for ln in lines[:, 0, :]:
                        segments.append((ln[0] + x0, ln[1] + y0, ln[2] + x0, ln[3] + y0))
            except Exception:
                edges = cv2.Canny(roi_gray, 50, 150)
                hlines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, 24, minLineLength=int(torso * 0.25), maxLineGap=12)
                if hlines is not None:
                    for ln in hlines[:, 0, :]:
                        segments.append((ln[0] + x0, ln[1] + y0, ln[2] + x0, ln[3] + y0))

            best_seg_score = 0.0
            for sx1, sy1, sx2, sy2 in segments:
                # Ensure downward direction (y2 >= y1)
                if sy2 < sy1:
                    sx1, sy1, sx2, sy2 = sx2, sy2, sx1, sy1
                seg_len = float(np.hypot(sx2 - sx1, sy2 - sy1))
                if seg_len < torso * 0.22:
                    continue
                ang = float(np.arctan2(sy2 - sy1, sx2 - sx1))
                ang_diff = abs(((ang - base_angle + np.pi) % (2.0 * np.pi)) - np.pi)
                if ang_diff > np.radians(24.0):
                    continue
                # Distance of segment midpoint to the initial wrist ray
                mid = np.array([0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)])
                rel = mid - top_hand
                perp_dist = abs(rel[0] * (-u_vec[1]) + rel[1] * u_vec[0])
                if perp_dist > torso * 0.35:
                    continue
                score = seg_len * np.exp(-ang_diff / 0.25) * np.exp(-perp_dist / (torso * 0.25))
                if score > best_seg_score:
                    best_seg_score = score
                    best_angle = ang
                    confidence = min(0.95, 0.65 + 0.30 * min(1.0, seg_len / max(1.0, torso)))
    except ImportError:
        pass

    fx, fy = float(np.cos(best_angle)), float(np.sin(best_angle))
    if fy < 0.25:
        fx, fy = float(u_vec[0]), max(0.35, float(u_vec[1]))
        norm = float(np.hypot(fx, fy))
        fx, fy = fx / norm, fy / norm

    reach = (floor_y - bot_hand[1]) / max(0.3, fy)
    shaft_len = max(torso * 0.75, min(torso * 2.0, reach))

    stick_top = [
        round(float(np.clip(top_hand[0] - fx * torso * 0.08, 0, w_img - 1)), 1),
        round(float(np.clip(top_hand[1] - fy * torso * 0.08, 0, h_img - 1)), 1),
    ]
    blade_heel = [
        round(float(np.clip(bot_hand[0] + fx * shaft_len, 0, w_img - 1)), 1),
        round(float(np.clip(bot_hand[1] + fy * shaft_len, 0, h_img - 1)), 1),
    ]
    stick_mid = [
        round(0.5 * (stick_top[0] + blade_heel[0]), 1),
        round(0.5 * (stick_top[1] + blade_heel[1]), 1),
    ]
    blade_dir = 1.0 if fx >= 0 else -1.0
    blade_toe = [
        round(float(np.clip(blade_heel[0] + blade_dir * torso * 0.24, 0, w_img - 1)), 1),
        round(float(np.clip(blade_heel[1] + torso * 0.03, 0, h_img - 1)), 1),
    ]

    return (
        {
            "stick_top": stick_top,
            "stick_mid": stick_mid,
            "blade_heel": blade_heel,
            "blade_toe": blade_toe,
        },
        round(confidence, 3),
    )


def auto_lock_puck_point(
    frames_rgb_3: Sequence[np.ndarray],
    pose_px: Dict[str, Sequence[float]],
    stick_points: Dict[str, List[float]],
    surface: str = "auto",
) -> Tuple[Optional[List[float]], float]:
    """Lock initial puck coordinate using 3-frame inter-frame diff + area + HSV score in foot/blade ROI."""
    if len(frames_rgb_3) < 1:
        return None, 0.0

    f_mid = frames_rgb_3[len(frames_rgb_3) // 2]
    h_img, w_img = f_mid.shape[:2]

    # Define foot & blade ROI
    anchors: List[Sequence[float]] = []
    for k in ("l_ankle", "r_ankle", "l_foot", "r_foot"):
        if pose_px.get(k) is not None:
            anchors.append(pose_px[k])
    for k in ("blade_heel", "blade_toe"):
        if stick_points.get(k) is not None:
            anchors.append(stick_points[k])

    if anchors:
        xs = [float(a[0]) for a in anchors]
        ys = [float(a[1]) for a in anchors]
        span_x = max(w_img * 0.22, (max(xs) - min(xs)) * 1.4)
        cx = 0.5 * (min(xs) + max(xs))
        x0 = max(0, int(cx - span_x))
        x1 = min(w_img, int(cx + span_x))
        y0 = max(0, int(min(ys) - h_img * 0.14))
        y1 = min(h_img, int(max(ys) + h_img * 0.16))
    else:
        x0, x1 = int(w_img * 0.1), int(w_img * 0.9)
        y0, y1 = int(h_img * 0.55), int(h_img * 0.98)

    if (x1 - x0) < 16 or (y1 - y0) < 16:
        return None, 0.0

    roi_mid = f_mid[y0:y1, x0:x1]
    color_map = score_puck_color_map(roi_mid, surface=surface)

    # 3-frame inter-frame difference: highlights small moving objects (puck/biscuit/ball)
    if len(frames_rgb_3) >= 3:
        f_prev = frames_rgb_3[0][y0:y1, x0:x1].astype(np.float32)
        f_curr = frames_rgb_3[1][y0:y1, x0:x1].astype(np.float32)
        f_next = frames_rgb_3[2][y0:y1, x0:x1].astype(np.float32)
        d1 = np.mean(np.abs(f_curr - f_prev), axis=2)
        d2 = np.mean(np.abs(f_next - f_curr), axis=2)
        motion = np.minimum(d1, d2) / 255.0
        motion_boost = np.where(motion > 0.04, 0.5 + np.clip(motion * 4.5, 0.0, 1.5), 0.18)
    else:
        motion_boost = np.ones_like(color_map)

    # Spatial preference near blade tip if available
    yy, xx = np.mgrid[0:(y1 - y0), 0:(x1 - x0)]
    if "blade_heel" in stick_points:
        bx = stick_points["blade_heel"][0] - x0
        by = stick_points["blade_heel"][1] - y0
        sigma = max(40.0, (x1 - x0) * 0.35)
        prox = 0.45 + 0.85 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * sigma * sigma))
    else:
        prox = 1.0

    combined = color_map * motion_boost * prox

    # Grid-aggregate into compact puck-sized cells to suppress isolated pixel noise
    cell = max(6, int(round(min(w_img, h_img) * 0.018)))
    rh, rw = combined.shape
    gh, gw = max(1, rh // cell), max(1, rw // cell)
    trimmed = combined[: gh * cell, : gw * cell]
    grid = trimmed.reshape(gh, cell, gw, cell).mean(axis=(1, 3))

    peak_idx = int(np.argmax(grid))
    gy, gx = divmod(peak_idx, gw)
    peak_val = float(grid[gy, gx])

    if peak_val < 0.08:
        return None, 0.0

    # Refine weighted centroid inside 3x3 cell neighborhood
    cy0, cy1 = max(0, (gy - 1) * cell), min(rh, (gy + 2) * cell)
    cx0, cx1 = max(0, (gx - 1) * cell), min(rw, (gx + 2) * cell)
    sub = combined[cy0:cy1, cx0:cx1]
    area_px = int(np.sum(sub > peak_val * 0.35))
    max_puck_area = max(60, int(w_img * h_img * 0.015))
    if area_px < 4 or area_px > max_puck_area:
        # Blob is either noise or a giant background patch -> low confidence
        return None, 0.15

    sy, sx = np.mgrid[cy0:cy1, cx0:cx1]
    w_sum = float(np.sum(sub))
    if w_sum <= 1e-6:
        return None, 0.0

    px = x0 + float(np.sum(sx * sub) / w_sum)
    py = y0 + float(np.sum(sy * sub) / w_sum)
    confidence = float(np.clip(peak_val * 1.45, 0.25, 0.98))
    return [round(px, 1), round(py, 1)], round(confidence, 3)


def auto_lock_initial_points(
    frames_rgb_3: Sequence[np.ndarray],
    pose_px: Dict[str, Sequence[float]],
    technique: str = "stickhandling",
    surface: str = "auto",
    min_puck_conf: float = 0.35,
) -> AutoLockResult:
    """Run zero-click stick + puck initial point locking with needs_manual_fix safety valve."""
    f0 = frames_rgb_3[0]
    stick_pts, stick_conf = auto_lock_stick_points(f0, pose_px)
    points = dict(stick_pts)

    puck_pt, puck_conf = auto_lock_puck_point(frames_rgb_3, pose_px, stick_pts, surface=surface)
    needs_fix = False
    reason: Optional[str] = None

    if puck_pt is not None and puck_conf >= min_puck_conf:
        points["puck"] = puck_pt
    elif technique == "stickhandling":
        needs_fix = True
        reason = f"パック自動ロックの信頼度不足 ({puck_conf:.2f}) — 骨格比較のみで出力しました"

    if stick_conf < 0.30 and not needs_fix:
        needs_fix = True
        reason = "スティックの自動検出信頼度が低いため骨格中心で解析しました"

    return AutoLockResult(
        points=points,
        stick_confidence=stick_conf,
        puck_confidence=puck_conf,
        needs_manual_fix=needs_fix,
        manual_fix_reason=reason,
    )


def validate_puck_track(
    track_frames_px: Sequence[Dict[str, Sequence[float]]],
    frame_width: int,
) -> Tuple[bool, Optional[str]]:
    """Safety valve after CoTracker3: verify puck didn't vanish or teleport wildly."""
    if not track_frames_px:
        return False, "追跡フレームが空です"

    vis_vals: List[float] = []
    xs: List[float] = []
    for f in track_frames_px:
        pk = f.get("puck")
        if pk is not None and len(pk) >= 2:
            xs.append(float(pk[0]))
            vis_vals.append(float(pk[2]) if len(pk) >= 3 else 1.0)

    if len(xs) < max(5, len(track_frames_px) // 3):
        return False, "パック追跡データが不足しています"

    mean_vis = float(np.mean(vis_vals))
    if mean_vis < 0.40:
        return False, f"追跡中のパック可視率が低い ({mean_vis * 100:.0f}%)"

    diffs = np.abs(np.diff(np.array(xs, dtype=np.float64)))
    huge_jumps = int(np.sum(diffs > max(80.0, frame_width * 0.22)))
    if huge_jumps > max(3, len(xs) * 0.08):
        return False, f"パック座標の大きな飛びを検出 ({huge_jumps}回)"

    return True, None
