"""Module 1: Active motion segment auto-trimming (removes idle walk-to-camera frames)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_motion_energy(
    pose_frames_px: Sequence[Dict[str, Sequence[float]]],
    fps: float = 15.0,
) -> np.ndarray:
    """Compute per-frame pelvic & bilateral wrist movement speed (normalized by torso length / sec)."""
    n = len(pose_frames_px)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    # Estimate median torso length to keep threshold scale-invariant across camera distances
    torso_lens: List[float] = []
    hip_centers: List[Optional[np.ndarray]] = []
    for p in pose_frames_px:
        lh, rh = p.get("l_hip"), p.get("r_hip")
        ls, rs = p.get("l_shoulder"), p.get("r_shoulder")
        hc = (
            0.5 * (np.array(lh[:2]) + np.array(rh[:2]))
            if (lh is not None and rh is not None)
            else None
        )
        hip_centers.append(hc)
        if hc is not None and ls is not None and rs is not None:
            sc = 0.5 * (np.array(ls[:2]) + np.array(rs[:2]))
            tl = float(np.linalg.norm(sc - hc))
            if tl > 5.0:
                torso_lens.append(tl)

    scale = float(np.median(torso_lens)) if torso_lens else 100.0
    energy = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        p0, p1 = pose_frames_px[i - 1], pose_frames_px[i]
        hip_speed = 0.0
        if hip_centers[i] is not None and hip_centers[i - 1] is not None:
            hip_speed = float(np.linalg.norm(hip_centers[i] - hip_centers[i - 1])) / scale * fps

        wrist_speeds: List[float] = []
        for wk in ("l_wrist", "r_wrist"):
            if wk in p0 and wk in p1:
                ws = float(np.linalg.norm(np.array(p1[wk][:2]) - np.array(p0[wk][:2]))) / scale * fps
                wrist_speeds.append(ws)
        wrist_speed = float(np.mean(wrist_speeds)) if wrist_speeds else 0.0

        ankle_speeds: List[float] = []
        for ak in ("l_ankle", "r_ankle"):
            if ak in p0 and ak in p1:
                ans = float(np.linalg.norm(np.array(p1[ak][:2]) - np.array(p0[ak][:2]))) / scale * fps
                ankle_speeds.append(ans)
        ankle_speed = float(np.mean(ankle_speeds)) if ankle_speeds else 0.0

        energy[i] = max(hip_speed * 1.15, wrist_speed * 0.9, ankle_speed * 0.85)

    return energy


def find_active_time_window(
    pose_frames_px: Sequence[Dict[str, Sequence[float]]],
    sample_fps: float,
    total_duration_sec: float,
    margin_sec: float = 0.5,
    max_duration_sec: float = 20.0,
    min_duration_sec: float = 2.0,
) -> Tuple[float, float]:
    """Extract the dominant contiguous active segment [start_sec, end_sec] with ±0.5s margin.

    Caps window at max_duration_sec (20s) to keep Colab T4 inference fast and memory-safe.
    """
    n = len(pose_frames_px)
    if n < 5 or sample_fps <= 0:
        return 0.0, min(total_duration_sec, max_duration_sec)

    energy = compute_motion_energy(pose_frames_px, fps=sample_fps)

    # Smooth over ~0.4s window to bridge brief pauses between strides/dribbles
    win = max(3, int(round(sample_fps * 0.4)) | 1)
    kernel = np.ones(win, dtype=np.float64) / win
    smooth = np.convolve(energy, kernel, mode="same")

    p90 = float(np.percentile(smooth, 90))
    if p90 < 0.08:
        # Almost static clip: keep beginning up to max_duration_sec
        return 0.0, min(total_duration_sec, max_duration_sec)

    thresh = max(0.12, p90 * 0.25)
    active = smooth >= thresh

    # Find longest contiguous active run (allowing gaps <= 0.6s)
    max_gap = max(1, int(round(sample_fps * 0.6)))
    bridged = active.copy()
    last_true = -1
    for i, flag in enumerate(active):
        if flag:
            if last_true >= 0 and (i - last_true - 1) <= max_gap:
                bridged[last_true:i + 1] = True
            last_true = i

    best_start, best_end, best_score = 0, n - 1, -1.0
    i = 0
    while i < n:
        if not bridged[i]:
            i += 1
            continue
        j = i
        while j < n and bridged[j]:
            j += 1
        seg_score = float(np.sum(smooth[i:j]))
        if seg_score > best_score:
            best_score = seg_score
            best_start, best_end = i, j - 1
        i = j

    start_sec = max(0.0, best_start / sample_fps - margin_sec)
    end_sec = min(total_duration_sec, best_end / sample_fps + margin_sec)

    if end_sec - start_sec < min_duration_sec:
        center = 0.5 * (start_sec + end_sec)
        start_sec = max(0.0, center - 0.5 * min_duration_sec)
        end_sec = min(total_duration_sec, start_sec + min_duration_sec)

    # Enforce 20s upper bound centered on highest-energy 20s window
    if end_sec - start_sec > max_duration_sec:
        max_samples = max(1, int(round(max_duration_sec * sample_fps)))
        lo = max(0, int(round(start_sec * sample_fps)))
        hi = min(n, int(round(end_sec * sample_fps)))
        if hi - lo > max_samples:
            csum = np.cumsum(np.insert(smooth[lo:hi], 0, 0.0))
            win_sums = csum[max_samples:] - csum[:-max_samples]
            best_rel = int(np.argmax(win_sums))
            start_sec = (lo + best_rel) / sample_fps
            end_sec = min(total_duration_sec, start_sec + max_duration_sec)
        else:
            end_sec = min(total_duration_sec, start_sec + max_duration_sec)

    return round(start_sec, 2), round(end_sec, 2)


def trim_video_file(
    input_path: str | Path,
    output_path: str | Path,
    start_sec: float,
    end_sec: float,
    max_height: int = 1080,
) -> Dict[str, Any]:
    """Trim input video to [start_sec, end_sec] and cap resolution at max_height."""
    import cv2

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = min(total_frames, int(round(end_sec * fps))) if end_sec > start_sec else total_frames

    if src_h > max_height:
        scale = max_height / float(src_h)
        out_w = max(64, int(round(src_w * scale)) // 2 * 2)
        out_h = max_height // 2 * 2
    else:
        out_w, out_h = src_w, src_h

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    try:
        for _ in range(start_frame, end_frame):
            ok, frame = cap.read()
            if not ok:
                break
            if (out_w, out_h) != (src_w, src_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
    finally:
        cap.release()
        writer.release()

    return {
        "trimmed_path": str(out_path),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "fps": fps,
        "width": out_w,
        "height": out_h,
        "frame_count": written,
        "original_duration_sec": round(total_frames / fps, 2) if fps > 0 else 0.0,
    }


def auto_trim_video(
    input_path: str | Path,
    output_path: str | Path,
    pose_tracker: Any,
    margin_sec: float = 0.5,
    max_duration_sec: float = 20.0,
) -> Dict[str, Any]:
    """Quickly scan clip with decimated pose inference, find active window, and trim."""
    import cv2

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    total_dur = total_frames / fps if fps > 0 else 0.0

    # Sample at ~6fps for fast active-range detection (<1.5s on Colab)
    stride = max(1, int(round(fps / 6.0)))
    sampled_poses, sample_fps = pose_tracker.quick_scan_poses(input_path, frame_stride=stride)

    start_sec, end_sec = find_active_time_window(
        sampled_poses,
        sample_fps=sample_fps,
        total_duration_sec=total_dur,
        margin_sec=margin_sec,
        max_duration_sec=max_duration_sec,
    )
    return trim_video_file(input_path, output_path, start_sec=start_sec, end_sec=end_sec)
