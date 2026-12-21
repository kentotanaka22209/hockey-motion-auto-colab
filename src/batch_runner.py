"""Module 5: Interruption-resilient hands-off batch processor for pro_inputs/ and inputs/."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .auto_classifier import classify_clip_attributes
from .auto_locker import auto_lock_initial_points, validate_puck_track
from .auto_trim import auto_trim_video
from .comparator import compare_with_pro, load_rules_yaml, match_best_pro_template
from .cropper import SkaterCropper
from .drive_manager import DriveWorkspace, QueuedClip
from .io_utils import StepCache, get_video_metadata, save_json
from .metrics.skating import compute_skating_metrics
from .metrics.stickhandling import compute_stickhandling_metrics
from .normalizer import normalize_sequence
from .point_tracker import StickPuckTracker
from .pose_tracker import PoseTracker
from .report_builder import build_report_html
from .video_renderer import render_comparison_mp4


def _read_first_n_rgb_frames(video_path: str | Path, n: int = 3) -> List[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    frames: List[np.ndarray] = []
    try:
        for _ in range(n):
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def assemble_full_result(
    clip_id: str,
    classification: Dict[str, Any],
    fps: float,
    pose_frames_px: List[Dict[str, Any]],
    track_frames_px: Optional[List[Dict[str, Any]]],
    crop_frames: Optional[List[Dict[str, Any]]],
    mirror_x: bool,
    pro_template: Optional[Dict[str, Any]],
    rules_config: Optional[Dict[str, Any]],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble Route-A/B-compatible analysis result dict."""
    norm = normalize_sequence(
        pose_frames_px=pose_frames_px,
        track_frames_px=track_frames_px,
        mirror_x=mirror_x,
    )
    norm_frames = norm["frames"]
    skating = compute_skating_metrics(norm_frames, fps=fps)
    handling = compute_stickhandling_metrics(norm_frames, fps=fps)

    frames_out: List[Dict[str, Any]] = []
    for i in range(len(norm_frames)):
        m: Dict[str, Any] = {}
        m.update(skating["per_frame"][i])
        m.update(handling["per_frame"][i])
        entry: Dict[str, Any] = {
            "t": round(i / fps, 4) if fps > 0 else 0.0,
            "crop_box": crop_frames[i]["crop_box"] if (crop_frames and i < len(crop_frames)) else [0, 0, 0, 0],
            "pose_norm": norm_frames[i]["pose_norm"],
            "tracks_norm": norm_frames[i]["tracks_norm"],
            "metrics": m,
        }
        if i < len(pose_frames_px):
            entry["pose_px"] = {k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in pose_frames_px[i].items()}
        if track_frames_px and i < len(track_frames_px) and track_frames_px[i]:
            entry["tracks_px"] = {k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in track_frames_px[i].items()}
        frames_out.append(entry)

    summary: Dict[str, Any] = {}
    summary.update(skating["summary"])
    summary.update(handling["summary"])

    meta: Dict[str, Any] = {
        "clip_id": clip_id,
        "surface": classification["surface"],
        "technique": classification["technique"],
        "camera_angle": classification["camera_angle"],
        "handedness": classification["handedness"],
        "mirrored": mirror_x,
        "fps": round(float(fps), 3),
        "frame_count": len(frames_out),
        "scale_unit": "torso_length",
        "format_version": "route-ab-shared-v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if extra_meta:
        meta.update(extra_meta)

    result: Dict[str, Any] = {"meta": meta, "summary": summary, "frames": frames_out}
    if pro_template is not None or rules_config is not None:
        result["comparison"] = compare_with_pro(
            mine_frames=frames_out,
            mine_summary=summary,
            technique=classification["technique"],
            pro_template=pro_template,
            rules_config=rules_config,
        )
    return result


class AutoBatchRunner:
    """Hands-off batch runner processing pro_inputs/ and inputs/ with full crash recovery."""

    def __init__(
        self,
        workspace: DriveWorkspace,
        pose_backend: str = "mediapipe",
        track_backend: str = "cotracker3",
    ) -> None:
        self.ws = workspace
        self.pose_backend = pose_backend
        self.track_backend = track_backend
        self.cropper = SkaterCropper(margin_ratio=0.25, ema_alpha=0.20, output_size=640)
        self.pose_tracker = PoseTracker(backend=pose_backend, model_complexity=2, smooth_method="kalman")
        self.puck_tracker = StickPuckTracker(backend=track_backend)

    def _load_rules_for(self, technique: str) -> Optional[Dict[str, Any]]:
        cfg_map = {
            "stickhandling": self.ws.repo_root / "configs" / "stickhandling.yaml",
            "forward_stride": self.ws.repo_root / "configs" / "forward_stride.yaml",
            "crossover": self.ws.repo_root / "configs" / "crossover.yaml",
        }
        p = cfg_map.get(technique)
        return load_rules_yaml(p) if (p and p.is_file()) else None

    def _run_core_extraction(
        self,
        video_path: Path,
        clip_id: str,
        cache: StepCache,
        folder_hint: Optional[str] = None,
        override_initial_points: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        """Run Steps 1-3 (auto-trim -> crop -> pose -> auto-classify -> auto-lock -> CoTracker3) with Drive caching."""
        # Step 0: Auto-trim active motion segment
        trim_info = cache.load("00_trim")
        trimmed_path = cache.root / "trimmed.mp4"
        if trim_info is None or not trimmed_path.is_file():
            trim_info = auto_trim_video(video_path, trimmed_path, pose_tracker=self.pose_tracker)
            cache.save("00_trim", trim_info)

        # Step 1: YOLOv8n skater tracking crop
        crop_data = cache.load("01_crop")
        cropped_path = cache.root / "cropped.mp4"
        if crop_data is None or not cropped_path.is_file():
            crop_data = self.cropper.run(trimmed_path, output_video_path=cropped_path)
            cache.save("01_crop", crop_data)

        # Step 2: MediaPipe 33-point skeleton + Kalman smoothing
        pose_data = cache.load("02_pose")
        if pose_data is None:
            pose_data = self.pose_tracker.run(cropped_path, crop_data=crop_data)
            cache.save("02_pose", pose_data)

        first_3 = _read_first_n_rgb_frames(trimmed_path, n=3)
        classification = classify_clip_attributes(
            pose_frames_px=pose_data["frames"],
            fps=trim_info["fps"],
            folder_hint=folder_hint,
            first_frame_rgb=first_3[0] if first_3 else None,
        )

        # Step 3: Auto-lock initial points (or manual override from Cell 4) + CoTracker3
        track_data = None if override_initial_points else cache.load("03_tracks")
        needs_manual_fix = False
        manual_fix_reason: Optional[str] = None
        lock_meta: Dict[str, Any] = {}

        if track_data is None:
            if override_initial_points:
                init_pts = override_initial_points
                lock_meta = {"source": "manual_override", "points": init_pts}
            else:
                lock = auto_lock_initial_points(
                    frames_rgb_3=first_3,
                    pose_px=pose_data["frames"][0] if pose_data["frames"] else {},
                    technique=classification["technique"],
                    surface=classification["surface"],
                )
                init_pts = lock.points
                needs_manual_fix = lock.needs_manual_fix
                manual_fix_reason = lock.manual_fix_reason
                lock_meta = {
                    "source": "auto_lock",
                    "stick_confidence": lock.stick_confidence,
                    "puck_confidence": lock.puck_confidence,
                    "points": init_pts,
                }

            if init_pts:
                try:
                    track_data = self.puck_tracker.run(trimmed_path, initial_points=init_pts, crop_data=None)
                    if "puck" in init_pts:
                        ok_puck, reason = validate_puck_track(track_data["frames"], frame_width=trim_info["width"])
                        if not ok_puck:
                            needs_manual_fix = True
                            manual_fix_reason = reason
                            # Strip noisy puck track while retaining clean stick & skeleton comparison
                            for tf in track_data["frames"]:
                                tf.pop("puck", None)
                except Exception as exc:
                    needs_manual_fix = True
                    manual_fix_reason = f"CoTracker3 追跡スキップ ({exc}) — 骨格比較のみで出力しました"
                    track_data = {"frames": [{} for _ in pose_data["frames"]]}
            else:
                track_data = {"frames": [{} for _ in pose_data["frames"]]}

            track_data["needs_manual_fix"] = needs_manual_fix
            track_data["manual_fix_reason"] = manual_fix_reason
            track_data["lock_meta"] = lock_meta
            cache.save("03_tracks", track_data)
        else:
            needs_manual_fix = bool(track_data.get("needs_manual_fix", False))
            manual_fix_reason = track_data.get("manual_fix_reason")
            lock_meta = track_data.get("lock_meta", {})

        return {
            "trimmed_path": trimmed_path,
            "trim_info": trim_info,
            "crop_data": crop_data,
            "pose_data": pose_data,
            "track_data": track_data,
            "classification": classification,
            "needs_manual_fix": needs_manual_fix,
            "manual_fix_reason": manual_fix_reason,
            "lock_meta": lock_meta,
        }

    def process_pro_queue(self) -> List[Dict[str, Any]]:
        """Cell 2: Auto-process every new video in pro_inputs/ into templates/pro/*.json."""
        pending = self.ws.list_pending_pro_inputs()
        registered: List[Dict[str, Any]] = []
        for clip in pending:
            cache = StepCache(self.ws.templates_pro / ".cache", clip_id=clip.clip_id)
            ext = self._run_core_extraction(clip.path, clip.clip_id, cache=cache, folder_hint=clip.folder_hint)
            tpl = assemble_full_result(
                clip_id=clip.clip_id,
                classification=ext["classification"],
                fps=ext["trim_info"]["fps"],
                pose_frames_px=ext["pose_data"]["frames"],
                track_frames_px=ext["track_data"]["frames"],
                crop_frames=ext["crop_data"]["frames"],
                mirror_x=False,
                pro_template=None,
                rules_config=None,
                extra_meta={
                    "is_custom_pro": True,
                    "trim_start_sec": ext["trim_info"]["start_sec"],
                    "trim_end_sec": ext["trim_info"]["end_sec"],
                },
            )
            out_json = self.ws.templates_pro / f"{clip.clip_id}.json"
            save_json(out_json, tpl, indent=2)
            self.ws.move_to_done(clip.path, is_pro=True)
            registered.append(
                {
                    "clip_id": clip.clip_id,
                    "technique": ext["classification"]["technique"],
                    "camera_angle": ext["classification"]["camera_angle"],
                    "handedness": ext["classification"]["handedness"],
                    "template_path": str(out_json),
                }
            )
        return registered

    def process_single_clip(
        self,
        clip: QueuedClip,
        pro_templates: List[Dict[str, Any]],
        override_initial_points: Optional[Dict[str, List[float]]] = None,
        move_when_done: bool = True,
    ) -> Dict[str, Any]:
        """Process one practice clip end-to-end into data.json, compare.mp4, and report.html."""
        out_dir = self.ws.output_dir_for(clip.clip_id)
        cache = StepCache(out_dir / ".cache", clip_id="steps")

        ext = self._run_core_extraction(
            clip.path,
            clip.clip_id,
            cache=cache,
            folder_hint=clip.folder_hint,
            override_initial_points=override_initial_points,
        )

        cls = ext["classification"]
        pro_tpl = match_best_pro_template(pro_templates, cls["technique"], cls["camera_angle"])
        rules_cfg = self._load_rules_for(cls["technique"])

        pro_hand = pro_tpl.get("meta", {}).get("handedness") if pro_tpl else None
        mirror_x = bool(pro_hand and pro_hand != cls["handedness"])

        result = assemble_full_result(
            clip_id=clip.clip_id,
            classification=cls,
            fps=ext["trim_info"]["fps"],
            pose_frames_px=ext["pose_data"]["frames"],
            track_frames_px=ext["track_data"]["frames"],
            crop_frames=ext["crop_data"]["frames"],
            mirror_x=mirror_x,
            pro_template=pro_tpl,
            rules_config=rules_cfg,
            extra_meta={
                "source_filename": clip.path.name,
                "trim_start_sec": ext["trim_info"]["start_sec"],
                "trim_end_sec": ext["trim_info"]["end_sec"],
                "video_width": ext["trim_info"]["width"],
                "video_height": ext["trim_info"]["height"],
                "needs_manual_fix": ext["needs_manual_fix"],
                "manual_fix_reason": ext["manual_fix_reason"],
                "auto_lock": ext["lock_meta"],
                "auto_classify": cls.get("diagnostics"),
            },
        )

        # Package 3 deliverables: data.json, report.html, compare.mp4
        data_json_path = out_dir / "data.json"
        report_html_path = out_dir / "report.html"
        compare_mp4_path = out_dir / "compare.mp4"

        save_json(data_json_path, result, indent=2)
        build_report_html(result, pro_template=pro_tpl, output_html_path=report_html_path)
        render_comparison_mp4(
            source_video_path=ext["trimmed_path"],
            analysis_data=result,
            pro_template=pro_tpl,
            output_mp4_path=compare_mp4_path,
        )

        if move_when_done and clip.path.is_file():
            self.ws.move_to_done(clip.path, is_pro=False)

        diffs = result.get("comparison", {}).get("diffs", [])
        top_issue = next((d["message"] for d in diffs if d["severity"] in ("critical", "warn")), "良好")
        return {
            "clip_id": clip.clip_id,
            "technique": cls["technique"],
            "camera_angle": cls["camera_angle"],
            "handedness": cls["handedness"],
            "surface": cls["surface"],
            "avg_knee_angle": result["summary"].get("avg_knee_angle"),
            "look_up_ratio": result["summary"].get("look_up_ratio"),
            "needs_manual_fix": ext["needs_manual_fix"],
            "top_issue": top_issue,
            "output_dir": str(out_dir),
            "compare_mp4": str(compare_mp4_path),
            "report_html": str(report_html_path),
            "data_json": str(data_json_path),
        }

    def process_input_queue(self) -> List[Dict[str, Any]]:
        """Cell 3: Process all pending videos in inputs/ safely (isolated per-clip error handling)."""
        pending = self.ws.list_pending_inputs()
        pro_templates = self.ws.load_all_pro_templates()
        summaries: List[Dict[str, Any]] = []

        for idx, clip in enumerate(pending, start=1):
            print(f"\n[{idx}/{len(pending)}] 解析開始: {clip.path.name} -> {clip.clip_id}")
            try:
                summary = self.process_single_clip(clip, pro_templates=pro_templates, move_when_done=True)
                status = "⚠ 要手動確認(セル4)" if summary["needs_manual_fix"] else "✅ 完了"
                print(f"  {status} | {summary['technique']}({summary['camera_angle']}) | {summary['top_issue']}")
                summaries.append(summary)
            except Exception as exc:
                print(f"  ❌ エラー（次のクリップへ続行します）: {exc}")
                summaries.append(
                    {
                        "clip_id": clip.clip_id,
                        "technique": "-",
                        "camera_angle": "-",
                        "needs_manual_fix": True,
                        "top_issue": f"エラー: {exc}",
                        "output_dir": str(self.ws.outputs / clip.clip_id),
                    }
                )
        return summaries
