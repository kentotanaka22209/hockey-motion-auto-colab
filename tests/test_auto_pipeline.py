"""Unit tests for Route B hands-off Colab automation modules."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.auto_classifier import classify_clip_attributes
from src.auto_locker import auto_lock_initial_points, auto_lock_puck_point, validate_puck_track
from src.auto_trim import find_active_time_window
from src.comparator import match_best_pro_template
from src.drive_manager import DriveWorkspace
from src.report_builder import build_report_html

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_drive_workspace_structure_and_queue_discovery(tmp_path):
    ws = DriveWorkspace(tmp_path / "HockeyAnalyzer", repo_root=REPO_ROOT)
    ws.ensure_structure()

    assert ws.cache_models.is_dir()
    assert ws.inputs_skating.is_dir()
    assert ws.inputs_handling.is_dir()
    assert len(ws.load_all_pro_templates()) >= 3

    # Drop mock clips in root inputs/, inputs/skating/, inputs/handling/, and pro_inputs/
    f_root = ws.inputs / "clip_auto.mp4"
    f_skate = ws.inputs_skating / "stride_01.mov"
    f_hand = ws.inputs_handling / "deke_01.mp4"
    f_pro = ws.pro_inputs / "nhl_stride.mp4"
    for f in (f_root, f_skate, f_hand, f_pro):
        f.write_bytes(b"mock")

    pending = ws.list_pending_inputs()
    hints = {c.path.name: c.folder_hint for c in pending}
    assert hints == {"clip_auto.mp4": None, "stride_01.mov": "skating", "deke_01.mp4": "handling"}

    pro_pending = ws.list_pending_pro_inputs()
    assert len(pro_pending) == 1 and pro_pending[0].clip_id == "pro_nhl_stride"

    moved = ws.move_to_done(f_root, is_pro=False)
    assert moved.is_file() and not f_root.exists()


def test_auto_trim_cuts_idle_and_caps_at_20s():
    # 30 seconds at 10fps (300 samples): idle 0..5s, active 5..12s, idle 12..30s
    fps = 10.0
    poses = []
    for i in range(300):
        t = i / fps
        active = 5.0 <= t <= 12.0
        shift = 25.0 * math.sin(6.0 * t) if active else 0.0
        poses.append(
            {
                "l_shoulder": [200.0, 100.0],
                "r_shoulder": [260.0, 100.0],
                "l_hip": [210.0 + shift * 0.4, 200.0],
                "r_hip": [250.0 + shift * 0.4, 200.0],
                "l_wrist": [190.0 + shift, 160.0],
                "r_wrist": [260.0 + shift, 185.0],
            }
        )
    s, e = find_active_time_window(poses, sample_fps=fps, total_duration_sec=30.0, margin_sec=0.5, max_duration_sec=20.0)
    assert 3.5 <= s <= 5.5
    assert 11.5 <= e <= 14.0
    assert (e - s) <= 20.0

    # Long continuous 40s active clip must be capped at 20.0s
    long_poses = [
        {
            "l_shoulder": [200.0, 100.0],
            "r_shoulder": [260.0, 100.0],
            "l_hip": [210.0 + 15.0 * math.sin(i * 0.5), 200.0],
            "r_hip": [250.0 + 15.0 * math.sin(i * 0.5), 200.0],
            "l_wrist": [190.0 + 30.0 * math.sin(i * 0.6), 160.0],
            "r_wrist": [260.0 + 30.0 * math.sin(i * 0.6), 185.0],
        }
        for i in range(400)
    ]
    s2, e2 = find_active_time_window(long_poses, sample_fps=10.0, total_duration_sec=40.0, max_duration_sec=20.0)
    assert (e2 - s2) <= 20.05


def test_auto_classifier_angle_handedness_surface_and_folder_hint():
    # Side view, left-handed (r_wrist higher = smaller Y), bright ice floor
    side_poses = [
        {
            "l_shoulder": [300.0, 100.0],
            "r_shoulder": [315.0, 100.0],
            "l_hip": [300.0, 220.0],
            "r_hip": [312.0, 220.0],
            "l_wrist": [340.0, 195.0],  # lower = bottom hand
            "r_wrist": [325.0, 155.0],  # higher = top hand -> left-handed
        }
        for _ in range(30)
    ]
    ice_frame = np.full((360, 640, 3), 230, dtype=np.uint8)
    cls = classify_clip_attributes(side_poses, fps=30.0, folder_hint=None, first_frame_rgb=ice_frame)
    assert cls["camera_angle"] == "side"
    assert cls["handedness"] == "left"
    assert cls["technique"] == "forward_stride"
    assert cls["surface"] == "ice"

    # Subfolder override forces stickhandling even on ambiguous motion
    cls_hint = classify_clip_attributes(side_poses, fps=30.0, folder_hint="handling")
    assert cls_hint["technique"] == "stickhandling"
    assert cls_hint["decision_source"] == "folder_hint:handling"


def test_auto_locker_finds_moving_green_puck_and_safety_valve_triggers_when_missing():
    W, H = 320, 240
    frames_3 = []
    for k in range(3):
        img = np.full((H, W, 3), (115, 118, 122), dtype=np.uint8)
        px = 148 + k * 14
        py = 204
        img[py - 5 : py + 5, px - 7 : px + 7] = (40, 230, 80)
        frames_3.append(img)

    pose0 = {
        "l_shoulder": [130, 60], "r_shoulder": [190, 60],
        "l_hip": [142, 120], "r_hip": [178, 120],
        "l_wrist": [126, 98], "r_wrist": [178, 126],
        "l_ankle": [132, 194], "r_ankle": [188, 194],
        "l_foot": [126, 206], "r_foot": [194, 206],
    }

    lock = auto_lock_initial_points(frames_3, pose0, technique="stickhandling", surface="inline")
    assert "stick_top" in lock.points and "blade_heel" in lock.points
    assert "puck" in lock.points
    assert abs(lock.points["puck"][0] - 162) < 12
    assert lock.needs_manual_fix is False

    # Blank gray frames with no puck -> safety valve must set needs_manual_fix=True without raising
    blank_3 = [np.full((H, W, 3), 120, dtype=np.uint8) for _ in range(3)]
    lock_blank = auto_lock_initial_points(blank_3, pose0, technique="stickhandling", surface="inline")
    assert lock_blank.needs_manual_fix is True
    assert lock_blank.manual_fix_reason is not None

    # Validate puck track rejects low visibility
    bad_track = [{"puck": [100.0, 200.0, 0.1]} for _ in range(20)]
    ok, msg = validate_puck_track(bad_track, frame_width=640)
    assert ok is False and msg is not None


def test_match_best_pro_template_prefers_exact_and_custom():
    templates = [
        {"meta": {"clip_id": "bundled_handling", "technique": "stickhandling", "camera_angle": "front"}},
        {"meta": {"clip_id": "custom_handling", "technique": "stickhandling", "camera_angle": "front", "is_custom_pro": True}},
        {"meta": {"clip_id": "bundled_stride", "technique": "forward_stride", "camera_angle": "side"}},
    ]
    best = match_best_pro_template(templates, "stickhandling", "front")
    assert best["meta"]["clip_id"] == "custom_handling"
    best_s = match_best_pro_template(templates, "forward_stride", "side")
    assert best_s["meta"]["clip_id"] == "bundled_stride"


def test_run_all_notebook_has_four_code_cells_and_report_html_embeds_data(tmp_path):
    nb = json.loads((REPO_ROOT / "run_all.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4

    sample_pro = json.loads((REPO_ROOT / "templates/pro/pro_handling_front_01.json").read_text(encoding="utf-8"))
    out_html = tmp_path / "report.html"
    html = build_report_html(sample_pro, pro_template=sample_pro, output_html_path=out_html)
    assert out_html.is_file()
    assert 'id="embedded-mine"' in html
    assert 'id="embedded-pro"' in html
    assert sample_pro["meta"]["clip_id"] in html


def test_user_config_and_threshold_overrides(tmp_path):
    from src.user_config import ThresholdOverrides, UserConfig, apply_threshold_overrides, hex_to_bgr
    from src.comparator import load_rules_yaml

    assert hex_to_bgr("#22d3ee") == (238, 211, 34)
    cfg = UserConfig.load_or_create(tmp_path / "user_config.yaml")
    assert (tmp_path / "user_config.yaml").is_file()
    assert cfg.render.layout == "side_by_side"
    assert cfg.render.show_pro_real_video is True

    rules = load_rules_yaml(REPO_ROOT / "configs/stickhandling.yaml")
    updated = apply_threshold_overrides(
        rules,
        ThresholdOverrides(knee_warn_delta_deg=8.0, target_look_up_ratio=0.90),
    )
    assert updated["checks"]["avg_knee_angle"]["warn_delta_deg"] == 8.0
    assert updated["checks"]["look_up_ratio"]["min_value"] == 0.90


def test_site_publisher_compact_and_manifest_upload(monkeypatch, tmp_path):
    from src.site_publisher import GitHubSitePublisher, compact_data_for_web, make_manifest_entry
    from src.user_config import PublishConfig

    sample_pro = json.loads((REPO_ROOT / "templates/pro/pro_handling_front_01.json").read_text(encoding="utf-8"))
    web = compact_data_for_web(sample_pro, target_fps=30.0)
    assert len(web["frames"]) == len(sample_pro["frames"])

    entry = make_manifest_entry(sample_pro, has_mp4=True, pro_has_real_video=True)
    assert entry["has_mp4"] is True
    assert entry["pro_has_real_video"] is True
    assert entry["mp4_url"].endswith("/compare.mp4")

    # Verify mocked GitHub publish writes data.json, compare.mp4, and manifest.json
    uploaded = {}
    pub = GitHubSitePublisher(PublishConfig(enabled=True, publish_mp4=True), token="fake_tok")
    monkeypatch.setattr(pub, "_get_file_sha_and_bytes", lambda path: (None, None))
    monkeypatch.setattr(pub, "_put_file", lambda path, data, msg: uploaded.setdefault(path, data) and path)

    fake_mp4 = tmp_path / "compare.mp4"
    fake_mp4.write_bytes(b"0" * 1024)
    res = pub.publish_clip(sample_pro, compare_mp4_path=fake_mp4, pro_has_real_video=True)
    assert res["published"] is True
    assert res["has_mp4"] is True
    assert f"docs/clips/{sample_pro['meta']['clip_id']}/data.json" in uploaded
    assert f"docs/clips/{sample_pro['meta']['clip_id']}/compare.mp4" in uploaded
    assert "docs/clips/manifest.json" in uploaded

    # Also verify seeded portal manifest is valid
    seeded = json.loads((REPO_ROOT / "docs/clips/manifest.json").read_text(encoding="utf-8"))
    assert len(seeded["clips"]) >= 2
    assert len(seeded["pro_templates"]) >= 3

