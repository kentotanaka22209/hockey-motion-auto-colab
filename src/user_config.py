"""Customizable user settings (video layout, colors, speed, thresholds, auto-publish)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


def hex_to_bgr(hex_color: str, fallback: Tuple[int, int, int] = (238, 211, 34)) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' hex string into OpenCV (B, G, R) tuple."""
    s = (hex_color or "").strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return fallback


@dataclass
class RenderConfig:
    """Visual and layout customization for compare.mp4 rendering."""

    layout: str = "side_by_side"  # "side_by_side" | "overlay_on_mine" | "triple_view"
    playback_speed: float = 0.5   # 0.25 | 0.5 | 1.0
    show_skeleton: bool = True
    show_stick: bool = True
    show_puck_trail: bool = True
    show_hud: bool = True
    show_summary_bar: bool = True
    show_pro_real_video: bool = True  # Use Pro real MP4 + skeleton overlay whenever available
    mine_color: str = "#22d3ee"       # Cyan
    pro_color: str = "#fb923c"        # Orange
    puck_color: str = "#4ade80"       # Neon green
    line_thickness: int = 3
    trail_frames: int = 32
    pro_overlay_alpha: float = 0.85


@dataclass
class ThresholdOverrides:
    """Optional custom coaching threshold overrides applied on top of configs/*.yaml."""

    knee_warn_delta_deg: Optional[float] = None
    torso_warn_delta_deg: Optional[float] = None
    target_look_up_ratio: Optional[float] = None
    puck_zone_min_ratio: Optional[float] = None
    hip_bounce_max: Optional[float] = None
    stride_symmetry_min_pct: Optional[float] = None


@dataclass
class PublishConfig:
    """Automatic upload settings to the unified GitHub Pages portal."""

    enabled: bool = True
    github_repo: str = "kentotanaka22209/hockey-motion-auto-colab"
    github_branch: str = "main"
    publish_mp4: bool = True
    max_mp4_mb: float = 12.0
    site_url: str = "https://kentotanaka22209.github.io/hockey-motion-auto-colab/"


@dataclass
class UserConfig:
    """Top-level user customization loaded from MyDrive/HockeyAnalyzer/user_config.yaml."""

    render: RenderConfig = field(default_factory=RenderConfig)
    thresholds: ThresholdOverrides = field(default_factory=ThresholdOverrides)
    publish: PublishConfig = field(default_factory=PublishConfig)
    force_technique: str = "auto"      # "auto" | "stickhandling" | "forward_stride" | "crossover"
    force_surface: str = "auto"        # "auto" | "ice" | "inline"
    force_pro_template: str = "auto"   # "auto" or specific clip_id in templates/pro/
    auto_trim: bool = True
    max_clip_sec: float = 20.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "UserConfig":
        if not raw:
            return cls()
        r_raw = raw.get("render") or {}
        t_raw = raw.get("thresholds") or {}
        p_raw = raw.get("publish") or {}

        render_fields = {k: v for k, v in r_raw.items() if k in RenderConfig.__dataclass_fields__}
        thresh_fields = {k: v for k, v in t_raw.items() if k in ThresholdOverrides.__dataclass_fields__}
        pub_fields = {k: v for k, v in p_raw.items() if k in PublishConfig.__dataclass_fields__}

        return cls(
            render=RenderConfig(**render_fields),
            thresholds=ThresholdOverrides(**thresh_fields),
            publish=PublishConfig(**pub_fields),
            force_technique=str(raw.get("force_technique", "auto")),
            force_surface=str(raw.get("force_surface", "auto")),
            force_pro_template=str(raw.get("force_pro_template", "auto")),
            auto_trim=bool(raw.get("auto_trim", True)),
            max_clip_sec=float(raw.get("max_clip_sec", 20.0)),
        )

    @classmethod
    def load_or_create(cls, yaml_path: str | Path) -> "UserConfig":
        p = Path(yaml_path)
        if p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            return cls.from_dict(data)
        cfg = cls()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
        return cfg


def apply_threshold_overrides(
    rules_config: Optional[Dict[str, Any]],
    overrides: ThresholdOverrides,
) -> Optional[Dict[str, Any]]:
    """Return a copy of rules_config with user-customized coaching thresholds applied."""
    if not rules_config:
        return rules_config
    import copy

    cfg = copy.deepcopy(rules_config)
    checks = cfg.get("checks", {})

    if overrides.knee_warn_delta_deg is not None and "avg_knee_angle" in checks:
        checks["avg_knee_angle"]["warn_delta_deg"] = float(overrides.knee_warn_delta_deg)
    if overrides.torso_warn_delta_deg is not None and "avg_torso_lean_deg" in checks:
        checks["avg_torso_lean_deg"]["warn_delta_deg"] = float(overrides.torso_warn_delta_deg)
    if overrides.target_look_up_ratio is not None and "look_up_ratio" in checks:
        checks["look_up_ratio"]["min_value"] = float(overrides.target_look_up_ratio)
    if overrides.puck_zone_min_ratio is not None and "puck_zone_width" in checks:
        checks["puck_zone_width"]["min_ratio"] = float(overrides.puck_zone_min_ratio)
    if overrides.hip_bounce_max is not None and "hip_vertical_std" in checks:
        checks["hip_vertical_std"]["max_value"] = float(overrides.hip_bounce_max)
    if overrides.stride_symmetry_min_pct is not None and "stride_symmetry_pct" in checks:
        checks["stride_symmetry_pct"]["min_value"] = float(overrides.stride_symmetry_min_pct)

    return cfg
