"""Google Drive folder layout manager, model weight cache, and clip queue discovery."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


@dataclass
class QueuedClip:
    """A video file waiting in inputs/ or pro_inputs/."""

    path: Path
    clip_id: str
    folder_hint: Optional[str] = None  # "skating" | "handling" | "crossover" | None


class DriveWorkspace:
    """Manages MyDrive/HockeyAnalyzer/ folders and model caches."""

    def __init__(self, base_dir: str | Path, repo_root: Optional[str | Path] = None) -> None:
        self.base = Path(base_dir)
        self.repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent

        self.cache_models = self.base / "cache" / "models"
        self.pro_inputs = self.base / "pro_inputs"
        self.templates_pro = self.base / "templates" / "pro"
        self.inputs = self.base / "inputs"
        self.inputs_skating = self.inputs / "skating"
        self.inputs_handling = self.inputs / "handling"
        self.done = self.base / "done"
        self.done_pro = self.done / "pro"
        self.outputs = self.base / "outputs"

    def ensure_structure(self) -> None:
        """Create all required Drive folders and seed bundled pro templates if absent."""
        for folder in (
            self.cache_models,
            self.pro_inputs,
            self.templates_pro,
            self.inputs,
            self.inputs_skating,
            self.inputs_handling,
            self.done,
            self.done_pro,
            self.outputs,
        ):
            folder.mkdir(parents=True, exist_ok=True)

        # Configure PyTorch Hub / YOLO / MediaPipe model caches to persist on Google Drive
        os.environ["TORCH_HOME"] = str(self.cache_models / "torch")
        os.environ["HMA_MODEL_CACHE"] = str(self.cache_models)
        (self.cache_models / "torch").mkdir(parents=True, exist_ok=True)

        # Seed bundled pro templates (never overwrite user-created templates)
        bundled_pro = self.repo_root / "templates" / "pro"
        if bundled_pro.is_dir():
            for src in bundled_pro.glob("*.json"):
                dst = self.templates_pro / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)

    def _make_clip_id(self, video_path: Path) -> str:
        stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in video_path.stem).strip("_")
        if not stem:
            stem = "clip"
        # Prefix date only if stem doesn't already start with YYYYMMDD
        if len(stem) >= 8 and stem[:8].isdigit():
            return stem
        date_str = datetime.now().strftime("%Y%m%d")
        return f"{date_str}_{stem}"

    def list_pending_inputs(self) -> List[QueuedClip]:
        """Find all unprocessed practice clips in inputs/ and its optional technique subfolders."""
        clips: List[QueuedClip] = []
        if not self.inputs.is_dir():
            return clips

        # Top-level inputs/ (fully automatic technique detection)
        for p in sorted(self.inputs.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
                clips.append(QueuedClip(path=p, clip_id=self._make_clip_id(p), folder_hint=None))

        # Optional subfolders: inputs/skating/, inputs/handling/, inputs/crossover/
        for sub in sorted(self.inputs.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            hint = sub.name.lower()
            if hint not in ("skating", "forward_stride", "handling", "stickhandling", "crossover"):
                hint = None
            for p in sorted(sub.iterdir()):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
                    clips.append(QueuedClip(path=p, clip_id=self._make_clip_id(p), folder_hint=hint))

        return clips

    def list_pending_pro_inputs(self) -> List[QueuedClip]:
        """Find all unprocessed pro reference videos in pro_inputs/."""
        clips: List[QueuedClip] = []
        if not self.pro_inputs.is_dir():
            return clips
        for p in sorted(self.pro_inputs.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
                hint = None
                if p.parent != self.pro_inputs:
                    parent_name = p.parent.name.lower()
                    if parent_name in ("skating", "forward_stride", "handling", "stickhandling", "crossover"):
                        hint = parent_name
                stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in p.stem).strip("_")
                cid = stem if stem.startswith("pro_") else f"pro_{stem}"
                clips.append(QueuedClip(path=p, clip_id=cid, folder_hint=hint))
        return clips

    def move_to_done(self, video_path: Path, is_pro: bool = False) -> Path:
        """Move a completed video from inputs/ -> done/ (or pro_inputs/ -> done/pro/)."""
        target_dir = self.done_pro if is_pro else self.done
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / video_path.name
        if dst.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dst = target_dir / f"{video_path.stem}_{ts}{video_path.suffix}"
        shutil.move(str(video_path), str(dst))
        return dst

    def output_dir_for(self, clip_id: str) -> Path:
        out = self.outputs / clip_id
        out.mkdir(parents=True, exist_ok=True)
        return out

    def load_all_pro_templates(self) -> List[Dict]:
        """Load every template JSON in templates/pro/."""
        import json

        templates = []
        if not self.templates_pro.is_dir():
            return templates
        for p in sorted(self.templates_pro.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data.get("frames"), list) and data["frames"]:
                    data["_source_path"] = str(p)
                    templates.append(data)
            except Exception:
                continue
        return templates
