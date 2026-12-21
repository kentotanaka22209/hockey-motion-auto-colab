"""Auto-publish analyzed clips (data.json, compact compare.mp4, manifest.json) to GitHub Pages portal."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .user_config import PublishConfig


def _compress_mp4_for_web(src_mp4: Path, dst_mp4: Path, max_mb: float = 12.0) -> Path:
    """Ensure compare.mp4 is web-friendly H.264 and under max_mb for smooth GitHub Pages streaming."""
    size_mb = src_mp4.stat().st_size / (1024.0 * 1024.0)
    if size_mb <= max_mb:
        shutil.copy2(src_mp4, dst_mp4)
        return dst_mp4

    if not shutil.which("ffmpeg"):
        shutil.copy2(src_mp4, dst_mp4)
        return dst_mp4

    # Re-encode at 960px wide with CRF 28 to fit comfortably under max_mb
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src_mp4),
        "-vf", "scale='min(960,iw)':-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst_mp4),
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode == 0 and dst_mp4.is_file():
        return dst_mp4
    shutil.copy2(src_mp4, dst_mp4)
    return dst_mp4


def compact_data_for_web(analysis_data: Dict[str, Any], target_fps: float = 30.0) -> Dict[str, Any]:
    """Create a lightweight web-ready copy of data.json (~100-200KB) for instant portal loading."""
    frames = analysis_data.get("frames", [])
    src_fps = float(analysis_data.get("meta", {}).get("fps", 30.0)) or 30.0
    stride = max(1, int(round(src_fps / target_fps))) if src_fps > target_fps * 1.3 else 1

    sampled = frames[::stride]
    compact_frames = []
    for idx, f in enumerate(sampled):
        compact_frames.append(
            {
                "t": round(idx / (src_fps / stride), 3),
                "pose_norm": f.get("pose_norm", {}),
                "tracks_norm": f.get("tracks_norm", {}),
                "metrics": f.get("metrics", {}),
            }
        )

    meta = dict(analysis_data.get("meta", {}))
    meta["fps"] = round(src_fps / stride, 2)
    meta["frame_count"] = len(compact_frames)

    comp = dict(analysis_data.get("comparison", {}))
    if "dtw_align_map" in comp and comp["dtw_align_map"]:
        comp["dtw_align_map"] = comp["dtw_align_map"][::stride]
    if "diffs" in comp:
        new_diffs = []
        for d in comp["diffs"]:
            nd = dict(d)
            if "worst_frame" in nd and nd["worst_frame"] is not None:
                nd["worst_frame"] = min(max(0, len(compact_frames) - 1), int(nd["worst_frame"]) // stride)
            new_diffs.append(nd)
        comp["diffs"] = new_diffs

    return {
        "meta": meta,
        "summary": analysis_data.get("summary", {}),
        "frames": compact_frames,
        "comparison": comp,
    }


def make_manifest_entry(
    analysis_data: Dict[str, Any],
    has_mp4: bool,
    pro_has_real_video: bool = False,
) -> Dict[str, Any]:
    """Build a summary index entry for docs/clips/manifest.json."""
    meta = analysis_data.get("meta", {})
    summary = analysis_data.get("summary", {})
    diffs = analysis_data.get("comparison", {}).get("diffs", [])
    clip_id = meta.get("clip_id", "clip")
    top_issue = next((d.get("message", "") for d in diffs if d.get("severity") in ("critical", "warn")), "良好")
    warn_count = sum(1 for d in diffs if d.get("severity") in ("critical", "warn"))

    return {
        "clip_id": clip_id,
        "created_at": meta.get("created_at", ""),
        "technique": meta.get("technique", "stickhandling"),
        "camera_angle": meta.get("camera_angle", "front"),
        "handedness": meta.get("handedness", "right"),
        "surface": meta.get("surface", "inline"),
        "pro_template_id": analysis_data.get("comparison", {}).get("pro_template_id"),
        "pro_has_real_video": pro_has_real_video,
        "has_mp4": has_mp4,
        "needs_manual_fix": bool(meta.get("needs_manual_fix", False)),
        "warn_count": warn_count,
        "top_issue": top_issue,
        "summary": summary,
        "data_url": f"./clips/{clip_id}/data.json",
        "mp4_url": f"./clips/{clip_id}/compare.mp4" if has_mp4 else None,
    }


class GitHubSitePublisher:
    """Publishes clip JSONs, compare.mp4, and manifest.json to GitHub Pages via GitHub Contents API."""

    def __init__(self, config: PublishConfig, token: Optional[str] = None) -> None:
        self.cfg = config
        self.token = token or os.environ.get("GITHUB_TOKEN") or self._try_colab_secret()

    @staticmethod
    def _try_colab_secret() -> Optional[str]:
        try:
            from google.colab import userdata

            return userdata.get("GITHUB_TOKEN")
        except Exception:
            return None

    @property
    def is_ready(self) -> bool:
        return bool(self.cfg.enabled and self.token and self.cfg.github_repo)

    def _api_request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"https://api.github.com/repos/{self.cfg.github_repo}/contents/{path.lstrip('/')}"
        if method == "GET":
            url += f"?ref={self.cfg.github_branch}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "hockey-motion-auto-colab",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_file_sha_and_bytes(self, repo_path: str) -> tuple[Optional[str], Optional[bytes]]:
        try:
            res = self._api_request("GET", repo_path)
            sha = res.get("sha")
            raw_b64 = res.get("content", "")
            content = base64.b64decode(raw_b64) if raw_b64 else None
            return sha, content
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None, None
            raise

    def _put_file(self, repo_path: str, content_bytes: bytes, message: str) -> str:
        sha, _ = self._get_file_sha_and_bytes(repo_path)
        payload: Dict[str, Any] = {
            "message": message,
            "content": base64.b64encode(content_bytes).decode("ascii"),
            "branch": self.cfg.github_branch,
        }
        if sha:
            payload["sha"] = sha
        res = self._api_request("PUT", repo_path, payload)
        return res.get("content", {}).get("html_url", "")

    def publish_clip(
        self,
        analysis_data: Dict[str, Any],
        compare_mp4_path: Optional[Path] = None,
        pro_template: Optional[Dict[str, Any]] = None,
        pro_has_real_video: bool = False,
    ) -> Dict[str, Any]:
        """Upload clip data.json, optional compare.mp4, custom pro template, and update manifest.json."""
        if not self.is_ready:
            return {"published": False, "reason": "GITHUB_TOKEN が未設定のためサイト公開をスキップしました"}

        clip_id = analysis_data.get("meta", {}).get("clip_id", "clip")
        web_data = compact_data_for_web(analysis_data)
        data_bytes = json.dumps(web_data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._put_file(f"docs/clips/{clip_id}/data.json", data_bytes, f"Publish clip data: {clip_id}")

        # Upload custom Pro template JSON if present so portal can render its skeleton too
        if pro_template and pro_template.get("meta", {}).get("is_custom_pro"):
            pro_id = pro_template["meta"].get("clip_id", "pro_custom")
            compact_pro = compact_data_for_web(pro_template)
            pro_bytes = json.dumps(compact_pro, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._put_file(f"docs/templates/pro/{pro_id}.json", pro_bytes, f"Publish custom pro template: {pro_id}")

        uploaded_mp4 = False
        if self.cfg.publish_mp4 and compare_mp4_path and compare_mp4_path.is_file():
            tmp_web_mp4 = compare_mp4_path.with_suffix(".web.mp4")
            try:
                _compress_mp4_for_web(compare_mp4_path, tmp_web_mp4, max_mb=self.cfg.max_mp4_mb)
                size_mb = tmp_web_mp4.stat().st_size / (1024.0 * 1024.0)
                if size_mb <= 45.0:  # Stay safely under GitHub API 50MB base64 ceiling
                    self._put_file(
                        f"docs/clips/{clip_id}/compare.mp4",
                        tmp_web_mp4.read_bytes(),
                        f"Publish compare.mp4: {clip_id}",
                    )
                    uploaded_mp4 = True
            finally:
                tmp_web_mp4.unlink(missing_ok=True)

        # Update docs/clips/manifest.json
        _, existing_bytes = self._get_file_sha_and_bytes("docs/clips/manifest.json")
        manifest: Dict[str, Any] = {"clips": [], "updated_at": ""}
        if existing_bytes:
            try:
                manifest = json.loads(existing_bytes.decode("utf-8"))
            except Exception:
                manifest = {"clips": [], "updated_at": ""}

        new_entry = make_manifest_entry(analysis_data, has_mp4=uploaded_mp4, pro_has_real_video=pro_has_real_video)
        clips: List[Dict[str, Any]] = [c for c in manifest.get("clips", []) if c.get("clip_id") != clip_id]
        clips.insert(0, new_entry)
        manifest["clips"] = clips
        manifest["updated_at"] = new_entry["created_at"]

        self._put_file(
            "docs/clips/manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            f"Update portal manifest for {clip_id}",
        )

        portal_link = f"{self.cfg.site_url.rstrip('/')}/?clip={clip_id}"
        return {
            "published": True,
            "clip_id": clip_id,
            "has_mp4": uploaded_mp4,
            "portal_url": portal_link,
        }
