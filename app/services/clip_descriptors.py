"""
Clip Descriptor System — manages per-clip JSON sidecars that track metadata,
AI analysis results, and human review decisions.

Each video clip gets a .json sidecar alongside its .mp4:
  storage/cache_videos/vid-{hash}.json   (cached online clips)
  storage/local_videos/{name}.json       (local clips)
"""
import json
import os
import time
from typing import Dict, List, Optional

from loguru import logger

from app.models.schema import MaterialInfo
from app.utils import utils


class ClipDescriptor:
    """Represents the metadata and AI analysis for a single video clip."""

    def __init__(
        self,
        clip_id: str = "",
        file_path: str = "",
        provider: str = "",
        source_url: str = "",
        source_video_id: str = "",
        duration: float = 0.0,
        search_term: str = "",
        script_paragraph: int = -1,
        ai_description: str = "",
        ai_tags: Optional[List[str]] = None,
        ai_quality_score: Optional[float] = None,
        human_review: str = "keep",
        human_notes: str = "",
        replacement_for: Optional[str] = None,
        timeline_start: float = 0.0,
        timeline_end: float = 0.0,
        created_at: str = "",
        updated_at: str = "",
    ):
        self.clip_id = clip_id
        self.file_path = file_path
        self.provider = provider
        self.source_url = source_url
        self.source_video_id = source_video_id
        self.duration = duration
        self.search_term = search_term
        self.script_paragraph = script_paragraph
        self.ai_description = ai_description
        self.ai_tags = ai_tags or []
        self.ai_quality_score = ai_quality_score
        self.human_review = human_review  # "keep" | "replace" | "remove"
        self.human_notes = human_notes
        self.replacement_for = replacement_for
        self.timeline_start = timeline_start
        self.timeline_end = timeline_end
        self.created_at = created_at or time.strftime("%Y-%m-%dT%H:%M:%S")
        self.updated_at = updated_at or self.created_at

    def to_dict(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "file_path": self.file_path,
            "provider": self.provider,
            "source_url": self.source_url,
            "source_video_id": self.source_video_id,
            "duration": self.duration,
            "search_term": self.search_term,
            "script_paragraph": self.script_paragraph,
            "ai_description": self.ai_description,
            "ai_tags": self.ai_tags,
            "ai_quality_score": self.ai_quality_score,
            "human_review": self.human_review,
            "human_notes": self.human_notes,
            "replacement_for": self.replacement_for,
            "timeline_start": self.timeline_start,
            "timeline_end": self.timeline_end,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ClipDescriptor":
        return cls(**{k: v for k, v in data.items() if k in cls.__init__.__code__.co_varnames})

    @classmethod
    def from_material_info(
        cls,
        material: MaterialInfo,
        search_term: str = "",
        clip_id: str = "",
    ) -> "ClipDescriptor":
        """Create a descriptor from a MaterialInfo object."""
        file_path = getattr(material, "video_path", "") or getattr(material, "url", "")
        if not clip_id:
            # Generate clip_id from file path
            basename = os.path.basename(file_path)
            clip_id = os.path.splitext(basename)[0] if basename else "unknown"

        return cls(
            clip_id=clip_id,
            file_path=file_path,
            provider=getattr(material, "provider", ""),
            source_url=getattr(material, "url", ""),
            duration=getattr(material, "duration", 0),
            search_term=search_term,
        )


def _descriptor_path_for_clip(clip_path: str) -> str:
    """Return the JSON sidecar path for a given clip .mp4 path."""
    base, _ = os.path.splitext(clip_path)
    return f"{base}.json"


def load_descriptor(clip_path: str) -> Optional[ClipDescriptor]:
    """Load a descriptor from disk for the given clip path. Returns None if not found."""
    desc_path = _descriptor_path_for_clip(clip_path)
    if not os.path.exists(desc_path):
        return None
    try:
        with open(desc_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ClipDescriptor.from_dict(data)
    except Exception as e:
        logger.warning(f"failed to load descriptor for {clip_path}: {e}")
        return None


def save_descriptor(descriptor: ClipDescriptor) -> str:
    """Save a descriptor to disk next to its clip. Returns the descriptor path."""
    if not descriptor.file_path:
        logger.warning("cannot save descriptor: no file_path set")
        return ""

    desc_path = _descriptor_path_for_clip(descriptor.file_path)
    descriptor.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    try:
        os.makedirs(os.path.dirname(desc_path), exist_ok=True)
        with open(desc_path, "w", encoding="utf-8") as f:
            json.dump(descriptor.to_dict(), f, indent=2, ensure_ascii=False)
        logger.debug(f"saved descriptor: {desc_path}")
        return desc_path
    except Exception as e:
        logger.error(f"failed to save descriptor: {e}")
        return ""


def load_or_create_descriptor(
    clip_path: str,
    search_term: str = "",
    provider: str = "",
    source_url: str = "",
    duration: float = 0.0,
) -> ClipDescriptor:
    """Load existing descriptor or create a new one for a clip."""
    existing = load_descriptor(clip_path)
    if existing:
        # Update fields if provided
        if search_term and not existing.search_term:
            existing.search_term = search_term
        if provider and not existing.provider:
            existing.provider = provider
        if source_url and not existing.source_url:
            existing.source_url = source_url
        if duration > 0 and existing.duration == 0:
            existing.duration = duration
        return existing

    return ClipDescriptor(
        clip_id=os.path.splitext(os.path.basename(clip_path))[0],
        file_path=clip_path,
        provider=provider,
        source_url=source_url,
        duration=duration,
        search_term=search_term,
    )


def batch_load_descriptors(directory: str) -> List[ClipDescriptor]:
    """Load all descriptors from a directory (non-recursive)."""
    descriptors = []
    if not os.path.isdir(directory):
        return descriptors

    for filename in sorted(os.listdir(directory)):
        if filename.endswith(".json"):
            filepath = os.path.join(directory, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                descriptors.append(ClipDescriptor.from_dict(data))
            except Exception as e:
                logger.warning(f"failed to load descriptor {filepath}: {e}")

    return descriptors


def get_clips_without_descriptors(directory: str) -> List[str]:
    """Find all .mp4 files in a directory that lack a .json sidecar."""
    if not os.path.isdir(directory):
        return []

    clips_without = []
    for filename in sorted(os.listdir(directory)):
        if filename.endswith(".mp4"):
            filepath = os.path.join(directory, filename)
            desc_path = _descriptor_path_for_clip(filepath)
            if not os.path.exists(desc_path):
                clips_without.append(filepath)

    return clips_without


def get_task_clip_descriptors(task_id: str) -> List[ClipDescriptor]:
    """Load all clip descriptors associated with a task."""
    task_dir = utils.task_dir(task_id)
    manifest_path = os.path.join(task_dir, "clip_manifest.json")

    if not os.path.exists(manifest_path):
        return []

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as e:
        logger.warning(f"failed to load clip manifest for task {task_id}: {e}")
        return []

    descriptors = []
    for clip_info in manifest.get("clips", []):
        clip_path = clip_info.get("file_path", "")
        desc = load_descriptor(clip_path)
        if desc:
            # Override paragraph mapping from manifest
            if "script_paragraph" in clip_info:
                desc.script_paragraph = clip_info["script_paragraph"]
            if "time_start" in clip_info:
                desc.time_start = clip_info["time_start"]
            if "time_end" in clip_info:
                desc.time_end = clip_info["time_end"]
            descriptors.append(desc)
        else:
            # Create a minimal descriptor from manifest data
            desc = ClipDescriptor(
                clip_id=clip_info.get("clip_id", ""),
                file_path=clip_path,
                search_term=clip_info.get("search_term", ""),
                script_paragraph=clip_info.get("script_paragraph", -1),
                duration=clip_info.get("duration", 0),
            )
            descriptors.append(desc)

    return descriptors


def save_task_clip_manifest(
    task_id: str,
    clip_descriptors: List[ClipDescriptor],
    script_paragraphs: Optional[List[str]] = None,
):
    """Save a clip manifest for a task, mapping clips to script segments."""
    task_dir = utils.task_dir(task_id)
    manifest_path = os.path.join(task_dir, "clip_manifest.json")

    manifest = {
        "task_id": task_id,
        "clip_count": len(clip_descriptors),
        "script_paragraphs": script_paragraphs or [],
        "clips": [],
    }

    for i, desc in enumerate(clip_descriptors):
        clip_entry = {
            "clip_id": desc.clip_id,
            "file_path": desc.file_path,
            "search_term": desc.search_term,
            "script_paragraph": desc.script_paragraph,
            "duration": desc.duration,
            "ai_quality_score": desc.ai_quality_score,
            "human_review": desc.human_review,
        }
        # Add time range if available
        if hasattr(desc, "time_start"):
            clip_entry["time_start"] = desc.time_start
        if hasattr(desc, "time_end"):
            clip_entry["time_end"] = desc.time_end
        manifest["clips"].append(clip_entry)

    try:
        os.makedirs(task_dir, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        logger.info(f"saved clip manifest: {manifest_path}")
    except Exception as e:
        logger.error(f"failed to save clip manifest: {e}")


def get_library_stats(library_dir: str) -> dict:
    """Get statistics about the clip library in a directory."""
    total_clips = 0
    analyzed = 0
    reviewed = 0

    if not os.path.isdir(library_dir):
        return {"total_clips": 0, "analyzed": 0, "reviewed": 0}

    for filename in os.listdir(library_dir):
        if filename.endswith(".mp4"):
            total_clips += 1
            desc_path = os.path.join(
                library_dir, os.path.splitext(filename)[0] + ".json"
            )
            if os.path.exists(desc_path):
                try:
                    with open(desc_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if data.get("ai_description"):
                        analyzed += 1
                    if data.get("human_review") != "keep":
                        reviewed += 1
                except Exception:
                    pass

    return {"total_clips": total_clips, "analyzed": analyzed, "reviewed": reviewed}


def get_thumbnail_path(video_path: str) -> str:
    """Get the thumbnail path for a video clip (JPG extracted by ffmpeg)."""
    thumb_dir = os.path.join(os.path.dirname(video_path), "thumbnails")
    os.makedirs(thumb_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(thumb_dir, f"{base}.jpg")


def extract_thumbnail(video_path: str, force: bool = False) -> Optional[str]:
    """
    Extract a single frame thumbnail from a video clip using ffmpeg.
    Returns the thumbnail path, or None on failure.
    """
    import subprocess

    thumb_path = get_thumbnail_path(video_path)
    if os.path.exists(thumb_path) and not force:
        return thumb_path

    if not os.path.exists(video_path):
        return None

    try:
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-ss", "00:00:01",
            "-vframes", "1",
            "-q:v", "5",
            thumb_path,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and os.path.exists(thumb_path):
            return thumb_path
        # If 1s fails (short clip), try 0s
        cmd[4] = "00:00:00"
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and os.path.exists(thumb_path):
            return thumb_path
    except Exception as e:
        logger.warning(f"thumbnail extraction failed for {video_path}: {e}")
    return None


def batch_extract_thumbnails(directory: str, force: bool = False) -> int:
    """Extract thumbnails for all .mp4 files in a directory. Returns count of thumbnails created."""
    count = 0
    if not os.path.isdir(directory):
        return 0
    for filename in os.listdir(directory):
        if filename.endswith(".mp4"):
            video_path = os.path.join(directory, filename)
            thumb = extract_thumbnail(video_path, force=force)
            if thumb:
                count += 1
    return count
