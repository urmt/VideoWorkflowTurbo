"""
Resume state manager for MoneyPrinterTurbo.

Tracks which pipeline stages completed successfully so that retries can skip
re-doing expensive work (TTS, downloads, video encoding) when the artifacts
are still valid on disk.

Stage order:
    script -> terms -> audio -> subtitle -> materials -> combine -> final

Artifacts validated before reuse:
    - script.json  (exists, non-empty)
    - audio.mp3    (exists, non-zero size)
    - subtitle.srt (exists if subtitles enabled)
    - combined-N.mp4 (ffmpeg probe: valid video stream)
    - final-N.mp4    (ffmpeg probe: valid video + audio streams)
"""

import hashlib
import json
import os
import subprocess
from os import path

from loguru import logger

from app.utils import utils

STAGE_ORDER = ["script", "terms", "audio", "subtitle", "materials", "combine", "final"]

RESUME_FILE = "resume_state.json"


def _task_resume_path(task_id: str) -> str:
    return path.join(utils.task_dir(task_id), RESUME_FILE)


def _hash_params(params) -> str:
    """
    Build a deterministic hash of the params that affect output.
    If the user changes voice, font, aspect ratio, etc. between runs,
    the hash won't match and we skip resume.
    """
    relevant_fields = {
        "video_subject": getattr(params, "video_subject", ""),
        "video_script": getattr(params, "video_script", ""),
        "video_aspect": str(getattr(params, "video_aspect", "")),
        "video_concat_mode": str(getattr(params, "video_concat_mode", "")),
        "video_transition_mode": str(getattr(params, "video_transition_mode", "")),
        "video_clip_duration": getattr(params, "video_clip_duration", 5),
        "match_materials_to_script": getattr(params, "match_materials_to_script", False),
        "video_count": getattr(params, "video_count", 1),
        "video_source": getattr(params, "video_source", "pexels"),
        "voice_name": getattr(params, "voice_name", ""),
        "voice_rate": getattr(params, "voice_rate", 1.0),
        "voice_volume": getattr(params, "voice_volume", 1.0),
        "bgm_type": getattr(params, "bgm_type", "random"),
        "bgm_file": getattr(params, "bgm_file", ""),
        "bgm_volume": getattr(params, "bgm_volume", 0.2),
        "subtitle_enabled": getattr(params, "subtitle_enabled", True),
        "subtitle_position": getattr(params, "subtitle_position", "bottom"),
        "font_name": getattr(params, "font_name", ""),
        "text_fore_color": getattr(params, "text_fore_color", "#FFFFFF"),
        "text_background_color": str(getattr(params, "text_background_color", True)),
        "rounded_subtitle_background": getattr(params, "rounded_subtitle_background", False),
        "font_size": getattr(params, "font_size", 60),
        "stroke_color": getattr(params, "stroke_color", "#000000"),
        "stroke_width": getattr(params, "stroke_width", 1.5),
        "video_language": getattr(params, "video_language", ""),
        "custom_audio_file": getattr(params, "custom_audio_file", None),
        "video_materials": str(getattr(params, "video_materials", None)),
    }
    raw = json.dumps(relevant_fields, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _validate_file(filepath: str, min_size: int = 1) -> bool:
    """Check file exists and has at least min_size bytes."""
    if not filepath or not path.isfile(filepath):
        return False
    try:
        return os.path.getsize(filepath) >= min_size
    except OSError:
        return False


def _validate_video_file(filepath: str) -> bool:
    """
    Use ffmpeg to probe whether the file is a valid video.
    Returns True if the file has at least one video stream.
    """
    if not _validate_file(filepath, min_size=1024):
        return False
    try:
        result = subprocess.run(
            [
                utils.get_ffmpeg_binary(),
                "-v", "error",
                "-i", filepath,
                "-f", "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        # If ffmpeg probe fails, fall back to size check
        return _validate_file(filepath, min_size=10240)


def _validate_audio_file(filepath: str) -> bool:
    """Validate audio file exists and is non-trivial size."""
    return _validate_file(filepath, min_size=1024)


def _load_resume_state(task_id: str) -> dict | None:
    """Load resume state from disk. Returns None if not found or invalid."""
    resume_path = _task_resume_path(task_id)
    if not path.isfile(resume_path):
        return None
    try:
        with open(resume_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if not isinstance(state, dict) or "completed_stages" not in state:
            return None
        return state
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(f"failed to load resume state: {exc}")
        return None


def _save_resume_state(task_id: str, state: dict) -> None:
    """Persist resume state to disk."""
    resume_path = _task_resume_path(task_id)
    try:
        with open(resume_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
    except OSError as exc:
        logger.warning(f"failed to save resume state: {exc}")


def _validate_artifacts(task_id: str, stage: str, state: dict) -> bool:
    """
    Validate that artifacts for a completed stage are still usable.
    Returns True if the stage's outputs are valid on disk.
    """
    task_dir = utils.task_dir(task_id)

    if stage == "script":
        # Script is stored in resume_state.json at this stage (script.json
        # isn't created until after the "terms" stage via save_script_data).
        return bool(state.get("video_script", "").strip())

    if stage == "audio":
        audio_file = path.join(task_dir, "audio.mp3")
        return _validate_audio_file(audio_file)

    if stage == "subtitle":
        # Subtitle might be empty string if disabled - that's fine
        if not state.get("subtitle_path"):
            return True
        subtitle_file = path.join(task_dir, "subtitle.srt")
        return _validate_file(subtitle_file, min_size=1)

    if stage == "combine":
        # Check that combined videos exist and are valid
        video_count = state.get("video_count", 1)
        for i in range(1, video_count + 1):
            combined = path.join(task_dir, f"combined-{i}.mp4")
            if not _validate_video_file(combined):
                return False
        return True

    if stage == "final":
        video_count = state.get("video_count", 1)
        for i in range(1, video_count + 1):
            final = path.join(task_dir, f"final-{i}.mp4")
            if not _validate_video_file(final):
                return False
        return True

    # stages: terms, materials - no specific artifact to validate beyond script
    return True


def check_resume(task_id: str, params) -> dict | None:
    """
    Check if a previous run can be resumed.

    Returns a dict with:
        - resume_from: stage name to resume from (first incomplete stage)
        - video_script: saved script (if available)
        - video_terms: saved terms (if available)
        - audio_file: saved audio path (if available)
        - audio_duration: saved audio duration (if available)
        - subtitle_path: saved subtitle path (if available)
        - downloaded_videos: saved material list (if available)

    Returns None if resume is not possible.
    """
    state = _load_resume_state(task_id)
    if state is None:
        return None

    # Check if params match
    saved_hash = state.get("params_hash", "")
    current_hash = _hash_params(params)
    if saved_hash != current_hash:
        logger.info("resume skipped: params changed since last run")
        return None

    completed = state.get("completed_stages", [])
    if not completed:
        return None

    # Find the first incomplete stage
    resume_from = None
    for stage in STAGE_ORDER:
        if stage not in completed:
            resume_from = stage
            break

    if resume_from is None:
        # All stages completed - nothing to resume
        return None

    # Validate artifacts for all completed stages
    for stage in completed:
        if not _validate_artifacts(task_id, stage, state):
            logger.info(f"resume aborted: artifact invalid for stage '{stage}'")
            return None

    logger.info(
        f"resuming task {task_id} from stage '{resume_from}' "
        f"(completed: {', '.join(completed)})"
    )

    result = {"resume_from": resume_from}

    # Restore saved artifacts
    task_dir = utils.task_dir(task_id)

    if "script" in completed:
        # Script text is always in resume_state (script.json may not exist yet
        # if we haven't passed the "terms" stage).
        result["video_script"] = state.get("video_script", "")
        result["video_terms"] = state.get("video_terms", "")

        # If script.json exists on disk, prefer its content
        script_file = path.join(task_dir, "script.json")
        if path.isfile(script_file):
            try:
                with open(script_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                result["video_script"] = data.get("script", result["video_script"])
                result["video_terms"] = data.get("search_terms", result["video_terms"])
            except (json.JSONDecodeError, OSError):
                pass

    if "audio" in completed:
        audio_file = path.join(task_dir, "audio.mp3")
        result["audio_file"] = audio_file
        result["audio_duration"] = state.get("audio_duration", 0)

    if "subtitle" in completed:
        result["subtitle_path"] = state.get("subtitle_path", "")

    if "materials" in completed:
        result["downloaded_videos"] = state.get("downloaded_videos", [])

    return result


def mark_complete(task_id: str, stage: str, params, **extra) -> None:
    """
    Mark a stage as complete and save resume state.
    Call this after each stage finishes successfully.
    """
    state = _load_resume_state(task_id) or {
        "params_hash": _hash_params(params),
        "completed_stages": [],
    }

    if stage not in state["completed_stages"]:
        state["completed_stages"].append(stage)

    # Update params hash in case it was first run
    state["params_hash"] = _hash_params(params)

    # Store useful data for resume
    task_dir = utils.task_dir(task_id)

    if stage == "script":
        script_file = path.join(task_dir, "script.json")
        if path.isfile(script_file):
            try:
                with open(script_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                state["video_script"] = data.get("script", "")
                state["video_terms"] = data.get("search_terms", "")
            except (json.JSONDecodeError, OSError):
                pass

    if stage == "audio":
        state["audio_duration"] = extra.get("audio_duration", 0)

    if stage == "subtitle":
        state["subtitle_path"] = extra.get("subtitle_path", "")

    if stage == "materials":
        state["downloaded_videos"] = extra.get("downloaded_videos", [])

    if stage in ("combine", "final"):
        state["video_count"] = extra.get("video_count", 1)

    _save_resume_state(task_id, state)
