"""
Clip Review — manages the review step between combine and final render.

Auto-skips if all clips score above threshold (default 0.7).
Only pauses for user review when bad clips are detected.
"""
import json
import os
import time
from typing import Dict, List, Optional

from loguru import logger

from app.config import config
from app.services.clip_descriptors import (
    ClipDescriptor,
    get_task_clip_descriptors,
    load_descriptor,
    save_descriptor,
)
from app.utils import utils


# Default threshold: clips below this score trigger review
REVIEW_THRESHOLD = 0.7


def _review_state_path(task_id: str) -> str:
    return os.path.join(utils.task_dir(task_id), "review_state.json")


def needs_review(task_id: str, threshold: float = REVIEW_THRESHOLD) -> bool:
    """
    Check if a task needs clip review based on AI quality scores.
    Returns True if any clip scores below the threshold.
    """
    descriptors = get_task_clip_descriptors(task_id)
    if not descriptors:
        return False

    for desc in descriptors:
        if desc.human_review == "replace" or desc.human_review == "remove":
            return True
        if desc.ai_quality_score is not None and desc.ai_quality_score < threshold:
            return True

    return False


def get_review_data(task_id: str) -> dict:
    """
    Build the review data structure for the Streamlit UI.
    Returns clip previews with scores and script alignment.
    """
    descriptors = get_task_clip_descriptors(task_id)
    task_dir = utils.task_dir(task_id)

    # Load script data if available
    script_data = {}
    script_file = os.path.join(task_dir, "script.json")
    if os.path.exists(script_file):
        try:
            with open(script_file, "r", encoding="utf-8") as f:
                script_data = json.load(f)
        except Exception:
            pass

    script_paragraphs = script_data.get("script", "").split("\n\n")
    if len(script_paragraphs) <= 1:
        script_paragraphs = script_data.get("script", "").split("\n")
    script_paragraphs = [p.strip() for p in script_paragraphs if p.strip()]

    review_items = []
    for desc in descriptors:
        # Get script text for this clip's paragraph
        script_text = ""
        if desc.script_paragraph >= 0 and desc.script_paragraph < len(script_paragraphs):
            script_text = script_paragraphs[desc.script_paragraph]

        # Determine review status
        needs_attention = False
        if desc.human_review in ("replace", "remove"):
            needs_attention = True
        elif desc.ai_quality_score is not None and desc.ai_quality_score < REVIEW_THRESHOLD:
            needs_attention = True

        review_items.append({
            "clip_id": desc.clip_id,
            "file_path": desc.file_path,
            "search_term": desc.search_term,
            "ai_description": desc.ai_description,
            "ai_tags": desc.ai_tags,
            "ai_quality_score": desc.ai_quality_score,
            "human_review": desc.human_review,
            "human_notes": desc.human_notes,
            "script_text": script_text,
            "script_paragraph": desc.script_paragraph,
            "time_start": getattr(desc, "time_start", 0),
            "time_end": getattr(desc, "time_end", 0),
            "needs_attention": needs_attention,
        })

    return {
        "task_id": task_id,
        "clip_count": len(review_items),
        "review_items": review_items,
        "threshold": REVIEW_THRESHOLD,
    }


def apply_review_decisions(task_id: str, decisions: Dict[str, str]) -> dict:
    """
    Apply user's review decisions (keep/replace/remove) to clip descriptors.

    Args:
        task_id: The task ID
        decisions: Dict mapping clip_id -> "keep" | "replace" | "remove"

    Returns:
        Summary of changes applied
    """
    descriptors = get_task_clip_descriptors(task_id)
    changes = {"kept": 0, "replaced": 0, "removed": 0}

    for desc in descriptors:
        if desc.clip_id in decisions:
            new_review = decisions[desc.clip_id]
            if new_review in ("keep", "replace", "remove"):
                desc.human_review = new_review
                save_descriptor(desc)
                changes[new_review + "d"] = changes.get(new_review + "d", 0) + 1

    # Save review state
    review_state = {
        "task_id": task_id,
        "reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "decisions": decisions,
        "summary": changes,
    }
    try:
        with open(_review_state_path(task_id), "w", encoding="utf-8") as f:
            json.dump(review_state, f, indent=2)
    except Exception as e:
        logger.warning(f"failed to save review state: {e}")

    logger.info(f"applied review decisions: {changes}")
    return changes


def get_clips_to_exclude(task_id: str) -> List[str]:
    """Return list of clip file paths marked for removal after review."""
    descriptors = get_task_clip_descriptors(task_id)
    excluded = []
    for desc in descriptors:
        if desc.human_review == "remove":
            excluded.append(desc.file_path)
    return excluded


def get_combined_video_path(task_id: str, video_index: int = 1) -> str:
    """Get the path to the combined (pre-final) video for a task."""
    return os.path.join(utils.task_dir(task_id), f"combined-{video_index}.mp4")


def get_clip_thumbnail_paths(task_id: str) -> Dict[str, str]:
    """
    Generate thumbnail paths for clips in a task.
    Returns dict mapping clip_id -> thumbnail_path.
    """
    # For now, return empty — thumbnails can be generated on-demand in the UI
    return {}


def check_review_completed(task_id: str) -> bool:
    """Check if review has been completed for this task."""
    state_path = _review_state_path(task_id)
    return os.path.exists(state_path)


def get_review_summary(task_id: str) -> Optional[dict]:
    """Get the review summary if review was completed."""
    state_path = _review_state_path(task_id)
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
