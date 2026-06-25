"""
Clip Analyzer — multi-model vision chain for analyzing video clips.

Chain: Gemini Flash → NVIDIA NemoVision → Local Ollama vision model
Falls back gracefully through each model if unavailable.
"""
import base64
import json
import os
import subprocess
import tempfile
import time
from typing import Optional

from loguru import logger

from app.config import config
from app.services.clip_descriptors import (
    ClipDescriptor,
    load_or_create_descriptor,
    save_descriptor,
)


def _extract_frame(video_path: str, time_sec: float = 1.0) -> Optional[str]:
    """Extract a single frame from a video as a temporary JPEG file."""
    ffmpeg = config.app.get("ffmpeg_binary", "ffmpeg")
    if not ffmpeg or ffmpeg == "ffmpeg":
        from app.utils import utils
        ffmpeg = utils.get_ffmpeg_binary()

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    cmd = [
        ffmpeg,
        "-y",
        "-ss", str(time_sec),
        "-i", video_path,
        "-vframes", "1",
        "-q:v", "2",
        tmp_path,
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=30
        )
        if result.returncode != 0 or not os.path.exists(tmp_path):
            logger.warning(f"frame extraction failed: {result.stderr[:200]}")
            return None
        if os.path.getsize(tmp_path) == 0:
            os.remove(tmp_path)
            return None
        return tmp_path
    except Exception as e:
        logger.warning(f"frame extraction error: {e}")
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return None


def _frame_to_base64(frame_path: str) -> str:
    """Read a JPEG file and return base64-encoded string."""
    with open(frame_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


ANALYSIS_PROMPT = """Analyze this video clip for use in a video about "{video_subject}".
The clip was retrieved with search term: "{search_term}"
The script text during this clip's time range is: "{script_text}"

Provide a JSON response with these fields:
1. "description": Brief description of what the clip shows (1-2 sentences)
2. "tags": Content tags (list of max 5 lowercase tags)
3. "relevance_score": How relevant this clip is to the script text (0.0 to 1.0)
4. "issues": Any problems (text overlays, watermarks, irrelevant content, etc.) or empty string

Respond ONLY with valid JSON, no other text."""


def _analyze_with_gemini(
    frame_base64: str,
    video_subject: str,
    search_term: str,
    script_text: str,
) -> Optional[dict]:
    """Analyze a frame using Gemini Flash via google-genai."""
    api_key = config.app.get("gemini_api_key", os.environ.get("GEMINI_API_KEY", ""))
    if not api_key:
        logger.debug("gemini_api_key not configured, skipping Gemini analysis")
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        prompt = ANALYSIS_PROMPT.format(
            video_subject=video_subject,
            search_term=search_term,
            script_text=script_text,
        )

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_bytes(
                            data=base64.b64decode(frame_base64),
                            mime_type="image/jpeg",
                        ),
                        types.Part.from_text(text=prompt),
                    ]
                )
            ],
        )

        text = response.text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        return json.loads(text)

    except Exception as e:
        logger.warning(f"Gemini analysis failed: {e}")
        return None


def _analyze_with_nvidia(
    frame_base64: str,
    video_subject: str,
    search_term: str,
    script_text: str,
) -> Optional[dict]:
    """Analyze a frame using NVIDIA NemoVision (NIM endpoint)."""
    api_key = config.app.get("nvidia_api_key", os.environ.get("NVIDIA_API_KEY", ""))
    # Also check auth.json if not in config
    if not api_key:
        auth_path = os.path.expanduser("~/.local/share/opencode/auth.json")
        try:
            with open(auth_path, "r") as f:
                auth = json.load(f)
            api_key = auth.get("nvidia", {}).get("key", "")
        except Exception:
            pass
    if not api_key:
        logger.debug("nvidia_api_key not configured, skipping NVIDIA analysis")
        return None

    try:
        import requests

        url = "https://integrate.api.nvidia.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        prompt = ANALYSIS_PROMPT.format(
            video_subject=video_subject,
            search_term=search_term,
            script_text=script_text,
        )

        payload = {
            "model": "meta/llama-3.2-11b-vision-instruct",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{frame_base64}"
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.2,
        }

        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()

        result = r.json()
        text = result["choices"][0]["message"]["content"].strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        return json.loads(text)

    except Exception as e:
        logger.warning(f"NVIDIA analysis failed: {e}")
        return None


def _analyze_with_ollama(
    frame_base64: str,
    video_subject: str,
    search_term: str,
    script_text: str,
) -> Optional[dict]:
    """Analyze a frame using a local Ollama vision model (e.g., llava)."""
    ollama_base = config.app.get("ollama_base_url", "http://localhost:11434")
    # Strip /v1 suffix if present — Ollama's generate endpoint is /api/generate
    if ollama_base.endswith("/v1"):
        ollama_base = ollama_base[:-3]
    model = config.app.get("ollama_vision_model", "llava")

    try:
        import requests

        prompt = ANALYSIS_PROMPT.format(
            video_subject=video_subject,
            search_term=search_term,
            script_text=script_text,
        )

        payload = {
            "model": model,
            "prompt": prompt,
            "images": [frame_base64],
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 512},
        }

        r = requests.post(
            f"{ollama_base}/api/generate", json=payload, timeout=300
        )
        r.raise_for_status()

        result = r.json()
        text = result.get("response", "").strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        return json.loads(text)

    except Exception as e:
        logger.warning(f"Ollama vision analysis failed: {e}")
        return None


def analyze_clip(
    clip_path: str,
    video_subject: str = "",
    search_term: str = "",
    script_text: str = "",
    provider: str = "",
    source_url: str = "",
    duration: float = 0.0,
    skip_existing: bool = True,
) -> Optional[ClipDescriptor]:
    """
    Analyze a video clip using the multi-model vision chain.

    Tries: Gemini Flash → NVIDIA NemoVision → Ollama → skip
    Returns the ClipDescriptor with AI analysis populated.
    """
    # Load or create descriptor
    descriptor = load_or_create_descriptor(
        clip_path,
        search_term=search_term,
        provider=provider,
        source_url=source_url,
        duration=duration,
    )

    # Skip if already analyzed
    if skip_existing and descriptor.ai_description and descriptor.ai_quality_score is not None:
        logger.debug(f"clip already analyzed: {clip_path}")
        return descriptor

    # Extract a frame from the video
    video_duration = duration or 0.0
    if video_duration <= 0:
        # Try to get duration from descriptor or probe
        video_duration = descriptor.duration or 0.0

    # Extract frame at 1 second or middle of clip
    frame_time = min(1.0, max(0.1, video_duration / 2.0)) if video_duration > 0 else 1.0
    frame_path = _extract_frame(clip_path, time_sec=frame_time)

    if not frame_path:
        logger.warning(f"could not extract frame from {clip_path}")
        descriptor.ai_description = "frame extraction failed"
        descriptor.ai_quality_score = None
        save_descriptor(descriptor)
        return descriptor

    try:
        frame_b64 = _frame_to_base64(frame_path)
    finally:
        try:
            os.remove(frame_path)
        except OSError:
            pass

    # Build script context
    script_context = script_text[:500] if script_text else "(no script provided)"
    subject = video_subject or "general video content"
    term = search_term or "general stock footage"

    # Try models in chain order with retry
    analysis = None
    max_retries = 2

    # Try 1: Gemini Flash (skip if quota exhausted)
    for attempt in range(max_retries):
        analysis = _analyze_with_gemini(frame_b64, subject, term, script_context)
        if analysis:
            logger.info(f"analyzed with Gemini: {clip_path}")
            break
        if attempt < max_retries - 1:
            time.sleep(2)

    # Try 2: NVIDIA NemoVision
    if not analysis:
        for attempt in range(max_retries):
            analysis = _analyze_with_nvidia(frame_b64, subject, term, script_context)
            if analysis:
                logger.info(f"analyzed with NVIDIA: {clip_path}")
                break
            if attempt < max_retries - 1:
                time.sleep(3)  # Longer delay for NVIDIA rate limits

    # Try 3: Ollama local vision
    if not analysis:
        analysis = _analyze_with_ollama(frame_b64, subject, term, script_context)
        if analysis:
            logger.info(f"analyzed with Ollama: {clip_path}")

    if not analysis:
        logger.warning(f"all vision models failed for {clip_path}")
        descriptor.ai_description = "analysis unavailable"
        descriptor.ai_quality_score = None
        save_descriptor(descriptor)
        return descriptor

    # Populate descriptor from analysis
    descriptor.ai_description = analysis.get("description", "")
    descriptor.ai_tags = analysis.get("tags", [])
    descriptor.ai_quality_score = analysis.get("relevance_score")

    issues = analysis.get("issues", "")
    if issues:
        descriptor.human_notes = f"AI flagged: {issues}"
        # Auto-flag clips with serious issues
        if descriptor.ai_quality_score is not None and descriptor.ai_quality_score < 0.3:
            descriptor.human_review = "replace"
            logger.info(f"auto-flagged clip for replacement: {clip_path} (score: {descriptor.ai_quality_score})")

    save_descriptor(descriptor)
    return descriptor


def batch_analyze_directory(
    directory: str,
    video_subject: str = "",
    search_terms: Optional[list] = None,
    script_text: str = "",
    progress_callback=None,
    unanalyzed_paths: Optional[list] = None,
) -> dict:
    """
    Batch-analyze all .mp4 files in a directory that lack descriptors.

    If unanalyzed_paths is provided, only analyze those specific files.
    Returns: {"analyzed": int, "failed": int, "skipped": int}
    """
    if unanalyzed_paths is not None:
        clips = unanalyzed_paths
    else:
        from app.services.clip_descriptors import get_clips_without_descriptors
        clips = get_clips_without_descriptors(directory)
    stats = {"analyzed": 0, "failed": 0, "skipped": 0}
    total = len(clips)

    if total == 0:
        logger.info(f"no clips without descriptors in {directory}")
        return stats

    logger.info(f"batch analyzing {total} clips in {directory}")

    for i, clip_path in enumerate(clips):
        if progress_callback:
            progress_callback(i + 1, total, clip_path)

        # Try to infer search term from filename pattern vid-{hash}.mp4
        # Without additional context, use empty search term
        result = analyze_clip(
            clip_path=clip_path,
            video_subject=video_subject,
            search_term="",
            script_text=script_text,
            skip_existing=True,
        )

        if result and result.ai_description and result.ai_description != "analysis unavailable":
            stats["analyzed"] += 1
        elif result:
            stats["skipped"] += 1
        else:
            stats["failed"] += 1

        # Small delay to avoid rate limits
        time.sleep(0.5)

    logger.info(
        f"batch analysis complete: {stats['analyzed']} analyzed, "
        f"{stats['failed']} failed, {stats['skipped']} skipped"
    )
    return stats


def suggest_replacement_keywords(
    descriptor: ClipDescriptor,
    video_subject: str = "",
) -> list:
    """
    Given a clip descriptor with low quality score, suggest better search keywords.
    Uses the AI description and tags to generate relevant Pexels search terms.
    """
    if not descriptor.ai_description:
        return []

    # Build a prompt for keyword suggestion
    prompt = f"""Given this video clip analysis:
Description: {descriptor.ai_description}
Tags: {', '.join(descriptor.ai_tags)}
Search term used: {descriptor.search_term}
Video subject: {video_subject}

Suggest 3-5 better search keywords or phrases that would find more relevant
stock footage for this script segment. Return as a JSON list of strings."""

    # Try Gemini first, then fallback to simple keyword extraction
    try:
        from google import genai
        from google.genai import types

        api_key = config.app.get("gemini_api_key", os.environ.get("GEMINI_API_KEY", ""))
        if not api_key:
            return _fallback_keyword_suggestion(descriptor)

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
        return json.loads(text.strip())
    except Exception:
        return _fallback_keyword_suggestion(descriptor)


def _fallback_keyword_suggestion(descriptor: ClipDescriptor) -> list:
    """Simple keyword suggestion when AI is unavailable."""
    keywords = []
    if descriptor.ai_tags:
        keywords.extend(descriptor.ai_tags[:3])
    if descriptor.search_term:
        # Add variations of the original search term
        words = descriptor.search_term.split()
        if len(words) > 1:
            keywords.append(descriptor.search_term)
            keywords.append(" ".join(words[:2]))
    return keywords[:5]
