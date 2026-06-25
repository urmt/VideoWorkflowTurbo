# VideoWorkflowTurbo

AI-powered short video generator. Give it a topic — it writes the script, finds footage, generates narration, adds subtitles, and composites a finished video.

## Requirements

- Python 3.11+
- FFmpeg (with libopenh264)
- Ollama (for local LLM)
- 8GB+ RAM recommended

## Quick Start

```bash
git clone https://github.com/urmt/VideoWorkflowTurbo.git
cd VideoWorkflowTurbo
./install.sh
```

Then edit `config.toml` with your API keys and run:

```bash
./webui.sh
```

Open http://localhost:8501

## Configuration

Copy `config.example.toml` to `config.toml` and fill in:

| Key | Purpose | Free? |
|-----|---------|-------|
| Pexels API key | Stock video footage | Yes |
| Pixabay API key | Stock video footage | Yes |
| Ollama | Local LLM for script generation | Yes |
| Edge TTS | Text-to-speech narration | Yes |

No API keys required for basic operation — Ollama + Edge TTS + Pexels/Pixabay are all free.

## Architecture

```
webui/Main.py          Streamlit web UI
app/services/
  task.py              Pipeline orchestrator
  llm.py               Script & keyword generation
  voice.py             TTS (Edge, Azure, Gemini, etc.)
  video.py             Clip combining & rendering
  material.py          Stock footage download (Pexels, Pixabay)
  subtitle.py          Subtitle generation
  clip_descriptors.py  Clip metadata & library index
  clip_analyzer.py     Vision-based clip analysis
  clip_review.py       Human-in-the-loop review
  resume.py            Pipeline resume on failure
```

## Clip Library

Videos are cached in `storage/cache_videos/`. The WebUI includes a Clip Library browser for searching, filtering, and analyzing cached clips.

To batch-analyze existing clips: open WebUI → Clip Library → "Batch Analyze".

The clip library is not included in the repository (too large). It builds automatically as you generate videos.

## Features

- **Script generation** via Ollama, OpenAI, Gemini, DeepSeek, or custom LLM
- **Stock footage** from Pexels, Pixabay, or local files
- **TTS** via Edge TTS (free), Azure, Gemini, SiliconFlow, ElevenLabs
- **Subtitles** from word-level timings or Whisper fallback
- **Multiple video formats** — 9:16 portrait, 16:9 landscape
- **Batch generation** — produce multiple videos per run
- **Clip library** — browse, search, and analyze cached footage
- **Resume** — restart failed jobs from last completed stage
- **Cross-post** — upload to YouTube Shorts, TikTok, Instagram (via Upload-Post)

## License

MIT
