#!/usr/bin/env bash
set -euo pipefail

# ─── Colors ───────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
fail()  { echo -e "${RED}[FAIL]${NC}  $*"; exit 1; }

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo -e "${CYAN}"
echo "  ┌──────────────────────────────────────────┐"
echo "  │   VideoWorkflowTurbo — Installer         │"
echo "  └──────────────────────────────────────────┘"
echo -e "${NC}"

# ─── 1. Python 3.11+ ────────────────────────────────────────────────
info "Checking Python version..."
PYTHON=""
for candidate in python3.11 python3.12 python3 python; do
    if command -v "$candidate" &>/dev/null; then
        version=$("$candidate" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        major=$("$candidate" -c "import sys; print(sys.version_info.major)")
        minor=$("$candidate" -c "import sys; print(sys.version_info.minor)")
        if [ "$major" -ge 3 ] && [ "$minor" -ge 11 ]; then
            PYTHON="$candidate"
            break
        fi
    fi
done
[ -z "$PYTHON" ] && fail "Python 3.11+ required. Install it and re-run."
ok "Python $("$PYTHON" --version 2>&1 | awk '{print $2}') at $(command -v "$PYTHON")"

# ─── 2. FFmpeg with libopenh264 ─────────────────────────────────────
info "Checking FFmpeg..."
if ! command -v ffmpeg &>/dev/null; then
    warn "FFmpeg not found. Attempting to install..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get update && sudo apt-get install -y ffmpeg
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y ffmpeg
    elif command -v pacman &>/dev/null; then
        sudo pacman -S --noconfirm ffmpeg
    elif command -v brew &>/dev/null; then
        brew install ffmpeg
    else
        fail "Cannot install FFmpeg automatically. Install it manually."
    fi
fi
if ffmpeg -codecs 2>/dev/null | grep -q libopenh264; then
    ok "FFmpeg with libopenh264"
else
    warn "FFmpeg found but libopenh264 missing. Video encoding may fail."
    warn "Install a build with --enable-libopenh264 or use a different codec."
fi

# ─── 3. uv package manager ──────────────────────────────────────────
info "Checking uv..."
if ! command -v uv &>/dev/null; then
    warn "uv not found. Installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
ok "uv $(uv --version 2>/dev/null || echo 'installed')"

# ─── 4. Python dependencies ─────────────────────────────────────────
info "Installing Python dependencies..."
uv sync --frozen
ok "Dependencies installed"

# ─── 5. Config file ─────────────────────────────────────────────────
info "Setting up config..."
if [ ! -f config.toml ]; then
    cp config.example.toml config.toml
    ok "Created config.toml from config.example.toml — edit it with your API keys"
else
    ok "config.toml already exists"
fi

# ─── 6. Ollama models ───────────────────────────────────────────────
info "Checking Ollama models..."
if command -v ollama &>/dev/null; then
    if curl -s http://localhost:11434/api/tags &>/dev/null; then
        for model in llama3.2:3b bakllava; do
            if ollama list 2>/dev/null | grep -q "$model"; then
                ok "Ollama model: $model"
            else
                warn "Pulling Ollama model: $model ..."
                ollama pull "$model" && ok "Pulled $model" || warn "Failed to pull $model (optional)"
            fi
        done
    else
        warn "Ollama not running. Start it with 'ollama serve' and re-run, or pull models manually."
    fi
else
    warn "Ollama not installed. LLM features require Ollama — see https://ollama.com"
fi

# ─── 7. Verify import ───────────────────────────────────────────────
info "Verifying installation..."
"$PYTHON" -c "
from app.config import config
from app.services import task, voice, video, material, subtitle
print('All modules imported successfully')
" && ok "Verification passed" || fail "Verification failed — check errors above"

# ─── Done ────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}┌──────────────────────────────────────────┐"
echo -e "│   Installation complete!                 │"
echo -e "│                                          │"
echo -e "│   Next steps:                            │"
echo -e "│   1. Edit config.toml with your keys     │"
echo -e "│   2. Run: ./webui.sh                     │"
echo -e "│   3. Open http://localhost:8501          │"
echo -e "└──────────────────────────────────────────┘${NC}"
