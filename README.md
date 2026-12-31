# Jarvis

Jarvis is a modular Python personal assistant with a shared asynchronous reasoning loop for text and voice, typed tools with safety confirmations, SQLite memory, reminders, image generation, and an optional local WebSocket HUD.

## Architecture

```text
Text CLI ─┐
Voice I/O ├──> Core orchestrator ──> LLM router (Ollama / OpenAI / Gemini / Anthropic)
Web HUD ──┘          │                         │
                     ├── Event bus             └── Typed tool calls
                     ├── SQLite memory                    │
                     └── Tool safety gate <── Tools: system, reminders, search, images, vision

Voice: VAD → local/cloud STT → orchestrator → streaming ElevenLabs/local TTS
HUD: FastAPI + WebSocket → live state, transcript, tools, reminders, image previews
```

```text
config/     Pydantic settings and environment loading
core/       Async orchestrator, events, provider-neutral LLM routing
memory/     SQLite conversations, facts, tool audit, and reminders
tools/      Typed registry, safety gate, built-in system and media tools
voice/      Optional microphone, VAD, STT, TTS, wake word, and barge-in
ui/         Optional local FastAPI/WebSocket HUD
tests/      Mocked provider, safety, memory, voice, and HUD tests
```

## Requirements

- Python 3.11, 3.12, or 3.13
- A configured LLM provider (Ollama can run locally); provider keys are optional until a cloud provider is selected
- Microphone/audio drivers only for voice mode

## Install

From the repository root, on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Use `py -3.13` instead if that is the interpreter you want. On macOS/Linux, create and activate the environment with `python3.11 -m venv .venv` and `source .venv/bin/activate`.

The base install is intentionally small. Install optional features only when needed:

```powershell
python -m pip install -r requirements-voice.txt  # microphone, VAD, Whisper, local TTS, hotkey
python -m pip install -r requirements-hud.txt    # FastAPI, WebSocket HUD, and Uvicorn
python -m pip install -r requirements-system.txt # optional Windows volume controls (pycaw)
python -m pip install -r requirements-dev.txt    # tests and HUD test dependencies
```

Voice packages are imported only when voice/audio functionality is used. If a local STT or TTS package is unavailable, Jarvis reports the install command rather than failing text mode.

## Configuration

Copy `.env.example` to `.env`. Settings are validated with Pydantic; API keys are never stored in source.

### LLM provider

Set `JARVIS_LLM_PROVIDER` to `ollama`, `openai`, `gemini`, or `anthropic`, then set the matching model and credential:

| Provider | Settings |
| --- | --- |
| Ollama | `JARVIS_LLM_MODEL` and `JARVIS_LLM_BASE_URL` (defaults to local Ollama and `llama3`) |
| OpenAI | `JARVIS_LLM_MODEL` and `OPENAI_API_KEY` |
| Gemini | `JARVIS_LLM_MODEL` and `GEMINI_API_KEY` |
| Anthropic | `JARVIS_LLM_MODEL` and `ANTHROPIC_API_KEY` |

`JARVIS_LLM_API_KEY` is also accepted as a generic provider credential. Requests use bounded timeouts and retry transient failures.

### Memory and tools

- `JARVIS_DATA_DIR` selects the SQLite data directory (default `data/`).
- `JARVIS_ALLOWED_DIR` confines file search/read/write tools (default is the current directory). Choose a dedicated workspace directory for safer file access.
- `JARVIS_SHELL_ENABLED` defaults to `false`. If explicitly enabled, arbitrary shell execution still requires an affirmative confirmation in the CLI or HUD.
- Destructive tools, including file creation and reminder deletion, require explicit confirmation. File tools resolve paths and reject traversal or symlink escapes; writes never overwrite existing files.
- Web search uses the free DuckDuckGo endpoint by default. `TAVILY_API_KEY` enables Tavily search.
- Image generation is selected with `JARVIS_IMAGE_PROVIDER` (`openai`, `flux`, or `gemini`). Provide `OPENAI_IMAGE_API_KEY` (or `OPENAI_API_KEY`), `FLUX_API_KEY`, or `GEMINI_API_KEY` respectively. Images are written to `JARVIS_IMAGE_OUTPUT_DIR` (default `outputs/images/`).
- Image analysis is optional and uses OpenAI vision with an image path inside `JARVIS_ALLOWED_DIR`.

### Voice

- `JARVIS_STT_PROVIDER=local` uses faster-whisper (`JARVIS_STT_MODEL`, default `small`). Set it to `openai` and configure `STT_API_KEY` or `OPENAI_API_KEY` for cloud transcription.
- `JARVIS_TTS_PROVIDER=auto` uses ElevenLabs when both `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` are set; otherwise it falls back to local `pyttsx3`. `elevenlabs` and `local` can be selected explicitly.
- `ELEVENLABS_MODEL_ID`, `JARVIS_ELEVENLABS_STABILITY`, and `JARVIS_ELEVENLABS_SIMILARITY_BOOST` tune streamed voice synthesis.
- `JARVIS_WAKE_WORD` is optional. When configured, spoken requests must include that keyword (for example `Hey Jarvis, set a reminder`).
- `JARVIS_INTERRUPT_HOTKEY` defaults to Ctrl+Shift+Space when the optional `pynput` package and OS permissions support global hotkeys. Speaking during playback also interrupts it; Ctrl+C exits voice mode.
- VAD uses WebRTC VAD when installed and an energy-based detector otherwise.

## Container image

GitHub releases publish the HUD/text assistant image to GitHub Container Registry as `ghcr.io/sifatnycto/jarvis:<version>`. The image does not include voice/audio dependencies. Docker Engine is required.

On Windows with Ollama running on the host, create `.env` from `.env.example`, configure the model, then run:

```powershell
docker pull ghcr.io/sifatnycto/jarvis:v0.2
docker run --rm --env-file .env `
  -e JARVIS_HOST=0.0.0.0 `
  -e JARVIS_DATA_DIR=/data `
  -e JARVIS_ALLOWED_DIR=/workspace `
  -e JARVIS_IMAGE_OUTPUT_DIR=/outputs/images `
  -e JARVIS_LLM_BASE_URL=http://host.docker.internal:11434 `
  -p 127.0.0.1:8765:8765 `
  -v jarvis-data:/data `
  -v jarvis-workspace:/workspace `
  -v jarvis-images:/outputs/images `
  ghcr.io/sifatnycto/jarvis:v0.2
```

The `.env` file is passed at runtime and is not included in the container image. For cloud providers, configure the selected provider and key in `.env`; do not bake credentials into the image.

## Run

```powershell
python main.py --text
python main.py --text --prompt "What can you help me with?"
python main.py --text --prompt "Hello" --dry-run  # no provider or credentials needed
python main.py --voice
python main.py --web
```

The HUD listens on `http://127.0.0.1:8765` by default. `JARVIS_HOST` and `JARVIS_PORT` can change the bind address and port. The HUD is intended for local use; destructive confirmations are shown in the connected browser.

## Tests and CI

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests mock external model and media providers. CI runs the unit suite and import smoke checks on Python 3.11; voice hardware and optional model downloads are not required.
