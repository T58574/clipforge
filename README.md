# ClipForge

Automated short-form video clipping, transcription, and vertical (9:16) formatting pipeline in Python. Analyzes long-form videos or podcasts with Whisper word-level timestamps, audio energy detection, and scene detection to cut high-interest clips with subtitles.

## Features

- **Whisper Transcription (`modules/transcription/`)**: Word-level timestamp extraction for accurate clip boundaries and subtitle generation.
- **Audio & Scene Analysis (`modules/audio_analysis/`, `modules/video_segmentation/`)**: Detects energy peaks, silence boundaries, and scene transitions to rank candidate segments.
- **Vertical Post-Processing (`modules/postprocessing/`)**: Converts clips to `9:16` format with configurable blur/image backgrounds and burned-in subtitles.
- **Desktop GUI & CLI (`modules/gui/`, `main.py`)**: Interactive PyQt window plus JSON-driven configuration (`config.json` and `presets/`).

## Structure

```text
main.py                    # Application entrypoint
config.json                # Default pipeline configuration
presets/                   # Podcast and YouTube clipping presets
modules/
├── core/                  # Config loader, plugin loader, video processor
├── transcription/         # Whisper transcription engine
├── audio_analysis/        # Audio energy & silence analyzer
├── video_segmentation/    # Smart segment scoring and slicing
├── postprocessing/        # 9:16 framing, backgrounds, subtitles
└── gui/                   # Desktop interface
docs/                      # Additional configuration notes (RU)
```

## Requirements

- Python `3.10+`
- `ffmpeg` available in `PATH`

## Quick Start

```bash
git clone https://github.com/T58574/clipforge.git
cd clipforge

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py
```

## License

MIT. See [LICENSE](LICENSE).
