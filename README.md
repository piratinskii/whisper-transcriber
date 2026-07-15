# Whisper Transcriber

Local Hebrew video/audio transcription tool built with [OpenAI Whisper](https://github.com/openai/whisper) and [Streamlit](https://streamlit.io/).

Upload a meeting recording (MP4, MKV, MP3, etc.) and get a timestamped Hebrew transcript. Optional translation to English or Russian.

## Features

- Hebrew transcription with configurable Whisper models (`tiny` → `large`)
- Video and audio file upload (up to 1 GB)
- YouTube / direct URL download via `yt-dlp`
- Timestamped output (`.txt` / `.md`)
- Optional translation to English or Russian
- CLI script for batch / local-file transcription without the UI

## Requirements

- macOS (tested on Apple Silicon)
- Python 3.10+
- [ffmpeg](https://ffmpeg.org/) (`brew install ffmpeg`)
- ~2–10 GB RAM depending on model (see table below)

| Model  | RAM (approx.) | Quality   |
|--------|---------------|-----------|
| tiny   | ~1 GB         | Fastest   |
| base   | ~1 GB         | Decent    |
| small  | ~2 GB         | Balanced  |
| medium | ~5 GB         | Good      |
| large  | ~10 GB        | Best      |

## Quick start (GUI)

1. **Setup** (once): double-click `setup.command`
2. **Run**: double-click `Transcriber.command`
3. Open the browser, upload a file or paste a URL, pick a model, click **Start Transcription**

## CLI (local files)

For large files or headless use, put the video in the project folder and run:

```bash
source .venv/bin/activate
python run_transcribe.py large
```

With a custom file path:

```bash
python run_transcribe.py "/path/to/recording.mp4" large
```

Output is saved next to the script as `<filename>.txt` and `<filename>.md`.

## Manual setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Configuration

Upload limit is set to **1024 MB** in `.streamlit/config.toml`. Increase `server.maxUploadSize` if needed.

## Project structure

```
whisper-transcriber/
├── app.py                 # Streamlit UI
├── run_transcribe.py      # CLI transcription
├── setup.command          # One-time macOS setup
├── Transcriber.command    # Launch Streamlit app
├── requirements.txt
├── .streamlit/config.toml
└── README.md
```

## Notes

- Whisper runs on **CPU** on Mac (MPS is disabled for stability).
- First run downloads the selected model (~150 MB – 3 GB for `large`).
- Transcription time is roughly 0.3–0.5× realtime on M-series Macs with the `large` model.
