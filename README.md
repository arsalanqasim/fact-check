# Fact-Check Transcriber

A command-line tool that downloads Instagram Reels/posts and transcribes their audio using OpenAI Whisper.

## Features

- Downloads Instagram Reels, posts, and IGTV videos by URL
- Extracts audio from the downloaded video
- Transcribes speech to text using OpenAI Whisper
- Saves transcripts to `.txt` files

## Requirements

- Python 3.9+
- [ffmpeg](https://ffmpeg.org/) installed and in PATH
- Instagram account (optional, for private content)

## Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/fact-check.git
cd fact-check

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python transcribe.py <instagram_url> [options]
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `base` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |
| `--language` | auto-detect | Language code (e.g. `en`, `ar`, `ur`) |
| `--output` | current dir | Directory to save transcript |
| `--login` | none | `username:password` for private content |

### Examples

```bash
# Basic transcription
python transcribe.py https://www.instagram.com/reels/DZfjdaoCG2B/

# Use a larger model with explicit language
python transcribe.py https://www.instagram.com/reels/DZfjdaoCG2B/ --model medium --language en
```

## Notes

- The `FP16 not supported on CPU` warning from Whisper is harmless — it falls back to FP32 automatically.
- Instagram may return `403` on metadata requests; the download usually still succeeds.
