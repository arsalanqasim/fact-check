"""
Instagram Video Transcriber
-----------------------------
Downloads an Instagram video (Reel, Post, or Story) and transcribes it
using OpenAI Whisper (runs fully locally — no API key required).

Requirements (install once):
    pip install instaloader openai-whisper ffmpeg-python

You also need FFmpeg installed on your system:
    Windows: https://ffmpeg.org/download.html  (add to PATH)
    macOS:   brew install ffmpeg
    Linux:   sudo apt install ffmpeg
"""

import os
import sys
import glob
import argparse
import tempfile
import shutil
import subprocess
from shutil import which

# ── third-party ──────────────────────────────────────────────────────────────
try:
    import instaloader
except ImportError:
    sys.exit("Missing package: pip install instaloader")

try:
    import whisper
except ImportError:
    sys.exit("Missing package: pip install openai-whisper")

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_shortcode(url: str) -> str:
    """Extract the shortcode from various Instagram URL formats."""
    url = url.strip().rstrip("/")
    parts = [p for p in url.split("/") if p]
    for keyword in ("reels", "reel", "p", "tv"):
        if keyword in parts:
            idx = parts.index(keyword)
            if idx + 1 < len(parts):
                return parts[idx + 1].split("?")[0]
    raise ValueError(f"Cannot parse shortcode from URL: {url}")


def resolve_ffmpeg_exe() -> str:
    """Find an FFmpeg executable from PATH or the bundled imageio-ffmpeg package."""
    ffmpeg_exe = which("ffmpeg")
    if not ffmpeg_exe and imageio_ffmpeg is not None:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not ffmpeg_exe:
        raise FileNotFoundError(
            "FFmpeg was not found. Install it and make sure it is on PATH, or install the 'imageio-ffmpeg' package."
        )
    return ffmpeg_exe


def ensure_ffmpeg_on_path(ffmpeg_exe: str) -> None:
    """Prepend the FFmpeg directory so subprocesses that call 'ffmpeg' can find it."""
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if ffmpeg_dir and ffmpeg_dir not in path_parts:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def download_video(url: str, out_dir: str, login: tuple = None) -> str:
    """
    Download the Instagram video to *out_dir* and return the path to the .mp4.

    Parameters
    ----------
    url     : Instagram post/reel URL
    out_dir : directory to save files
    login   : optional (username, password) tuple for private content
    """
    L = instaloader.Instaloader(
        download_pictures=False,
        download_video_thumbnails=False,
        download_geotags=False,
        download_comments=False,
        save_metadata=False,
        post_metadata_txt_pattern="",
        quiet=True,
    )

    if login:
        print(f"  Logging in as {login[0]} ...")
        L.login(*login)

    shortcode = parse_shortcode(url)
    print(f"  Downloading post  {shortcode} ...")

    post = instaloader.Post.from_shortcode(L.context, shortcode)

    original_cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        L.download_post(post, target=shortcode)
    finally:
        os.chdir(original_cwd)

    mp4_files = glob.glob(os.path.join(out_dir, shortcode, "*.mp4"))
    if not mp4_files:
        raise FileNotFoundError(
            "No .mp4 found after download. The post may be an image-only post."
        )
    return mp4_files[0]


def extract_audio(video_path: str, audio_path: str) -> None:
    """Use FFmpeg to strip audio from the video into a WAV file."""
    ffmpeg_exe = resolve_ffmpeg_exe()
    ensure_ffmpeg_on_path(ffmpeg_exe)

    cmd = [
        ffmpeg_exe, "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",        # Whisper expects 16 kHz
        "-ac", "1",            # mono
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{result.stderr}")


def transcribe(audio_path: str, model_name: str = "base", language: str = None) -> dict:
    """Load Whisper and transcribe the audio file."""
    print(f"  Loading Whisper model '{model_name}' ...")
    model = whisper.load_model(model_name)
    print("  Transcribing ...")
    options = {}
    if language:
        options["language"] = language
    result = model.transcribe(audio_path, **options)
    return result


def save_transcript(result: dict, out_path: str) -> None:
    """Save full transcript + timestamped segments to a text file."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("FULL TRANSCRIPT\n")
        f.write("=" * 70 + "\n\n")
        f.write(result["text"].strip() + "\n\n")

        f.write("=" * 70 + "\n")
        f.write("TIMESTAMPED SEGMENTS\n")
        f.write("=" * 70 + "\n\n")
        for seg in result.get("segments", []):
            start = seg["start"]
            end   = seg["end"]
            text  = seg["text"].strip()
            f.write(f"[{start:>7.2f}s -> {end:>7.2f}s]  {text}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Transcribe an Instagram video using Whisper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (public reel)
  python transcribe.py https://www.instagram.com/reel/ABC123xyz/

  # Private account — provide credentials
  python transcribe.py https://www.instagram.com/reel/ABC123xyz/ ^
      --username your_ig_user --password your_ig_pass

  # Use a larger Whisper model for better accuracy
  python transcribe.py <url> --model medium

  # Force a specific language (speeds up transcription)
  python transcribe.py <url> --language en

  # Keep intermediate files (video + audio) after transcription
  python transcribe.py <url> --keep-files
""",
    )
    p.add_argument("url", help="Instagram post / reel URL")
    p.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base). Larger = slower but more accurate.",
    )
    p.add_argument("--language", default=None, help="Force language code, e.g. 'en', 'es', 'ar'")
    p.add_argument("--username", default=None, help="Instagram username (for private content)")
    p.add_argument("--password", default=None, help="Instagram password (for private content)")
    p.add_argument(
        "--output",
        default=None,
        help="Output .txt file path (default: transcript_<shortcode>.txt in current dir)",
    )
    p.add_argument(
        "--keep-files",
        action="store_true",
        help="Keep downloaded video and extracted audio after transcription",
    )
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    ffmpeg_exe = resolve_ffmpeg_exe()
    ensure_ffmpeg_on_path(ffmpeg_exe)

    login = (args.username, args.password) if args.username else None
    shortcode = parse_shortcode(args.url)
    output_txt = args.output or f"transcript_{shortcode}.txt"

    work_dir = tempfile.mkdtemp(prefix="ig_transcribe_")
    audio_path = os.path.join(work_dir, "audio.wav")

    try:
        # 1. Download
        video_path = download_video(args.url, work_dir, login=login)
        print(f"  Video saved -> {video_path}")

        # 2. Extract audio
        print("  Extracting audio ...")
        extract_audio(video_path, audio_path)

        # 3. Transcribe
        result = transcribe(audio_path, model_name=args.model, language=args.language)

        # 4. Print & save
        print("\n" + "=" * 70)
        print("TRANSCRIPT")
        print("=" * 70)
        print(result["text"].strip())
        print("=" * 70 + "\n")

        save_transcript(result, output_txt)
        print(f"  Full transcript saved -> {os.path.abspath(output_txt)}")

        if args.keep_files:
            dest_video = os.path.join(os.getcwd(), f"{shortcode}.mp4")
            dest_audio = os.path.join(os.getcwd(), f"{shortcode}_audio.wav")
            shutil.copy2(video_path, dest_video)
            shutil.copy2(audio_path, dest_audio)
            print(f"  Video kept -> {dest_video}")
            print(f"  Audio kept -> {dest_audio}")

    finally:
        if not args.keep_files:
            shutil.rmtree(work_dir, ignore_errors=True)

    print("\n  Done!")


if __name__ == "__main__":
    main()
