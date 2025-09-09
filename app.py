#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Flask web app that:
- Ensures ffmpeg is available (via imageio-ffmpeg)
- Lets you upload a media file OR paste a URL (YouTube, TikTok, Instagram, etc.)
- Downloads the media (yt-dlp) when a URL is provided
- Converts to MP3
- Sends the MP3 to OpenAI Whisper for transcription
- Shows the transcript and lets you download outputs

Setup:
  pip install -r requirements.txt
  setx/open EXPORT OPENAI_API_KEY=your_key
  python app.py  (or: flask --app app run)
"""

import os
import sys
import tempfile
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

from flask import Flask, render_template, request, redirect, url_for, send_file, flash
from werkzeug.utils import secure_filename
import subprocess

# ---------- ffmpeg helpers ----------

def ensure_ffmpeg() -> str:
    """Return ffmpeg executable path; download prebuilt if needed."""
    try:
        import imageio_ffmpeg
    except ImportError:
        print("Missing package: imageio-ffmpeg. Install it: pip install imageio-ffmpeg", file=sys.stderr)
        raise

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not exe or not Path(exe).exists():
        raise RuntimeError("Could not get ffmpeg binary")
    return exe


def convert_to_mp3(ffmpeg_exe: str, in_path: Path, out_path: Path) -> None:
    """Convert input media to MP3 (mono, 16kHz)."""
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(in_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "128k",
        str(out_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore"))


# ---------- URL download helper (yt-dlp) ----------

def download_media(url: str, tmpdir: Path) -> Path:
    """Download media from a URL using yt-dlp and return the downloaded file path.
    We prefer best audio. Works for YouTube/TikTok/Instagram and many others.
    """
    try:
        import yt_dlp  # noqa: F401 (import check)
    except ImportError:
        raise RuntimeError("Missing package: yt-dlp. Install it: pip install yt-dlp")

    # Output template: tmpdir/<title>.<ext>
    out_tmpl = str(tmpdir / "%(title).200B.%(ext)s")

    # Use --no-playlist to avoid huge downloads if a list URL is pasted
    ydl_opts = {
        "outtmpl": out_tmpl,
        "noplaylist": True,
        # Prefer audio-only if available; else best
        "format": "bestaudio/best",
        # Write to a predictable extension when possible
        "postprocessors": [],
        # Quiet logs (we surface errors via exceptions)
        "quiet": True,
        "no_warnings": True,
    }

    from yt_dlp import YoutubeDL
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # yt-dlp returns the final filename
        downloaded = ydl.prepare_filename(info)
    return Path(downloaded)


# ---------- Whisper helper ----------

def transcribe_with_whisper(mp3_path: Path, language: str, formats: List[str], model: str) -> Dict[str, str]:
    """Send MP3 to OpenAI Whisper; return {format: content}."""
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    client = OpenAI(api_key=api_key)

    outputs: Dict[str, str] = {}
    for fmt in formats:
        if fmt.lower() == "txt":
            response_format = "text"
        elif fmt.lower() in ("srt", "vtt", "json", "verbose_json"):
            response_format = fmt.lower()
        else:
            raise ValueError(f"Unsupported format: {fmt}")

        with open(mp3_path, "rb") as f:
            kwargs = {
                "model": model,
                "file": f,
                "response_format": response_format,
            }
            if language and language.lower() != "auto":
                kwargs["language"] = language

            result = client.audio.transcriptions.create(**kwargs)

        if hasattr(result, "text") and response_format == "text":
            outputs["txt"] = result.text
        elif isinstance(result, str):
            if response_format == "text":
                outputs["txt"] = result
            else:
                outputs[fmt] = result
        else:
            import json
            try:
                outputs[fmt] = json.dumps(result, ensure_ascii=False, indent=2)
            except Exception:
                outputs[fmt] = str(result)

    return outputs


# ---------- Flask app ----------

ALLOWED_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".webm"}

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret")


def is_supported_url(url: str) -> bool:
    """Basic allowlist check for popular sites (YouTube/TikTok/Instagram).
    yt-dlp supports many more; extend as you like.
    """
    url = (url or "").lower()
    allowed_hosts = [
        "youtube.com", "youtu.be",
        "tiktok.com",
        "instagram.com", "instagr.am",
        "facebook.com", "fb.watch",
        "vimeo.com",
        "twitter.com", "x.com",
    ]
    return any(host in url for host in allowed_hosts)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        url_input = (request.form.get("url") or "").strip()
        file = request.files.get("file")
        language = request.form.get("language", "auto")
        model = request.form.get("model", "whisper-1")
        formats = request.form.getlist("formats") or ["txt"]

        if not url_input and (not file or file.filename == ""):
            flash("Please provide a file or a URL.")
            return redirect(url_for("index"))

        try:
            ffmpeg_exe = ensure_ffmpeg()
        except Exception as e:
            flash(f"ffmpeg error: {e}")
            return redirect(url_for("index"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # ---------- get input media path ----------
            in_path: Optional[Path] = None
            if url_input:
                if not is_supported_url(url_input):
                    flash("URL not recognized. Supported: YouTube, TikTok, Instagram, etc.")
                    return redirect(url_for("index"))
                try:
                    in_path = download_media(url_input, tmpdir)
                except Exception as e:
                    flash(f"Download error: {e}")
                    return redirect(url_for("index"))
            else:
                filename = secure_filename(file.filename)
                ext = Path(filename).suffix.lower()
                if ext not in ALLOWED_EXTS:
                    flash(f"Unsupported file type: {ext}")
                    return redirect(url_for("index"))
                in_path = tmpdir / filename
                file.save(str(in_path))

            # ---------- convert to MP3 ----------
            if in_path.suffix.lower() == ".mp3":
                mp3_path = in_path
            else:
                mp3_path = tmpdir / f"{in_path.stem}.mp3"
                try:
                    convert_to_mp3(ffmpeg_exe, in_path, mp3_path)
                except Exception as e:
                    flash(f"Conversion error: {e}")
                    return redirect(url_for("index"))

            # ---------- transcribe ----------
            try:
                outputs = transcribe_with_whisper(mp3_path, language, formats, model)
            except Exception as e:
                flash(f"Transcription error: {e}")
                return redirect(url_for("index"))

            # ---------- save outputs ----------
            out_root = Path("outputs")
            out_root.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            base_name = in_path.stem
            job_dir = out_root / f"job-{stamp}"
            job_dir.mkdir(parents=True, exist_ok=True)

            saved_files = []
            for fmt, content in outputs.items():
                ext = "txt" if fmt.lower() == "text" else fmt.lower()
                out_file = job_dir / f"{base_name}.{ext}"
                out_file.write_text(content, encoding="utf-8")
                saved_files.append(out_file)

            # Also store the MP3
            final_mp3 = job_dir / f"{base_name}.mp3"
            if mp3_path != final_mp3:
                final_mp3.write_bytes(mp3_path.read_bytes())
            if final_mp3 not in saved_files:
                saved_files.append(final_mp3)

            # Preview text
            preview = None
            txt_path = job_dir / f"{base_name}.txt"
            if txt_path.exists():
                preview = txt_path.read_text(encoding="utf-8")
            elif outputs:
                preview = next(iter(outputs.values()))[:10000]

            return render_template(
                "result.html",
                job_dir=str(job_dir),
                base_name=base_name,
                files=[str(p) for p in saved_files],
                preview=preview,
            )

    return render_template("index.html")


@app.route("/download")
def download():
    path = request.args.get("path")
    if not path:
        flash("Missing path")
        return redirect(url_for("index"))
    full = Path(path).resolve()
    outputs_root = Path("outputs").resolve()
    if outputs_root not in full.parents and full != outputs_root:
        flash("Invalid path")
        return redirect(url_for("index"))
    if not full.exists():
        flash("File not found")
        return redirect(url_for("index"))
    return send_file(str(full), as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)