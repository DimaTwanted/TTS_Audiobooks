import os
import re
import subprocess
import tempfile

import soundfile as sf
import numpy as np

from . import config


def sanitize_filename(name: str) -> str:
    clean = re.sub(r"[\\/*?:\"<>|']", "", name)
    clean = re.sub(r"\s+", "_", clean).strip("._")
    return clean[:50] if clean else "Глава"


def _escape_ffmeta(value: str) -> str:
    return re.sub(r"([=;#\\\n])", r"\\\1", value)


def _ffconcat_line(path: str) -> str:
    abs_path = os.path.abspath(path).replace("\\", "/").replace("'", r"'\''")
    return f"file '{abs_path}'\n"


def _run_ffmpeg(cmd: list):
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg завершился с кодом {res.returncode}:\n{(res.stderr or '')[-2000:]}")


def _write_temp_file(lines: list, out_dir: str, suffix: str) -> str:
    fd, path = tempfile.mkstemp(dir=out_dir, suffix=suffix, text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return path


def _cleanup(*paths):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def _loudnorm_filter(sr=None) -> str | None:
    """highpass + loudnorm. loudnorm гонит 192 кГц — возвращаем исходный sr через aresample."""
    if not config.NORMALIZE_LOUDNESS:
        return None
    parts = []
    if config.HIGHPASS_HZ > 0:
        parts.append(f"highpass=f={config.HIGHPASS_HZ}")
    parts.append(f"loudnorm=I={config.LOUDNORM_I}:TP={config.LOUDNORM_TP}:LRA={config.LOUDNORM_LRA}")
    if sr:
        parts.append(f"aresample={sr}")
    return ",".join(parts)


def merge_wavs_to_mp3(chunk_files, output_mp3, title=None, artist=None, album=None, track=None):
    """WAV -> MP3 с ID3-тегами и выравниванием громкости. Атомарная запись."""
    if not chunk_files:
        raise ValueError("Пустой список WAV-фрагментов.")
    # Добавляем тишину в начало первого чанка
    first_wav = chunk_files[0]
    audio, sr = sf.read(first_wav)
    silence = np.zeros(int(sr * 0.8))  # 0.8 сек тишины
    audio_with_silence = np.concatenate([silence, audio])
    sf.write(first_wav, audio_with_silence, sr)
    out_dir = os.path.dirname(os.path.abspath(output_mp3))
    list_file = _write_temp_file([_ffconcat_line(w) for w in chunk_files], out_dir, ".ffconcat")
    tmp_mp3 = output_mp3 + ".tmp"

    sr = sf.info(chunk_files[0]).samplerate
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
           "-c:a", "libmp3lame", "-b:a", config.MP3_BITRATE]
    af = _loudnorm_filter(sr)
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "mp3"]
    if title:
        cmd += ["-metadata", f"title={title}"]
    if artist:
        cmd += ["-metadata", f"artist={artist}"]
    if album:
        cmd += ["-metadata", f"album={album}"]
    if track is not None:
        cmd += ["-metadata", f"track={track}"]
    cmd.append(tmp_mp3)
    try:
        _run_ffmpeg(cmd)
        os.replace(tmp_mp3, output_mp3)
    finally:
        _cleanup(list_file, tmp_mp3)


def _mp3_duration_ms(file_path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", file_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe не смог прочитать {file_path}: {res.stderr.strip()}")
    return float(res.stdout.strip()) * 1000.0


def build_m4b(chapters, output_m4b, cover_path=None, metadata=None):
    """M4B с оглавлением/обложкой/тегами. Из WAV (точные границы, одно lossy) или fallback из MP3."""
    if not chapters:
        raise ValueError("Нет глав для сборки M4B.")
    use_wavs = all(ch.get("wavs") and all(os.path.exists(w) for w in ch["wavs"]) for ch in chapters)
    if not use_wavs:
        missing = [ch["mp3"] for ch in chapters if not os.path.exists(ch["mp3"])]
        if missing:
            raise FileNotFoundError(f"Нет ни WAV, ни MP3 для глав: {missing[:3]}...")
        print("WAV недоступны — M4B из MP3 (границы приблизительные, громкость уже выровнена в MP3).")

    durations, sr_set = [], set()
    for ch in chapters:
        if use_wavs:
            dur = 0.0
            for w in ch["wavs"]:
                info = sf.info(w)
                sr_set.add(info.samplerate)
                dur += info.frames / info.samplerate * 1000.0
            durations.append(dur)
        else:
            durations.append(_mp3_duration_ms(ch["mp3"]))
    if use_wavs and len(sr_set) > 1:
        raise RuntimeError(f"Разные sample rate у WAV: {sr_set} — concat невозможен.")

    out_dir = os.path.dirname(os.path.abspath(output_m4b))
    concat_lines = []
    for ch in chapters:
        files = ch["wavs"] if use_wavs else [ch["mp3"]]
        concat_lines.extend(_ffconcat_line(p) for p in files)
    list_file = _write_temp_file(concat_lines, out_dir, ".ffconcat")

    meta = metadata or {}
    meta_lines = [";FFMETADATA1\n"]
    if meta.get("title"):
        sb = _escape_ffmeta(meta["title"])
        meta_lines += [f"title={sb}\n", f"album={sb}\n"]
    if meta.get("author"):
        sa = _escape_ffmeta(meta["author"])
        meta_lines += [f"artist={sa}\n", f"album_artist={sa}\n"]
    meta_lines.append("genre=Audiobook\n\n")
    current = 0.0
    for ch, dur in zip(chapters, durations):
        start, end = int(round(current)), int(round(current + dur))
        meta_lines.append(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle={_escape_ffmeta(ch['title'])}\n")
        current += dur
    meta_file = _write_temp_file(meta_lines, out_dir, ".ffmeta")

    tmp_out = output_m4b + ".tmp"
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-i", meta_file]
    if cover_path and os.path.exists(cover_path):
        cmd += ["-i", cover_path, "-map", "0:a", "-map", "2:v",
                "-c:v", "mjpeg", "-disposition:v:0", "attached_pic"]
    else:
        cmd += ["-map", "0:a"]
    if use_wavs:
        af = _loudnorm_filter(next(iter(sr_set)) if sr_set else None)
        if af:
            cmd += ["-af", af]
    cmd += ["-map_metadata", "1", "-map_chapters", "1",
            "-c:a", "aac", "-b:a", config.M4B_BITRATE,
            "-movflags", "+faststart", "-f", "ipod", tmp_out]
    try:
        _run_ffmpeg(cmd)
        os.replace(tmp_out, output_m4b)
    finally:
        _cleanup(list_file, meta_file, tmp_out)
