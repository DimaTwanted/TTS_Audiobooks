import hashlib
import json
import os
import shutil
import time
import sys
import traceback

import ollama
import torch
from tqdm import tqdm

from . import audio_utils, config, quality, text_prep, tts_utils


# ---------- Кэш / окружение ----------
def _file_md5(path):
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fingerprint() -> str:
    """Ключ WAV-кэша: всё, что влияет на звучащий результат (кроме громкости/битрейта)."""
    h = hashlib.md5()
    for path in (config.INPUT_BOOK, config.REF_AUDIO):
        h.update(_file_md5(path).encode())
        h.update(b"\x00")
    settings = json.dumps({
        "max_chars": config.MAX_CHARS,
        "use_llm": config.USE_LLM_NORMALIZER, "ollama_model": config.OLLAMA_MODEL,
        "use_yo": config.USE_YO, "use_stress": config.USE_STRESS,
        "ruaccent_model": config.RUACCENT_MODEL, "ref_text": config.REF_TEXT,
        "tts_model": config.TTS_MODEL_ID, "tts_language": config.TTS_LANGUAGE,
        "tts_temp": config.TTS_TEMPERATURE, "tts_top_p": config.TTS_TOP_P,
        "tts_seed": config.TTS_BASE_SEED,
        "stress_beta": config.STRESS_LORA_BETA,
        "stress_adapter": _file_md5(os.path.join(config.STRESS_ADAPTER_DIR, "adapter.safetensors")),
        "use_asr": config.USE_ASR_CHECK, "asr_model": config.ASR_MODEL,
        "asr_threshold": config.ASR_THRESHOLD, "asr_max_tries": config.ASR_MAX_TRIES,
    }, sort_keys=True, ensure_ascii=False)
    h.update(settings.encode("utf-8"))
    return h.hexdigest()[:10]


def _encode_sig() -> str:
    """Ключ папки готовых файлов: громкость/битрейт. Смена НЕ перегенерирует WAV, только перекодирует."""
    s = json.dumps({
        "norm": config.NORMALIZE_LOUDNESS, "i": config.LOUDNORM_I, "tp": config.LOUDNORM_TP,
        "lra": config.LOUDNORM_LRA, "hp": config.HIGHPASS_HZ,
        "mp3": config.MP3_BITRATE, "m4b": config.M4B_BITRATE,
    }, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:4]


def _check_env():
    if not os.path.exists(config.INPUT_BOOK):
        raise SystemExit(f"Файл книги {config.INPUT_BOOK} не найден!")
    if not os.path.exists(config.REF_AUDIO):
        raise SystemExit(f"Файл образца голоса {config.REF_AUDIO} не найден!")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} не найден в PATH — установи FFmpeg.")
    if not torch.cuda.is_available():
        raise SystemExit("Нужна CUDA GPU.")
    if config.USE_ASR_CHECK:
        try:
            import faster_whisper  # noqa
        except ImportError:
            raise SystemExit("Нужен faster-whisper: pip install faster-whisper")
    if config.USE_STRESS and config.STRESS_ADAPTER_DIR:
        try:
            import safetensors  # noqa
        except ImportError:
            raise SystemExit("Нужен safetensors: pip install safetensors")


def _ollama_available() -> bool:
    try:
        ollama.list()
        return True
    except Exception:
        return False


# ---------- Прогресс / ETA ----------
def _fmt_dur(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} ч {m:02d} мин"
    if m:
        return f"{m} мин {s:02d} с"
    return f"{s} с"


def _scan_progress(chapters, chunks_dir):
    """Считает общее число кусков, сколько уже на диске, и первый незавершённый (глава, кусок)."""
    total = 0
    done = 0
    resume = None
    for ch_idx, ch in enumerate(chapters, 1):
        n = len(ch["chunks"])
        total += n
        for c_idx in range(n):
            wav = os.path.join(chunks_dir, f"ch{ch_idx:03d}_part{c_idx:04d}.wav")
            if os.path.exists(wav) and os.path.getsize(wav) > 1000:
                done += 1
            elif resume is None:
                resume = (ch_idx, c_idx + 1)   # 1-based для лога
    return total, done, resume


# ---------- main ----------
def main():
    os.makedirs("work", exist_ok=True)
    _check_env()
    fp = _fingerprint()
    #work_dir = f"work_{fp}"
    work_dir = os.path.join("work", f"work_{fp}")
    chunks_dir = os.path.join(work_dir, "chunks")
    cache_file = os.path.join(work_dir, "chapters_cache.json")
    review_log = os.path.join(work_dir, "review_log.jsonl")
    os.makedirs(chunks_dir, exist_ok=True)

    book_meta = text_prep.extract_metadata(config.INPUT_BOOK)
    print(f"Книга: «{book_meta['title']}» — {book_meta['author']}")
    out_dir = os.path.join(config.OUTPUT_DIR,
                           f"{audio_utils.sanitize_filename(book_meta['title'])}_{fp[:6]}_{_encode_sig()}")
    os.makedirs(out_dir, exist_ok=True)

    cover_path = text_prep.extract_cover(config.INPUT_BOOK, work_dir)
    if cover_path:
        print(f"Обложка извлечена: {cover_path}")

    # 1. Текст
    chapters = None
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                chapters = json.load(f)
            print(f"Загружен кэш ({len(chapters)} глав).")
        except (json.JSONDecodeError, OSError):
            print("Кэш повреждён — пересоздаю.")
    if chapters is None:
        raw = text_prep.extract_chapters(config.INPUT_BOOK)
        if not raw:
            raise SystemExit("Не удалось извлечь ни одной главы.")
        print(f"Найдено глав: {len(raw)}")
        use_llm = config.USE_LLM_NORMALIZER
        if use_llm and not _ollama_available():
            print("Ollama недоступна — нормализация чисел пропущена.")
            use_llm = False
        chapters = text_prep.prepare_all_chapters(raw, use_llm=use_llm)
        tmp = cache_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(chapters, f, ensure_ascii=False, indent=2)
        os.replace(tmp, cache_file)
    if not any(ch["chunks"] for ch in chapters):
        raise SystemExit("Все главы пусты после подготовки.")

    risk_words = quality.load_risk_words(config.RISK_WORDS_FILE)
    print(f"Словарь риска: {len(risk_words)} форм.")

    # Точка возобновления и стартовый прогресс
    total_chunks, done_chunks, resume = _scan_progress(chapters, chunks_dir)
    if resume is not None:
        print(f"Возобновляю с главы {resume[0]}, кусок {resume[1]} "
              f"(готово {done_chunks}/{total_chunks} кусков).")
    else:
        print(f"Все {total_chunks} кусков уже озвучены — перехожу к кодированию.")

    # 2. Модель + адаптер (грузим только если есть что синтезировать)
    model = None
    voice_prompt = None
    if resume is not None:
        model = tts_utils.load_model()
        if config.USE_STRESS and config.STRESS_ADAPTER_DIR:
            n = tts_utils.merge_stress_adapter(model, config.STRESS_ADAPTER_DIR, config.STRESS_LORA_BETA)
            print(f"Адаптер ударений влит: {n} матриц (beta={config.STRESS_LORA_BETA}).")
        elif config.USE_STRESS and "stress" not in config.TTS_MODEL_ID.lower():
            print("ВНИМАНИЕ: USE_STRESS=True, но модель без адаптера — знаки будут игнорироваться.")
        voice_prompt = model.create_voice_clone_prompt(ref_audio=config.REF_AUDIO, ref_text=config.REF_TEXT)

    # 3. Озвучка (генерация + ASR-контроль + повторы живут в quality)
    completed = []
    synth_count = 0
    synth_time = 0.0
    for ch_idx, ch in enumerate(chapters, 1):
        if not ch["chunks"]:
            print(f"[{ch_idx}/{len(chapters)}] «{ch['title']}» пуста — пропускаю.")
            continue
        title = ch["title"]
        chapter_mp3 = os.path.join(out_dir, f"{ch_idx:03d}_{audio_utils.sanitize_filename(title)}.mp3")
        wav_files = [os.path.join(chunks_dir, f"ch{ch_idx:03d}_part{c:04d}.wav") for c in range(len(ch["chunks"]))]
        completed.append({"title": title, "mp3": chapter_mp3, "wavs": wav_files})
        if os.path.exists(chapter_mp3) and os.path.getsize(chapter_mp3) > 5000:
            print(f"[{ch_idx}/{len(chapters)}] «{title}» уже готова.")
            continue
        for c_idx, txt in enumerate(tqdm(ch["chunks"], desc=f"Глава {ch_idx}/{len(chapters)}")):
            out_wav = wav_files[c_idx]
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                continue
            t0 = time.perf_counter()
            quality.synthesize_checked(model, voice_prompt, txt, out_wav, risk_words, review_log)
            dt = time.perf_counter() - t0
            synth_count += 1
            synth_time += dt
            done_chunks += 1
            remaining = total_chunks - done_chunks
            if synth_count > 0 and remaining > 0:
                eta = synth_time / synth_count * remaining
                tqdm.write(f"Озвучено {done_chunks}/{total_chunks} кусков, осталось ~{_fmt_dur(eta)}")
        audio_utils.merge_wavs_to_mp3(wav_files, chapter_mp3, title=title,
                                      artist=book_meta["author"], album=book_meta["title"], track=ch_idx)

    # 4. M4B
    if config.MAKE_M4B and completed:
        out_m4b = os.path.join(out_dir, f"{audio_utils.sanitize_filename(book_meta['title'])}.m4b")
        print(f"Сборка M4B: {out_m4b}...")
        audio_utils.build_m4b(completed, out_m4b, cover_path=cover_path, metadata=book_meta)

    # 5. Уборка
    if config.CLEANUP_WAVS:
        removed = 0
        for ch in completed:
            for w in ch["wavs"]:
                if os.path.exists(w):
                    os.remove(w)
                    removed += 1
        print(f"Удалено WAV-фрагментов: {removed}")

    n = quality.count_review(review_log)
    if n:
        print(f"Требуют прослушивания: {n} кусков -> {review_log}")
    if synth_count:
        print(f"Синтезировано за этот запуск: {synth_count} кусков за {_fmt_dur(synth_time)} "
              f"(в среднем {synth_time / synth_count:.1f} с/кусок).")
    print(f"Готово! Файлы сохранены в {out_dir}")


if __name__ == "__main__":
    raise SystemExit(run())
