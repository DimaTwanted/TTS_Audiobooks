import json
import os
import re
import time
from difflib import SequenceMatcher

import numpy as np
import soundfile as sf
import torch

from . import config
from .text_prep import _ACUTE, _WORD_RE

_ASR_WORD_RE = re.compile(r"[А-Яа-яЁё́]+")

# ---------- Словарь риска ----------
# Формы слов, где ошибка ударения меняет смысл. Нормализованы: нижний регистр, «е» вместо «ё».
# Знак с этих слов НЕ снимается при ASR-повторах. Дополняй через RISK_WORDS_FILE.
RISK_WORDS = {
    "замок", "замка", "замку", "замком", "замке", "замки", "замков", "замкам", "замками", "замках",
    "мука", "муки", "муке", "муку", "мукой",
    "стоит",
    "дорога", "дороги", "дорог", "дорогой", "дорогам", "дорогами", "дорогах",
    "звезда", "звезды", "звезду", "звезд", "звездам", "звездами", "звездах",
    "снежки", "снежок", "снежка",
    "атлас", "атласа", "атласу", "атласом", "атласе",
    "белок", "белка", "белку", "белком", "белке", "белки", "белков",
    "вести", "весть", "вестей",
    "воды", "вода", "войны", "война", "горы", "гора", "ноги", "нога", "руки", "рука",
    "духи", "духов", "ирис", "ириса", "кружки", "кружка", "леса", "лес", "масла", "масло",
    "меры", "мера", "орган", "органа", "органы", "парит", "пекла", "пили", "плачу",
    "полки", "полка", "поры", "пора", "пропасть", "села", "село", "сети", "сеть",
    "снега", "снег", "сосны", "сосна", "спины", "спина", "стопы", "стопа", "страны", "страна",
    "суда", "суд", "тела", "тело", "теста", "тесто", "тома", "том", "тропы", "тропа",
    "туши", "тушь", "шелка", "шелк", "дома", "дом", "души", "душа", "ели", "ель",
    "заросли", "камни", "камень", "колос", "колоса", "косы", "коса", "меха", "мех",
    "облака", "облако", "паруса", "парус", "повара", "повар", "реки", "река", "смолы", "смола",
    "среды", "среда", "стены", "стена", "угли", "уголь", "ходы", "ход",
}


def load_risk_words(extra_file: str | None = None) -> set:
    words = set(RISK_WORDS)
    if extra_file and os.path.exists(extra_file):
        with open(extra_file, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower().replace("ё", "е").replace(_ACUTE, "")
                if w and not w.startswith("#"):
                    words.add(w)
    return words


def _unmark(w: str) -> str:
    return w.replace(_ACUTE, "")


def strip_marks_except_risk(text: str, risk: set) -> str:
    def fix(m):
        w = m.group(0)
        core = _unmark(w).lower().replace("ё", "е")
        return w if core in risk else _unmark(w)
    return _WORD_RE.sub(fix, text)


def strip_marks_from_words(text: str, words_to_strip, risk: set) -> str:
    targets = {w.lower().replace("ё", "е") for w in words_to_strip}
    def fix(m):
        w = m.group(0)
        core = _unmark(w).lower().replace("ё", "е")
        if core in risk:
            return w
        return _unmark(w) if core in targets else w
    return _WORD_RE.sub(fix, text)


# ---------- ASR-сравнение ----------
def normalize_for_asr(text: str) -> str:
    text = text.replace(_ACUTE, "").lower().replace("ё", "е")
    text = re.sub(r"[^а-я0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_similarity(ref: str, hyp: str) -> float:
    r = normalize_for_asr(ref).split()
    h = normalize_for_asr(hyp).split()
    if not r:
        return 1.0
    return SequenceMatcher(None, r, h).ratio()


def missing_marked_words(text: str, heard: str, risk: set) -> list:
    hyp = set(normalize_for_asr(heard).split())
    missing = []
    for m in _ASR_WORD_RE.finditer(text):
        w = m.group(0)
        if _ACUTE not in w:
            continue
        core = _unmark(w).lower().replace("ё", "е")
        if core in risk or core in hyp:
            continue
        missing.append(core)
    return missing


# ---------- Лог ревью ----------
def log_review(path: str, wav: str, original: str, used: str, score: float):
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"wav": wav, "score": round(score, 3),
                                "original": original, "used": used}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def count_review(path: str) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


# ---------- ASR-движок ----------
_ASR_MODEL = None


def get_asr():
    global _ASR_MODEL
    if _ASR_MODEL is None:
        from faster_whisper import WhisperModel
        print(f"Загрузка ASR {config.ASR_MODEL} ({config.ASR_DEVICE}/{config.ASR_COMPUTE})...")
        _ASR_MODEL = WhisperModel(config.ASR_MODEL, device=config.ASR_DEVICE, compute_type=config.ASR_COMPUTE)
    return _ASR_MODEL


def transcribe(path: str) -> str:
    segments, _ = get_asr().transcribe(path, language="ru", beam_size=5, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments)


# ---------- Проверка звука и синтез с контролем ----------
# def audio_broken(audio, sr, text) -> bool:
#     if audio.size == 0:
#         return True
#     rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
#     peak = float(np.max(np.abs(audio)))
#     if rms < 1e-4 and peak < 1e-3:                 # почти тишина
#         return True
#     if audio.size / sr < 0.35 and len(text) > 15:  # ранний EOS
#         return True
#     return False

def audio_broken(audio, sr, text) -> bool:
    if audio.size == 0:
        return True
    
    # Проверка тишины
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    peak = float(np.max(np.abs(audio)))
    if rms < 1e-4 and peak < 1e-3:
        return True
    
    # Проверка раннего обрыва (короткий текст)
    plain_len = len(text.replace("\u0301", ""))
    if audio.size / sr < 0.5 and plain_len > 10:
        return True
    
    # Проверка резкого начала (амплитуда в первых 0.1 сек слишком низкая)
    start_samples = int(sr * 0.1)
    if audio.size > start_samples:
        start_rms = float(np.sqrt(np.mean(np.square(audio[:start_samples].astype(np.float64)))))
        if start_rms < 0.01 and peak > 0.1:
            return True  # Начало тихое, потом громко — вероятно, обрыв
    
    # Проверка резкого конца
    end_samples = int(sr * 0.1)
    if audio.size > end_samples:
        end_rms = float(np.sqrt(np.mean(np.square(audio[-end_samples:].astype(np.float64)))))
        if end_rms < 0.01 and peak > 0.1:
            return True  # Конец тихий — вероятно, оборвалось
    
    return False

def add_silence_to_start(wav_path: str, silence_sec: float = 0.7):
    """Добавляет тишину в начало WAV-файла."""
    import soundfile as sf
    import numpy as np
    
    audio, sr = sf.read(wav_path)
    silence = np.zeros(int(sr * silence_sec), dtype=audio.dtype)
    audio_with_silence = np.concatenate([silence, audio])
    sf.write(wav_path, audio_with_silence, sr)

def synthesize_checked(model, voice_prompt, txt: str, out_wav: str, risk_words: set, review_log: str):
    """Генерация куска с повторами: обрыв/тишина -> новый seed; ASR-неузнавание -> снятие знака (кроме риска)."""
    use_asr = config.USE_ASR_CHECK
    current_text = txt
    best = None                     # (score, audio, sr, used_text)
    last_err = None
    tmp = out_wav + ".tmp.wav"
    tries = config.ASR_MAX_TRIES if use_asr else 3
    try:
        for attempt in range(tries):
            try:
                torch.manual_seed(config.TTS_BASE_SEED + attempt)
                wavs, sr = model.generate_voice_clone(
                    text=current_text, language=config.TTS_LANGUAGE, voice_clone_prompt=voice_prompt,
                    temperature=config.TTS_TEMPERATURE, top_p=config.TTS_TOP_P,
                )
                audio = wavs[0]
                if hasattr(audio, "cpu"):
                    audio = audio.detach().cpu().numpy()
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                if audio_broken(audio, sr, current_text):
                    continue                       # обрыв/тишина — новый seed, тот же текст
                sf.write(tmp, audio, int(sr))
                score = 1.0
                if use_asr:
                    heard = transcribe(tmp)
                    score = word_similarity(current_text, heard)
                if best is None or score > best[0]:
                    best = (score, audio, sr, current_text)
                if score >= config.ASR_THRESHOLD:
                    os.replace(tmp, out_wav)
                    return
                if use_asr:
                    missing = missing_marked_words(current_text, heard, risk_words)
                    if missing:
                        current_text = strip_marks_from_words(current_text, missing, risk_words)
                    else:
                        current_text = strip_marks_except_risk(current_text, risk_words)
            except Exception as e:
                import traceback        # ВРЕМЕННО: показать полный стек
                traceback.print_exc()   # ВРЕМЕННО: показать полный стек
                last_err = e
                time.sleep(2 * (attempt + 1))
        if best is not None:
            sf.write(tmp, best[1], int(best[2]))
            os.replace(tmp, out_wav)
            add_silence_to_start(out_wav, silence_sec=0.7)  #Добавление тишины в начале главы
            print(f"  ! подозрительный кусок (score={best[0]:.2f}), оставлен лучший дубль: {txt[:40]}…")
            log_review(review_log, out_wav, txt, best[3], best[0])
            return
        raise RuntimeError(f"Не удалось озвучить кусок: {last_err}")
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
