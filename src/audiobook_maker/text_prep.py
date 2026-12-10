import base64
import os
import re
import warnings

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup, Tag
import ollama
from ruaccent import RUAccent
from tqdm import tqdm

from . import config

warnings.filterwarnings("ignore", category=UserWarning, module="ebooklib")

SYSTEM_PROMPT = (
    "Ты — редактор-корректор для диктора аудиокниг. "
    "Подготовь русский текст к чтению вслух:\n"
    "1. Замени все цифры, даты, проценты и дроби на слова в правильном падеже, "
    "роде и числе по контексту («в 1995 г.» -> «в тысяча девятьсот девяносто пятом году»).\n"
    "2. Римские цифры переводи в порядковые числительные словами («Елизавета II» -> «Елизавета Вторая»).\n"
    "3. Расшифруй сокращения («т.е.» -> «то есть», «и т.д.» -> «и так далее»).\n"
    "4. ЗАПРЕЩЕНО менять порядок слов, пересказывать или добавлять комментарии. "
    "Верни только готовый текст."
)

_NORM_TRIGGER = re.compile(
    r"\d|[№%]|\b[IVXLCDM]{2,}\b|\b(?:т\.\s?[екдп]\.|гг?\.|см\.|стр\.|руб\.|коп\.|др\.|пр\.)"
)
_SENTENCE_RE = re.compile(
    r"(?<!\b[а-яёА-ЯЁa-zA-Z]\.)"
    r"(?:(?<=[.!?…][»”\")\]])|(?<=[.!?…]))"
    r"\s+"
)

# ---------- Ударения ----------
# U+0301 записан escape-ом: сам символ невидим и легко теряется при копировании.
_ACUTE = "\u0301"
_RU_VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
_MARK_VOWELS = "аеиоуыэюяАЕИОУЫЭЮЯ"          # без ё: ё ударна сама
_WORD_RE = re.compile(r"[А-Яа-яЁё\u0301]+(?:-[А-Яа-яЁё\u0301]+)*")
_PARTICLES = {"ка", "то", "нибудь", "либо", "таки", "де", "с", "кась"}


def _plus_to_acute(text: str) -> str:
    # RUAccent «зам+ок» -> адаптер «замо́к»
    return re.sub(r"\+([" + _MARK_VOWELS + r"])", lambda m: m.group(1) + _ACUTE, text)


def _stress_postprocess(text: str) -> str:
    def fix(m):
        w = m.group(0)
        if "-" in w:
            parts = w.split("-")
            keep = next((i for i, p in enumerate(parts)
                         if _ACUTE in p and p.replace(_ACUTE, "").lower() not in _PARTICLES), None)
            return "-".join(p if i == keep else p.replace(_ACUTE, "") for i, p in enumerate(parts))
        core = w.replace(_ACUTE, "")
        if sum(c in _RU_VOWELS for c in core) <= 1:
            return core
        return w
    return _WORD_RE.sub(fix, text)


def _restore_case(original: str, marked_lower: str) -> str:
    norm = lambda s: s.replace("+", "").replace("ё", "е").replace("Ё", "Е")
    if norm(marked_lower) != norm(original.lower()):
        return marked_lower
    out, i = [], 0
    for ch in marked_lower:
        if ch == "+":
            out.append(ch)
        else:
            out.append(ch.upper() if original[i].isupper() else ch)
            i += 1
    return "".join(out)


def add_stress_marks(text: str, accentizer) -> str:
    # RUAccent точнее на словах в нижнем регистре (95.2% -> 97.4%), потом возвращаем заглавные.
    marked_lower = accentizer.process_all(text.lower())
    marked = _restore_case(text, marked_lower)
    return _stress_postprocess(_plus_to_acute(marked))


# ---------- Извлечение книги ----------
def extract_metadata(file_path: str) -> dict:
    ext = os.path.splitext(file_path)[1].lower()
    fallback_title = os.path.splitext(os.path.basename(file_path))[0]
    meta = {"title": fallback_title, "author": "Неизвестный автор"}
    try:
        if ext == ".fb2":
            with open(file_path, "rb") as f:
                soup = BeautifulSoup(f.read(), "xml")
            title_info = soup.find("title-info")
            if title_info:
                bt = title_info.find("book-title")
                if bt and bt.text.strip():
                    meta["title"] = bt.text.strip()
                authors = []
                for a in title_info.find_all("author"):
                    parts = [t.text.strip() for t in a.find_all(["first-name", "middle-name", "last-name"]) if t.text.strip()]
                    if parts:
                        authors.append(" ".join(parts))
                if authors:
                    meta["author"] = ", ".join(authors)
        elif ext == ".epub":
            book = epub.read_epub(file_path)
            titles = book.get_metadata("DC", "title")
            if titles and titles[0][0].strip():
                meta["title"] = titles[0][0].strip()
            creators = book.get_metadata("DC", "creator")
            authors = [c[0].strip() for c in creators if c[0].strip()]
            if authors:
                meta["author"] = ", ".join(authors)
    except Exception as e:
        print(f"Не удалось прочитать метаданные книги: {e}")
    return meta


def _image_ext(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"GIF8"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


def extract_cover(file_path: str, output_dir: str) -> str | None:
    ext = os.path.splitext(file_path)[1].lower()
    os.makedirs(output_dir, exist_ok=True)
    try:
        data = None
        if ext == ".fb2":
            with open(file_path, "rb") as f:
                soup = BeautifulSoup(f.read(), "xml")
            coverpage = soup.find("coverpage")
            image_tag = coverpage.find("image") if coverpage else None
            if image_tag:
                href = next((v for k, v in image_tag.attrs.items() if k.endswith("href")), None)
                if href:
                    binary_tag = soup.find("binary", id=href.lstrip("#"))
                    if binary_tag and binary_tag.text:
                        data = base64.b64decode(binary_tag.text.strip())
        elif ext == ".epub":
            book = epub.read_epub(file_path)
            cover_item = None
            for _, attrs in book.get_metadata("OPF", "meta"):
                if attrs.get("name") == "cover":
                    cover_item = book.get_item_with_id(attrs.get("content"))
                    break
            if cover_item is None:
                for it in book.get_items_of_type(ebooklib.ITEM_IMAGE):
                    if ("cover-image" in getattr(it, "properties", [])
                            or "cover" in it.get_name().lower() or "cover" in it.get_id().lower()):
                        cover_item = it
                        break
            if cover_item is not None:
                data = cover_item.get_content()
        if not data:
            return None
        img_ext = _image_ext(data)
        if img_ext is None:
            print("Обложка найдена, но это не изображение — пропускаю.")
            return None
        cover_path = os.path.join(output_dir, f"cover{img_ext}")
        with open(cover_path, "wb") as f:
            f.write(data)
        return cover_path
    except Exception as e:
        print(f"Не удалось извлечь обложку: {e}")
        return None


def _fb2_own_blocks(sec: Tag) -> list:
    """Текстовые блоки контейнера БЕЗ вложенных секций (стихи собираются по строфам)."""
    blocks = []
    for child in sec.children:
        if not isinstance(child, Tag) or child.name in ("section", "title", "empty-line"):
            continue
        if child.name in ("p", "subtitle", "v", "text-author"):
            t = child.get_text(" ", strip=True)
            if t:
                blocks.append(t)
        elif child.name == "poem":
            for stanza in child.find_all("stanza"):
                lines = [v.get_text(" ", strip=True) for v in stanza.find_all("v")]
                lines = [l for l in lines if l]
                if lines:
                    blocks.append(" ".join(lines))
        else:
            for t in child.find_all(["p", "subtitle", "v", "text-author"]):
                txt = t.get_text(" ", strip=True)
                if txt:
                    blocks.append(txt)
    return blocks


def _fb2_walk(sec: Tag, chapters: list, counter: list):
    title_tag = sec.find("title", recursive=False)
    title = title_tag.get_text(" ", strip=True) if title_tag else ""
    blocks = _fb2_own_blocks(sec)
    subs = sec.find_all("section", recursive=False)
    if blocks:
        if not title:
            counter[0] += 1
            title = f"Глава {counter[0]}"
        spoken = title if title[-1:] in ".!?…" else f"{title}."
        chapters.append({"title": title, "text": f"{spoken}\n" + "\n".join(blocks)})
    elif title and subs:
        spoken = title if title[-1:] in ".!?…" else f"{title}."
        chapters.append({"title": title, "text": spoken})
    for sub in subs:
        _fb2_walk(sub, chapters, counter)


def extract_chapters(file_path: str) -> list:
    ext = os.path.splitext(file_path)[1].lower()
    chapters = []
    if ext == ".fb2":
        with open(file_path, "rb") as f:
            soup = BeautifulSoup(f.read(), "xml")
        bodies = soup.find_all("body")
        main_body = next((b for b in bodies if not b.get("name")), bodies[0] if bodies else None)

        # Нет <body> — файл повреждён/не FB2. Оставим chapters пустым, сработает защита в main.
        if main_body is not None:
            for tag in main_body.find_all(["a", "binary", "stylesheet"]):
                tag.decompose()

            counter = [0]
            sections = main_body.find_all("section", recursive=False)
            for sec in sections:
                _fb2_walk(sec, chapters, counter)

            # FB2 без <section>: текст лежит прямо в <body> — собираем как одну главу «Книга».
            # Если секции есть, сюда попадёт пролог/эпиграф уровня body — он идёт первым.
            body_blocks = _fb2_own_blocks(main_body)
            if body_blocks:
                chapters.insert(0, {
                    "title": "Вступление" if sections else "Книга",
                    "text": "\n".join(body_blocks),
                })
    elif ext == ".epub":
        book = epub.read_epub(file_path)
        idx = 1
        for entry in book.spine:
            item = book.get_item_with_id(entry[0])
            if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
                continue
            if "nav" in getattr(item, "properties", []):
                continue
            soup = BeautifulSoup(item.get_content(), "html.parser")
            heading = soup.find(["h1", "h2", "h3"])
            title = heading.get_text(" ", strip=True) if heading else f"Глава {idx}"
            paragraphs = [p.get_text(" ", strip=True)
                          for p in soup.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li"])
                          if p.get_text(" ", strip=True)]
            full_text = "\n".join(paragraphs)
            if full_text.strip():
                chapters.append({"title": title, "text": full_text})
                idx += 1
    elif ext == ".txt":
        raw_text = None
        for enc in ("utf-8-sig", "cp1251"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    raw_text = f.read()
                break
            except UnicodeDecodeError:
                continue
        if raw_text is None:
            raise ValueError("Не удалось определить кодировку TXT (UTF-8 или CP1251).")
        parts = re.split(r"(?m)^((?:Глава|Часть|Пролог|Эпилог|Chapter|Part)\b.*)$", raw_text)
        if len(parts) > 1:
            if parts[0].strip():
                chapters.append({"title": "Вступление", "text": parts[0].strip()})
            for i in range(1, len(parts), 2):
                title = parts[i].strip()
                body = parts[i + 1].strip() if i + 1 < len(parts) else ""
                if body:
                    spoken = title if title[-1:] in ".!?…" else f"{title}."
                    chapters.append({"title": title, "text": f"{spoken}\n{body}"})
        else:
            chapters.append({"title": "Книга", "text": raw_text})
    else:
        raise ValueError(f"Неподдерживаемый формат: {ext}")
    return chapters


def _hard_split(sentence: str, max_chars: int) -> list:
    parts = []
    while len(sentence) > max_chars:
        cut = sentence.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        parts.append(sentence[:cut].rstrip())
        sentence = sentence[cut:].lstrip()
    if sentence:
        parts.append(sentence)
    return parts


# def split_into_chunks(text: str, max_chars: int) -> list:
#     chunks, current = [], ""
#     for paragraph in text.splitlines():
#         paragraph = paragraph.strip()
#         if not paragraph:
#             continue
#         for sentence in _SENTENCE_RE.split(paragraph):
#             sentence = sentence.strip()
#             if not sentence:
#                 continue
#             for piece in _hard_split(sentence, max_chars):
#                 if current and len(current) + 1 + len(piece) > max_chars:
#                     chunks.append(current)
#                     current = ""
#                 current = f"{current} {piece}" if current else piece
#         if current:
#             chunks.append(current)
#             current = ""
#     return chunks

# def split_into_chunks(text: str, max_chars: int) -> list:
#     chunks, current = [], ""
#     for paragraph in text.splitlines():
#         paragraph = paragraph.strip()
#         if not paragraph:
#             continue
#         for sentence in _SENTENCE_RE.split(paragraph):
#             sentence = sentence.strip()
#             if not sentence:
#                 continue
#             # Добавляем паузу после точки (0.3 сек = три пробела)
#             if sentence.endswith(('.', '!', '?')):
#                 sentence = sentence + "   "
#             for piece in _hard_split(sentence, max_chars):
#                 if current and len(current) + 1 + len(piece) > max_chars:
#                     chunks.append(current)
#                     current = ""
#                 current = f"{current} {piece}" if current else piece
#         if current:
#             chunks.append(current)
#             current = ""
#     return chunks

def split_into_chunks(text: str, max_chars: int) -> list:
    chunks, current = [], ""
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    
    for para_idx, paragraph in enumerate(paragraphs):
        for sentence in _SENTENCE_RE.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            for piece in _hard_split(sentence, max_chars):
                if current and len(current) + 1 + len(piece) > max_chars:
                    chunks.append(current)
                    current = ""
                current = f"{current} {piece}" if current else piece
        
        # После каждого абзаца (кроме последнего) добавляем паузу
        if para_idx < len(paragraphs) - 1 and current:
            chunks.append(current)
            current = ""
    
    if current:
        chunks.append(current)
    
    return chunks

def normalize_punctuation(text: str) -> str:
    """Убирает лишние пробелы и нормализует паузы."""
    # Убираем пробелы перед знаками препинания
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    # Убираем множественные пробелы
    text = re.sub(r'\s+', ' ', text)
    # Убираем пробелы после открывающих кавычек/скобок
    text = re.sub(r'([«"(])\s+', r'\1', text)
    # Убираем пробелы перед закрывающими кавычками/скобками
    text = re.sub(r'\s+([»")])', r'\1', text)
    """Добавляет паузы для знаков препинания."""
    # Троеточие = длинная пауза (3 пробела)
    text = text.replace("...", "   ")
    # Тире с пробелами = средняя пауза (2 пробела)
    text = re.sub(r'\s*—\s*', '  ', text)
    # Точка с запятой = средняя пауза
    text = text.replace(";", "  ")
    # Запятая = короткая пауза (1 пробел, но модель и так делает)
    return text.strip()

def normalize_with_llm(text: str) -> str:
    if not _NORM_TRIGGER.search(text):
        return text
    try:
        res = ollama.chat(
            model=config.OLLAMA_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
            options={"temperature": 0.0, "num_ctx": config.OLLAMA_NUM_CTX},
        )
        out = res["message"]["content"].strip()
    except Exception:
        return text
    if out.startswith("```"):
        out = re.sub(r"^```[^\n]*\n?", "", out)
        out = re.sub(r"\n?```$", "", out).strip()
    if not out or abs(len(out) - len(text)) > max(40, int(len(text) * 0.35)):
        return text
    return out


def prepare_all_chapters(raw_chapters, use_llm=None, use_yo=None, use_stress=None) -> list:
    use_llm = config.USE_LLM_NORMALIZER if use_llm is None else use_llm
    use_yo = config.USE_YO if use_yo is None else use_yo
    use_stress = config.USE_STRESS if use_stress is None else use_stress

    accentizer = None
    if use_stress or use_yo:
        try:
            accentizer = RUAccent()
            accentizer.load(omograph_model_size=config.RUACCENT_MODEL, use_dictionary=True)
        except Exception as e:
            print(f"RUAccent недоступен ({e}) — разметка пропущена.")

    prepared = []
    for ch in tqdm(raw_chapters, desc="Подготовка глав"):
        norm_chunks = []
        for chunk in split_into_chunks(normalize_punctuation(ch["text"]), config.MAX_CHARS):
            txt = normalize_with_llm(chunk) if use_llm else chunk
            if accentizer:
                if use_stress:
                    txt = add_stress_marks(txt, accentizer)
                elif hasattr(accentizer, "process_yo"):
                    txt = accentizer.process_yo(txt)
                else:
                    txt = accentizer.process_all(txt).replace("+", "")
            norm_chunks.append(txt)
        prepared.append({"title": ch["title"], "chunks": norm_chunks})

    if use_llm:
        try:
            ollama.generate(model=config.OLLAMA_MODEL, prompt="", keep_alive=0)
        except Exception:
            pass
    if accentizer:
        del accentizer
    return prepared
