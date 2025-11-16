from __future__ import annotations

import asyncio
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import aiofiles
import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub
from tqdm import tqdm

from .engine import TranslationEngine


@dataclass
class Paragraph:
    text: str
    translated: bool = False
    translation: Optional[str] = None
    summary: Optional[str] = None
    tag: str = "p"
    attributes: Dict[str, str] = field(default_factory=dict)


TEXT_ELEMENTS = [
    "p",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "title",
    "blockquote",
    "caption",
    "figcaption",
    "td",
    "th",
    "li",
    "dt",
    "dd",
]
SKIP_ELEMENTS = {"script", "style", "code", "pre"}


async def save_progress_async(paragraphs: Sequence[Paragraph], output_dir: Path, basename: str) -> None:
    progress_file = output_dir / f"{basename}_progress.pkl"
    async with aiofiles.open(progress_file, "wb") as handle:
        await handle.write(pickle.dumps(paragraphs))


def load_progress(output_dir: Path, basename: str) -> Optional[List[Paragraph]]:
    progress_file = output_dir / f"{basename}_progress.pkl"
    if not progress_file.exists():
        return None
    with progress_file.open("rb") as handle:
        return pickle.load(handle)


def extract_paragraphs(epub_path: Path | str) -> List[Paragraph]:
    book = epub.read_epub(str(epub_path))
    paragraphs: List[Paragraph] = []

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")

        for elem in soup.find_all(SKIP_ELEMENTS):
            elem.decompose()

        for elem in soup.find_all(TEXT_ELEMENTS):
            if elem.parent and elem.parent.name in SKIP_ELEMENTS:
                continue
            text = elem.get_text().strip()
            if not text:
                continue
            paragraphs.append(
                Paragraph(
                    text=text,
                    tag=elem.name,
                    attributes=dict(elem.attrs),
                )
            )

    return paragraphs


async def process_batch(
    engine: TranslationEngine,
    paragraphs: List[Paragraph],
    batch_indices: List[int],
    para_dir: Path,
    output_dir: Path,
    basename: str,
    pbar: tqdm,
    *,
    summarize: bool,
) -> None:
    batch_positions = [idx for idx in batch_indices if not paragraphs[idx].translated]
    if not batch_positions:
        return

    batch_texts = [paragraphs[idx].text for idx in batch_positions]

    if summarize:
        summaries = await engine.summarize_batch(batch_texts)
        for idx, summary in zip(batch_positions, summaries):
            paragraphs[idx].summary = summary
        batch_texts = summaries

    translations = await engine.translate_batch(batch_texts)

    for idx, translation in zip(batch_positions, translations):
        paragraphs[idx].translation = translation
        paragraphs[idx].translated = True
        await _write_paragraph_file(
            para_dir=para_dir,
            index=idx,
            paragraph=paragraphs[idx],
        )
        pbar.update(1)

    await save_progress_async(paragraphs, output_dir, basename)


async def _write_paragraph_file(*, para_dir: Path, index: int, paragraph: Paragraph) -> None:
    async with aiofiles.open(para_dir / f"para_{index:04d}.txt", "w", encoding="utf-8") as handle:
        content = [f"Original:\n{paragraph.text}\n"]
        if paragraph.summary:
            content.append(f"Summary:\n{paragraph.summary}\n")
        if paragraph.translation:
            content.append(f"Translation:\n{paragraph.translation}")
        await handle.write("\n".join(content))


def create_translated_epub(
    paragraphs: Sequence[Paragraph],
    original_epub_path: Path,
    output_path: Path,
    dest_lang: str,
) -> None:
    book = epub.read_epub(str(original_epub_path))
    new_book = epub.EpubBook()

    for metadata in book.metadata:
        if metadata[0] == "DC":
            field, value, extra = metadata[1]
            if field == "identifier":
                new_book.set_identifier(value)
            elif field == "title":
                new_book.set_title(f"{value} ({dest_lang})")
            elif field == "creator":
                new_book.add_author(value)
            elif field == "language":
                continue
            else:
                new_book.add_metadata("DC", field, value)

    new_book.set_language(dest_lang)
    new_book.spine = book.spine
    new_book.toc = book.toc

    para_index = 0

    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            soup = BeautifulSoup(item.get_content(), "html.parser")

            for elem in soup.find_all(TEXT_ELEMENTS):
                if not elem.get_text().strip():
                    continue
                if elem.parent and elem.parent.name in SKIP_ELEMENTS:
                    continue
                if para_index < len(paragraphs) and paragraphs[para_index].translation:
                    elem.string = paragraphs[para_index].translation
                para_index += 1

            new_item = epub.EpubItem(
                uid=item.get_id(),
                file_name=item.get_name(),
                media_type=item.media_type,
                content=str(soup).encode("utf-8"),
            )
            new_book.add_item(new_item)
        else:
            new_book.add_item(item)

    new_book.add_item(epub.EpubNcx())
    new_book.add_item(epub.EpubNav())

    epub.write_epub(str(output_path), new_book)


async def translate_book(
    engine: TranslationEngine,
    input_epub: Path,
    output_dir: Path,
    dest_lang: str,
    *,
    resume: bool,
    batch_size: int,
    summarize: bool,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    basename = input_epub.stem

    paragraphs = load_progress(output_dir, basename) if resume else None
    if paragraphs is None:
        paragraphs = extract_paragraphs(input_epub)

    para_dir = output_dir / f"{basename}_paragraphs"
    para_dir.mkdir(exist_ok=True)

    total = len(paragraphs)
    with tqdm(total=total, desc="Translating", unit="para") as pbar:
        for start in range(0, total, batch_size):
            batch_indices = list(range(start, min(start + batch_size, total)))
            await process_batch(
                engine,
                paragraphs,
                batch_indices,
                para_dir,
                output_dir,
                basename,
                pbar,
                summarize=summarize,
            )
            await asyncio.sleep(0.05)

    output_epub = output_dir / f"{basename}_{dest_lang}.epub"
    create_translated_epub(paragraphs, input_epub, output_epub, dest_lang)
    return output_epub
