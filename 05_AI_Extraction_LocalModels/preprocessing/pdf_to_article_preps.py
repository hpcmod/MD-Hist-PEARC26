from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

try:
    import pymupdf
except ImportError:  # pragma: no cover - exercised only when dependency is absent
    try:
        import fitz as pymupdf
    except ImportError:
        pymupdf = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF_DIR = REPO_ROOT / "data" / "article_pdfs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "article_preps"
DEFAULT_TEST_ARTICLES_CONFIG = (
    REPO_ROOT / "05_AI_Extraction_LocalModels" / "configs" / "test_articles.json"
)
ARTICLE_PDF_RE = re.compile(r"^a(?P<article_id>\d+)\.pdf$", re.IGNORECASE)


@dataclass
class ArticlePrepMetadata:
    article_id: int
    source_pdf: str
    output_dir: str
    text_file: str
    page_image_pattern: str
    page_count: int
    text_char_count: int
    text_extraction_method: str
    image_render_dpi: int
    image_format: str
    image_quality: int
    pdf_sha256: str
    prep_wall_seconds: float


def require_pymupdf() -> None:
    if pymupdf is None:
        raise SystemExit(
            "PyMuPDF is required for article prep generation.\n"
            "Install it with: uv pip install pymupdf\n"
            "or: python -m pip install pymupdf"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_article_id(pdf_path: Path) -> int:
    match = ARTICLE_PDF_RE.match(pdf_path.name)
    if match is None:
        raise ValueError(f"Expected PDF name like a123.pdf, got: {pdf_path.name}")
    return int(match.group("article_id"))


def iter_article_pdfs(pdf_dir: Path, article_ids: set[int] | None) -> list[Path]:
    pdfs = []
    for pdf_path in sorted(pdf_dir.glob("a*.pdf"), key=lambda p: parse_article_id(p)):
        article_id = parse_article_id(pdf_path)
        if article_ids is None or article_id in article_ids:
            pdfs.append(pdf_path)
    return pdfs


def extract_page_text(page: pymupdf.Page, page_number: int) -> str:
    text = page.get_text("text", sort=True).strip()
    return f"\n\n=== Page {page_number} ===\n\n{text}\n"


def render_page_jpeg(
    page: pymupdf.Page,
    output_path: Path,
    *,
    dpi: int,
    quality: int,
) -> None:
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    pixmap.save(str(output_path), jpg_quality=quality)


def prepare_article(
    pdf_path: Path,
    output_root: Path,
    *,
    dpi: int,
    quality: int,
    overwrite: bool,
) -> ArticlePrepMetadata:
    require_pymupdf()

    article_id = parse_article_id(pdf_path)
    article_dir = output_root / f"a{article_id}"
    text_path = article_dir / "text.txt"
    metadata_path = article_dir / "metadata.json"

    if article_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists for a{article_id}: {article_dir}. "
            "Use --overwrite to regenerate it."
        )

    if article_dir.exists():
        shutil.rmtree(article_dir)
    article_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    page_texts: list[str] = []

    doc = pymupdf.open(pdf_path)
    try:
        for page_index, page in enumerate(doc, start=1):
            page_texts.append(extract_page_text(page, page_index))
            image_path = article_dir / f"page{page_index:03d}.jpeg"
            render_page_jpeg(page, image_path, dpi=dpi, quality=quality)
    finally:
        page_count = len(doc)
        doc.close()

    text = "".join(page_texts).strip() + "\n"
    text_path.write_text(text, encoding="utf-8")

    metadata = ArticlePrepMetadata(
        article_id=article_id,
        source_pdf=display_path(pdf_path),
        output_dir=display_path(article_dir),
        text_file=display_path(text_path),
        page_image_pattern=display_path(article_dir / "page%03d.jpeg"),
        page_count=page_count,
        text_char_count=len(text),
        text_extraction_method="PyMuPDF Page.get_text('text', sort=True)",
        image_render_dpi=dpi,
        image_format="jpeg",
        image_quality=quality,
        pdf_sha256=sha256_file(pdf_path),
        prep_wall_seconds=perf_counter() - t0,
    )
    metadata_path.write_text(
        json.dumps(asdict(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_article_ids(raw_ids: list[str] | None) -> set[int] | None:
    if not raw_ids:
        return None

    article_ids: set[int] = set()
    for raw_id in raw_ids:
        for part in raw_id.split(","):
            part = part.strip().removeprefix("a")
            if not part:
                continue
            article_ids.add(int(part))
    return article_ids


def load_article_ids_config(config_path: Path) -> set[int]:
    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)

    article_ids = config.get("article_ids")
    if not isinstance(article_ids, list):
        raise ValueError(f"Expected article_ids list in config: {config_path}")

    return {int(article_id) for article_id in article_ids}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare article PDFs for local LLM benchmarks by extracting text "
            "and rendering each page as a JPEG."
        )
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=DEFAULT_PDF_DIR,
        help="Directory containing input PDFs named a<article_id>.pdf.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where article prep folders will be written.",
    )
    parser.add_argument(
        "--article-ids",
        nargs="*",
        help="Optional article ids to process, e.g. --article-ids 1 2 10 or 1,2,10.",
    )
    parser.add_argument(
        "--test-articles",
        action="store_true",
        help=(
            "Process the shared accuracy-test article set from "
            "05_AI_Extraction_LocalModels/configs/test_articles.json."
        ),
    )
    parser.add_argument(
        "--article-id-config",
        type=Path,
        default=DEFAULT_TEST_ARTICLES_CONFIG,
        help="JSON config containing an article_ids list; used with --test-articles.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of matching PDFs to process.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="JPEG render resolution in dots per inch.",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=85,
        help="JPEG quality, from 1 to 100.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate article prep folders if they already exist.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.test_articles and args.article_ids:
        parser.error("Use either --test-articles or --article-ids, not both.")

    article_ids = parse_article_ids(args.article_ids)
    if args.test_articles:
        article_id_config = args.article_id_config.resolve()
        if not article_id_config.exists():
            parser.error(f"Article ID config does not exist: {article_id_config}")
        article_ids = load_article_ids_config(article_id_config)

    pdf_dir = args.pdf_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not pdf_dir.exists():
        parser.error(f"PDF directory does not exist: {pdf_dir}")

    pdfs = iter_article_pdfs(pdf_dir, article_ids)
    if args.limit is not None:
        pdfs = pdfs[: args.limit]

    if not pdfs:
        parser.error("No matching article PDFs found.")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(pdfs)} article(s) into {output_dir}")

    failures = 0
    for pdf_path in pdfs:
        article_id = parse_article_id(pdf_path)
        try:
            metadata = prepare_article(
                pdf_path,
                output_dir,
                dpi=args.dpi,
                quality=args.quality,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            failures += 1
            print(f"a{article_id}: FAILED: {exc}")
            continue

        print(
            f"a{article_id}: {metadata.page_count} pages, "
            f"{metadata.text_char_count} chars, "
            f"{metadata.prep_wall_seconds:.2f}s"
        )

    if failures:
        print(f"Completed with {failures} failure(s).")
        return 1

    print("Completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
