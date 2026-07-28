#!/usr/bin/env python3
"""Download article PDFs from DOI metadata with browser fallback.

Pipeline:
1. Read article metadata from CSV.
2. Normalize DOI and try OA sources in order:
   - Crossref
   - OpenAlex
   - Unpaywall
3. If needed, fall back to Playwright with a persistent browser profile.
4. Save PDFs to data/article_pdfs/a<article_id>.pdf.
5. Write a manifest JSON with success/failure details for every attempted row.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import os
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, urlparse

import requests
from requests import Response, Session
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = REPO_ROOT / "data" / "publication_references" / "articles_to_download.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "article_pdfs"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "02_GettingPDFs" / "manifest.json"
DEFAULT_FAILED_PAGES_DIR = REPO_ROOT / "02_GettingPDFs" / "failed_pages"
DEFAULT_PROFILE_BASE_DIR = REPO_ROOT / "02_GettingPDFs" / ".playwright-profile"
DEFAULT_LINKS_HTML_PATH = REPO_ROOT / "02_GettingPDFs" / "pdf_link_export.html"

CONNECT_TIMEOUT_SECONDS = 15
READ_TIMEOUT_SECONDS = 90
MAX_PDF_BYTES = 150 * 1024 * 1024
MIN_PDF_BYTES = 1_024
PDF_SIGNATURE = b"%PDF-"

DEFAULT_HEADERS = {
    "User-Agent": "MD-Hist-PDF-Downloader/1.0 (+https://github.com/; contact via project maintainer)",
    "Accept": "application/pdf,application/octet-stream,text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

PLAYWRIGHT_PDF_BUTTON_SELECTORS = [
    "a[href$='.pdf']",
    "a[href*='.pdf?']",
    "a[href*='article-pdf']",
    "a[href*='/pdf/']",
    "a[data-track-action*='pdf' i]",
    "a[title*='pdf' i]",
    "a[aria-label*='pdf' i]",
    "button[aria-label*='pdf' i]",
    "button:has-text('PDF')",
    "a:has-text('PDF')",
    "a:has-text('Get PDF')",
    "a:has-text('Download PDF')",
    "a:has-text('Article PDF')",
    "button:has-text('Download PDF')",
    "a:has-text('Full Text PDF')",
]


class DownloadError(Exception):
    """Raised when a PDF cannot be downloaded or validated."""


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sanitize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def normalize_doi(raw_doi: str) -> str:
    doi = sanitize_text(raw_doi)
    if not doi:
        return ""

    doi = doi.strip()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    doi = doi.replace("https://dx.doi.org/", "").replace("http://dx.doi.org/", "")
    doi = doi.strip()
    doi = re.sub(r"\s+", "", doi)
    doi = doi.rstrip(".,;)")
    return doi


def is_probably_pdf(response: Response, first_chunk: bytes) -> bool:
    content_type = response.headers.get("content-type", "").lower()
    if "application/pdf" in content_type:
        return True
    return first_chunk.startswith(PDF_SIGNATURE)


def response_text_excerpt(response: Response, limit: int = 800) -> str:
    try:
        text = response.text
    except Exception:
        return ""
    return text[:limit]


@dataclass
class ArticleRecord:
    article_id: int
    doi: str
    doi_link: str
    title: str = ""
    year: str = ""
    raw_row: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttemptRecord:
    source: str
    url: str = ""
    status: str = "pending"
    note: str = ""
    http_status: int | None = None
    content_type: str = ""
    timestamp: str = field(default_factory=utc_now_iso)


@dataclass
class ManifestRecord:
    article_id: int
    doi: str
    doi_link: str
    title: str
    year: str
    output_pdf: str
    status: str = "pending"
    source_used: str = ""
    note: str = ""
    skipped_existing: bool = False
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: str = ""
    attempts: list[dict[str, Any]] = field(default_factory=list)
    candidate_urls: list[str] = field(default_factory=list)
    failed_page_path: str = ""

    def add_attempt(self, attempt: AttemptRecord) -> None:
        self.attempts.append(asdict(attempt))

    def add_candidate_urls(self, urls: Iterable[str]) -> None:
        seen = set(self.candidate_urls)
        for url in urls:
            value = sanitize_text(url)
            if not value or value in seen:
                continue
            self.candidate_urls.append(value)
            seen.add(value)


@dataclass
class LinkExportRecord:
    article_id: int
    doi: str
    doi_link: str
    title: str
    year: str
    existing_pdf: str = ""
    candidate_urls: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class PdfDownloader:
    def __init__(
        self,
        session: Session,
        output_dir: Path,
        failed_pages_dir: Path,
        wait_seconds: float,
        use_playwright: bool,
        playwright_profile_dir: Path,
        playwright_browser: str,
        headless: bool,
        unpaywall_email: str | None,
        overwrite: bool,
        request_timeout: tuple[int, int] = (CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
    ) -> None:
        self.session = session
        self.output_dir = output_dir
        self.failed_pages_dir = failed_pages_dir
        self.wait_seconds = wait_seconds
        self.use_playwright = use_playwright
        self.playwright_profile_dir = playwright_profile_dir
        self.playwright_browser = playwright_browser
        self.headless = headless
        self.unpaywall_email = unpaywall_email
        self.overwrite = overwrite
        self.request_timeout = request_timeout

    def process_article(self, article: ArticleRecord) -> ManifestRecord:
        ensure_dir(self.output_dir)
        ensure_dir(self.failed_pages_dir)

        manifest = ManifestRecord(
            article_id=article.article_id,
            doi=article.doi,
            doi_link=article.doi_link,
            title=article.title,
            year=article.year,
            output_pdf=display_path(self._pdf_path(article)),
        )

        if self._pdf_path(article).exists() and not self.overwrite:
            manifest.status = "success"
            manifest.source_used = "existing_file"
            manifest.note = "PDF already exists; skipped download."
            manifest.skipped_existing = True
            manifest.finished_at = utc_now_iso()
            return manifest

        if not article.doi:
            manifest.status = "failure"
            manifest.note = "Missing DOI."
            manifest.finished_at = utc_now_iso()
            return manifest

        try:
            result = self._download_with_fallbacks(article, manifest)
            manifest.status = "success"
            manifest.source_used = result["source"]
            manifest.note = result.get("note", "")
        except Exception as exc:
            manifest.status = "failure"
            manifest.note = str(exc)
            if article.doi_link:
                failed_page_path = self._capture_failed_landing_page(article)
                if failed_page_path:
                    manifest.failed_page_path = display_path(failed_page_path)
        finally:
            manifest.finished_at = utc_now_iso()

        return manifest

    def _download_with_fallbacks(self, article: ArticleRecord, manifest: ManifestRecord) -> dict[str, str]:
        candidates = self._get_crossref_candidates(article, manifest)
        if candidates:
            result = self._try_candidate_urls(article, manifest, "crossref", candidates)
            if result:
                return result

        candidates = self._get_openalex_candidates(article, manifest)
        if candidates:
            result = self._try_candidate_urls(article, manifest, "openalex", candidates)
            if result:
                return result

        candidates = self._get_unpaywall_candidates(article, manifest)
        if candidates:
            result = self._try_candidate_urls(article, manifest, "unpaywall", candidates)
            if result:
                return result

        if self.use_playwright:
            result = self._download_via_playwright(article, manifest)
            if result:
                return result

        raise DownloadError("No PDF could be retrieved from OA sources or Playwright fallback.")

    def _pdf_path(self, article: ArticleRecord) -> Path:
        return self.output_dir / f"a{article.article_id}.pdf"

    def _get_crossref_candidates(self, article: ArticleRecord, manifest: ManifestRecord) -> list[str]:
        url = f"https://api.crossref.org/works/{quote(article.doi, safe='')}"
        attempt = AttemptRecord(source="crossref_metadata", url=url)
        try:
            response = self._request_json(url)
            message = response.get("message", {})
            candidates: list[str] = []
            for item in message.get("link", []) or []:
                content_type = sanitize_text(item.get("content-type")).lower()
                intended = sanitize_text(item.get("intended-application")).lower()
                candidate_url = sanitize_text(item.get("URL"))
                if not candidate_url:
                    continue
                if content_type == "application/pdf" or intended == "text-mining":
                    candidates.append(candidate_url)

            attempt.status = "success"
            attempt.note = f"Found {len(candidates)} candidate link(s)."
            manifest.add_candidate_urls(candidates)
            manifest.add_attempt(attempt)
            return self._dedupe(candidates)
        except Exception as exc:
            attempt.status = "failure"
            attempt.note = str(exc)
            manifest.add_attempt(attempt)
            return []

    def _get_openalex_candidates(self, article: ArticleRecord, manifest: ManifestRecord) -> list[str]:
        url = f"https://api.openalex.org/works/https://doi.org/{quote(article.doi, safe='')}"
        attempt = AttemptRecord(source="openalex_metadata", url=url)
        try:
            response = self._request_json(url)
            candidates: list[str] = []

            primary_location = response.get("primary_location") or {}
            pdf_url = sanitize_text(primary_location.get("pdf_url"))
            if pdf_url:
                candidates.append(pdf_url)

            best_oa = response.get("best_oa_location") or {}
            pdf_url = sanitize_text(best_oa.get("pdf_url"))
            if pdf_url:
                candidates.append(pdf_url)

            for location in response.get("locations") or []:
                pdf_url = sanitize_text((location or {}).get("pdf_url"))
                landing_url = sanitize_text((location or {}).get("landing_page_url"))
                if pdf_url:
                    candidates.append(pdf_url)
                if landing_url and landing_url.lower().endswith(".pdf"):
                    candidates.append(landing_url)

            attempt.status = "success"
            attempt.note = f"Found {len(candidates)} candidate link(s)."
            manifest.add_candidate_urls(candidates)
            manifest.add_attempt(attempt)
            return self._dedupe(candidates)
        except Exception as exc:
            attempt.status = "failure"
            attempt.note = str(exc)
            manifest.add_attempt(attempt)
            return []

    def _get_unpaywall_candidates(self, article: ArticleRecord, manifest: ManifestRecord) -> list[str]:
        email = self.unpaywall_email or os.getenv("UNPAYWALL_EMAIL")
        if not email:
            manifest.add_attempt(
                AttemptRecord(
                    source="unpaywall_metadata",
                    status="skipped",
                    note="UNPAYWALL_EMAIL not configured; skipping Unpaywall.",
                )
            )
            return []

        url = f"https://api.unpaywall.org/v2/{quote(article.doi, safe='')}?email={quote(email, safe='@')}"
        attempt = AttemptRecord(source="unpaywall_metadata", url=url)
        try:
            response = self._request_json(url)
            candidates: list[str] = []

            best_oa = response.get("best_oa_location") or {}
            pdf_url = sanitize_text(best_oa.get("url_for_pdf"))
            landing_url = sanitize_text(best_oa.get("url"))
            if pdf_url:
                candidates.append(pdf_url)
            if landing_url and landing_url.lower().endswith(".pdf"):
                candidates.append(landing_url)

            for location in response.get("oa_locations") or []:
                pdf_url = sanitize_text((location or {}).get("url_for_pdf"))
                landing_url = sanitize_text((location or {}).get("url"))
                if pdf_url:
                    candidates.append(pdf_url)
                if landing_url and landing_url.lower().endswith(".pdf"):
                    candidates.append(landing_url)

            attempt.status = "success"
            attempt.note = f"Found {len(candidates)} candidate link(s)."
            manifest.add_candidate_urls(candidates)
            manifest.add_attempt(attempt)
            return self._dedupe(candidates)
        except Exception as exc:
            attempt.status = "failure"
            attempt.note = str(exc)
            manifest.add_attempt(attempt)
            return []

    def _try_candidate_urls(
        self,
        article: ArticleRecord,
        manifest: ManifestRecord,
        source: str,
        candidates: Iterable[str],
    ) -> dict[str, str] | None:
        for candidate in candidates:
            if not candidate:
                continue

            attempt = AttemptRecord(source=source, url=candidate)
            try:
                final_url = self._download_pdf_from_url(candidate, self._pdf_path(article))
                attempt.status = "success"
                attempt.note = "PDF downloaded."
                manifest.add_attempt(attempt)
                return {"source": source, "note": f"Downloaded from {final_url}"}
            except Exception as exc:
                attempt.status = "failure"
                attempt.note = str(exc)
                manifest.add_attempt(attempt)
                continue
            finally:
                if self.wait_seconds > 0:
                    time.sleep(self.wait_seconds)

        return None

    @retry(
        retry=retry_if_exception_type((requests.RequestException, DownloadError)),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _download_pdf_from_url(self, url: str, destination: Path) -> str:
        tmp_path = destination.with_suffix(".tmp")
        ensure_dir(destination.parent)
        if tmp_path.exists():
            tmp_path.unlink()

        with self.session.get(url, stream=True, allow_redirects=True, timeout=self.request_timeout) as response:
            response.raise_for_status()
            first_chunk = b""
            total_bytes = 0
            final_url = response.url

            with tmp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    if not first_chunk:
                        first_chunk = chunk
                        if not is_probably_pdf(response, first_chunk):
                            excerpt = response_text_excerpt(response)
                            raise DownloadError(
                                f"Response is not a PDF. content-type={response.headers.get('content-type', '')!r} excerpt={excerpt!r}"
                            )
                    total_bytes += len(chunk)
                    if total_bytes > MAX_PDF_BYTES:
                        raise DownloadError(f"PDF exceeded size limit of {MAX_PDF_BYTES} bytes.")
                    handle.write(chunk)

        if total_bytes < MIN_PDF_BYTES:
            tmp_path.unlink(missing_ok=True)
            raise DownloadError(f"Downloaded file is too small ({total_bytes} bytes).")

        tmp_path.replace(destination)
        return final_url

    def _capture_failed_landing_page(self, article: ArticleRecord) -> Path | None:
        if not article.doi_link:
            return None

        try:
            response = self.session.get(article.doi_link, allow_redirects=True, timeout=self.request_timeout)
            response.raise_for_status()
            slug = f"a{article.article_id}_{re.sub(r'[^a-zA-Z0-9._-]+', '_', article.doi)[:80]}"
            path = self.failed_pages_dir / f"{slug}.html"
            path.write_text(response.text, encoding="utf-8", errors="ignore")
            return path
        except Exception as exc:
            logging.warning("Failed to save landing page for article %s: %s", article.article_id, exc)
            return None

    def _download_via_playwright(self, article: ArticleRecord, manifest: ManifestRecord) -> dict[str, str] | None:
        attempt = AttemptRecord(source="playwright", url=article.doi_link or f"https://doi.org/{article.doi}")
        try:
            from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            attempt.status = "failure"
            attempt.note = f"Playwright not installed: {exc}"
            manifest.add_attempt(attempt)
            return None

        ensure_dir(self.playwright_profile_dir)

        try:
            with sync_playwright() as playwright:
                browser_launcher = getattr(playwright, self.playwright_browser)
                browser_context = browser_launcher.launch_persistent_context(
                    user_data_dir=str(self.playwright_profile_dir),
                    headless=self.headless,
                    accept_downloads=True,
                )
                page = browser_context.new_page()
                target_url = article.doi_link or f"https://doi.org/{article.doi}"
                page.goto(target_url, wait_until="domcontentloaded", timeout=120_000)
                page.wait_for_timeout(5_000)
                manifest.add_candidate_urls(self._extract_pdf_like_urls_from_page(page))

                download = self._click_pdf_controls_for_download(page)
                if download is not None:
                    tmp_path = Path(download.path())
                    if tmp_path.stat().st_size < MIN_PDF_BYTES:
                        raise DownloadError("Downloaded file via Playwright is unexpectedly small.")
                    ensure_dir(self._pdf_path(article).parent)
                    shutil.copyfile(tmp_path, self._pdf_path(article))
                else:
                    direct_pdf = self._extract_pdf_like_url_from_page(page)
                    if not direct_pdf:
                        raise DownloadError("No obvious PDF/download control found on landing page.")
                    self._download_pdf_with_playwright_cookies(browser_context, direct_pdf, self._pdf_path(article))

                browser_context.close()

            attempt.status = "success"
            attempt.note = "PDF downloaded with persistent-auth browser context."
            manifest.add_attempt(attempt)
            return {"source": "playwright", "note": "Downloaded via Playwright fallback."}
        except (PlaywrightTimeoutError, DownloadError, Exception) as exc:
            attempt.status = "failure"
            attempt.note = str(exc)
            manifest.add_attempt(attempt)
            return None

    def _click_pdf_controls_for_download(self, page: Any) -> Any | None:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        for selector in PLAYWRIGHT_PDF_BUTTON_SELECTORS:
            locator = page.locator(selector).first
            if locator.count() == 0:
                continue
            try:
                with page.expect_download(timeout=10_000) as download_info:
                    locator.click()
                return download_info.value
            except PlaywrightTimeoutError:
                continue
        return None

    def _download_pdf_with_playwright_cookies(self, browser_context: Any, url: str, destination: Path) -> None:
        session = requests.Session()
        session.headers.update(DEFAULT_HEADERS)
        for cookie in browser_context.cookies():
            session.cookies.set(
                cookie["name"],
                cookie["value"],
                domain=cookie.get("domain"),
                path=cookie.get("path", "/"),
            )

        tmp_path = destination.with_suffix(".tmp")
        ensure_dir(destination.parent)
        if tmp_path.exists():
            tmp_path.unlink()

        with session.get(url, stream=True, allow_redirects=True, timeout=self.request_timeout) as response:
            response.raise_for_status()
            first_chunk = b""
            total_bytes = 0
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    if not first_chunk:
                        first_chunk = chunk
                        if not is_probably_pdf(response, first_chunk):
                            raise DownloadError("Playwright-authenticated PDF fetch returned non-PDF content.")
                    total_bytes += len(chunk)
                    if total_bytes > MAX_PDF_BYTES:
                        raise DownloadError(f"PDF exceeded size limit of {MAX_PDF_BYTES} bytes.")
                    handle.write(chunk)

        if total_bytes < MIN_PDF_BYTES:
            tmp_path.unlink(missing_ok=True)
            raise DownloadError(f"Downloaded file is too small ({total_bytes} bytes).")

        tmp_path.replace(destination)

    def _extract_pdf_like_urls_from_page(self, page: Any) -> list[str]:
        hrefs = page.eval_on_selector_all(
            "a[href]",
            "elements => elements.map(el => el.href).filter(Boolean)",
        )
        candidates: list[str] = []
        for href in hrefs:
            parsed = urlparse(href)
            if parsed.scheme not in {"http", "https"}:
                continue
            lower = href.lower()
            if (
                lower.endswith(".pdf")
                or ".pdf?" in lower
                or "article-pdf" in lower
                or "/pdf/" in lower
            ):
                candidates.append(href)
        return self._dedupe(candidates)

    def _extract_pdf_like_url_from_page(self, page: Any) -> str | None:
        candidates = self._extract_pdf_like_urls_from_page(page)
        return candidates[0] if candidates else None

    def _request_json(self, url: str) -> dict[str, Any]:
        response = self.session.get(url, timeout=self.request_timeout)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _dedupe(candidates: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        deduped: list[str] = []
        for candidate in candidates:
            value = sanitize_text(candidate)
            if not value or value in seen:
                continue
            seen.add(value)
            deduped.append(value)
        return deduped


def load_articles(csv_path: Path) -> list[ArticleRecord]:
    articles: list[ArticleRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            article_id_raw = sanitize_text(row.get("article_id"))
            if not article_id_raw:
                continue
            try:
                article_id = int(float(article_id_raw))
            except ValueError:
                logging.warning("Skipping row with invalid article_id=%r", article_id_raw)
                continue

            doi = normalize_doi(row.get("doi", ""))
            doi_link = sanitize_text(row.get("doi_link", ""))
            if not doi_link and doi:
                doi_link = f"https://doi.org/{doi}"

            articles.append(
                ArticleRecord(
                    article_id=article_id,
                    doi=doi,
                    doi_link=doi_link,
                    title=sanitize_text(row.get("title", "")),
                    year=sanitize_text(row.get("year", "")),
                    raw_row=row,
                )
            )
    return articles


def filter_articles(
    articles: list[ArticleRecord],
    article_ids: set[int] | None,
    start_id: int | None,
    limit: int | None,
) -> list[ArticleRecord]:
    filtered = articles
    if article_ids:
        filtered = [article for article in filtered if article.article_id in article_ids]
    if start_id is not None:
        filtered = [article for article in filtered if article.article_id >= start_id]
    if limit is not None:
        filtered = filtered[:limit]
    return filtered


def write_manifest(
    manifest_path: Path,
    input_csv: Path,
    records: list[ManifestRecord],
    started_at: str,
    finished_at: str,
) -> None:
    ensure_dir(manifest_path.parent)
    payload = {
        "generated_at": finished_at,
        "started_at": started_at,
        "finished_at": finished_at,
        "input_csv": display_path(input_csv),
        "summary": {
            "total": len(records),
            "success": sum(record.status == "success" for record in records),
            "failure": sum(record.status == "failure" for record in records),
            "skipped_existing": sum(record.skipped_existing for record in records),
        },
        "records": [asdict(record) for record in records],
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def build_link_export_records_from_manifest(records: list[ManifestRecord]) -> list[LinkExportRecord]:
    export_records: list[LinkExportRecord] = []
    for record in records:
        if record.status == "success":
            continue

        notes: list[str] = []
        if record.note:
            notes.append(record.note)
        if record.failed_page_path:
            notes.append(f"Failed landing page: {record.failed_page_path}")
        for attempt in record.attempts:
            if attempt["status"] in {"failure", "skipped"} and attempt["note"]:
                notes.append(f'{attempt["source"]}: {attempt["note"]}')

        export_records.append(
            LinkExportRecord(
                article_id=record.article_id,
                doi=record.doi,
                doi_link=record.doi_link,
                title=record.title,
                year=record.year,
                existing_pdf="",
                candidate_urls=record.candidate_urls,
                notes=notes,
            )
        )

    return export_records


def build_link_export_records(downloader: PdfDownloader, articles: list[ArticleRecord]) -> list[LinkExportRecord]:
    records: list[LinkExportRecord] = []
    for article in articles:
        if downloader._pdf_path(article).exists():
            continue

        manifest = ManifestRecord(
            article_id=article.article_id,
            doi=article.doi,
            doi_link=article.doi_link,
            title=article.title,
            year=article.year,
            output_pdf=display_path(downloader._pdf_path(article)),
        )

        candidate_urls: list[str] = []
        notes: list[str] = []

        if not article.doi:
            notes.append("Missing DOI.")
        else:
            candidate_urls.extend(downloader._get_crossref_candidates(article, manifest))
            candidate_urls.extend(downloader._get_openalex_candidates(article, manifest))
            candidate_urls.extend(downloader._get_unpaywall_candidates(article, manifest))

        deduped_urls = downloader._dedupe(candidate_urls)
        for attempt in manifest.attempts:
            if attempt["status"] in {"failure", "skipped"} and attempt["note"]:
                notes.append(f'{attempt["source"]}: {attempt["note"]}')

        records.append(
            LinkExportRecord(
                article_id=article.article_id,
                doi=article.doi,
                doi_link=article.doi_link,
                title=article.title,
                year=article.year,
                existing_pdf="",
                candidate_urls=deduped_urls,
                notes=notes,
            )
        )

    return records


def write_links_html(html_path: Path, input_csv: Path, records: list[LinkExportRecord]) -> None:
    ensure_dir(html_path.parent)
    generated_at = utc_now_iso()
    rows: list[str] = []

    for record in records:
        links_html = "<br/>".join(
            (
                f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer" '
                f'download="a{record.article_id}.pdf">{html.escape(url)}</a>'
            )
            for url in record.candidate_urls
        ) or "<em>No candidate PDF URLs found</em>"

        notes_html = "<br/>".join(html.escape(note) for note in record.notes) or ""
        existing_pdf_html = (
            f'<code>{html.escape(record.existing_pdf)}</code>'
            if record.existing_pdf
            else ""
        )
        doi_html = html.escape(record.doi)
        doi_link_html = html.escape(record.doi_link)
        title_html = html.escape(record.title)
        year_html = html.escape(record.year)

        rows.append(
            "<tr>"
            f"<td>a{record.article_id}</td>"
            f'<td><a href="{doi_link_html}" target="_blank" rel="noopener noreferrer">{doi_html}</a></td>'
            f"<td>{title_html}</td>"
            f"<td>{year_html}</td>"
            f"<td>{links_html}</td>"
            f"<td>{existing_pdf_html}</td>"
            f"<td>{notes_html}</td>"
            "</tr>"
        )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>PDF Link Export</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      margin: 24px;
      line-height: 1.4;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      table-layout: fixed;
    }}
    th, td {{
      border: 1px solid #ccc;
      padding: 8px;
      vertical-align: top;
      word-break: break-word;
    }}
    th {{
      background: #f3f3f3;
      position: sticky;
      top: 0;
    }}
    code {{
      font-size: 0.9em;
    }}
  </style>
</head>
<body>
  <h1>PDF Link Export</h1>
  <p>Generated: {html.escape(generated_at)}</p>
  <p>Input CSV: <code>{html.escape(display_path(input_csv))}</code></p>
  <p>Rows: {len(records)}</p>
  <p>Links include a best-effort <code>download=&quot;a&lt;article_id&gt;.pdf&quot;</code> hint, but many publisher links are cross-origin and browsers may ignore the requested filename or open a verification page instead of downloading directly.</p>
  <table>
    <thead>
      <tr>
        <th>Article ID</th>
        <th>DOI</th>
        <th>Title</th>
        <th>Year</th>
        <th>Candidate PDF URLs</th>
        <th>Existing PDF</th>
        <th>Notes</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    html_path.write_text(document, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--links-html", type=Path, default=DEFAULT_LINKS_HTML_PATH)
    parser.add_argument("--failed-pages-dir", type=Path, default=DEFAULT_FAILED_PAGES_DIR)
    parser.add_argument("--playwright-browser", default="chromium", choices=["chromium", "firefox", "webkit"])
    parser.add_argument(
        "--playwright-profile-dir",
        type=Path,
        help="Persistent Playwright profile dir. Defaults to 02_GettingPDFs/.playwright-profile/<browser>.",
    )
    parser.add_argument("--unpaywall-email", default=os.getenv("UNPAYWALL_EMAIL"))
    parser.add_argument("--article-ids", nargs="*", type=int, help="Only process these article IDs.")
    parser.add_argument("--start-id", type=int, help="Process rows with article_id >= this value.")
    parser.add_argument("--limit", type=int, help="Maximum number of articles to process.")
    parser.add_argument("--wait-seconds", type=float, default=1.0, help="Delay between candidate downloads.")
    parser.add_argument("--overwrite", action="store_true", help="Redownload PDFs even if they already exist.")
    parser.add_argument("--disable-playwright", action="store_true", help="Disable browser fallback.")
    parser.add_argument("--headful", action="store_true", help="Run Playwright with a visible browser window.")
    parser.add_argument(
        "--login-only",
        action="store_true",
        help="Open the persistent Playwright browser profile for manual sign-in, then exit.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def build_session() -> Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def resolve_playwright_profile_dir(args: argparse.Namespace) -> Path:
    if args.playwright_profile_dir is not None:
        return args.playwright_profile_dir
    return DEFAULT_PROFILE_BASE_DIR / args.playwright_browser


def run_login_only(playwright_browser: str, profile_dir: Path, headless: bool) -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        logging.error("Playwright not installed: %s", exc)
        return 1

    if headless:
        logging.error("--login-only requires a visible browser. Re-run with --headful.")
        return 1

    ensure_dir(profile_dir)
    logging.info(
        "Opening Playwright %s profile at %s. Sign in to any portals you need, then close the browser window.",
        playwright_browser,
        profile_dir,
    )

    with sync_playwright() as playwright:
        browser_launcher = getattr(playwright, playwright_browser)
        browser_context = browser_launcher.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            accept_downloads=True,
        )
        page = browser_context.new_page()
        page.goto("https://www.google.com", wait_until="domcontentloaded", timeout=120_000)
        logging.info("Login session is ready. Close the browser window when you're done.")
        browser_context.wait_for_event("close", timeout=0)

    logging.info("Browser closed. Persistent login state was saved to %s", profile_dir)
    return 0


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    playwright_profile_dir = resolve_playwright_profile_dir(args)

    if args.login_only:
        return run_login_only(
            playwright_browser=args.playwright_browser,
            profile_dir=playwright_profile_dir,
            headless=not args.headful,
        )

    started_at = utc_now_iso()
    session = build_session()

    if not args.input_csv.exists():
        logging.error("Input CSV not found: %s", args.input_csv)
        return 1

    articles = load_articles(args.input_csv)
    selected = filter_articles(
        articles,
        article_ids=set(args.article_ids) if args.article_ids else None,
        start_id=args.start_id,
        limit=args.limit,
    )
    logging.info("Loaded %s article rows, selected %s for processing.", len(articles), len(selected))

    downloader = PdfDownloader(
        session=session,
        output_dir=args.output_dir,
        failed_pages_dir=args.failed_pages_dir,
        wait_seconds=args.wait_seconds,
        use_playwright=not args.disable_playwright,
        playwright_profile_dir=playwright_profile_dir,
        playwright_browser=args.playwright_browser,
        headless=not args.headful,
        unpaywall_email=args.unpaywall_email,
        overwrite=args.overwrite,
    )

    manifest_records: list[ManifestRecord] = []
    for index, article in enumerate(selected, start=1):
        logging.info(
            "[%s/%s] article_id=%s doi=%s title=%s",
            index,
            len(selected),
            article.article_id,
            article.doi,
            article.title,
        )
        record = downloader.process_article(article)
        manifest_records.append(record)
        logging.info(
            "Result article_id=%s status=%s source=%s note=%s",
            article.article_id,
            record.status,
            record.source_used,
            record.note,
        )

    finished_at = utc_now_iso()
    write_manifest(args.manifest, args.input_csv, manifest_records, started_at, finished_at)
    logging.info("Wrote manifest to %s", args.manifest)
    link_export_records = build_link_export_records_from_manifest(manifest_records)
    write_links_html(args.links_html, args.input_csv, link_export_records)
    logging.info("Wrote manual PDF link export to %s", args.links_html)

    return 0 if all(record.status == "success" for record in manifest_records) else 2


if __name__ == "__main__":
    sys.exit(main())
