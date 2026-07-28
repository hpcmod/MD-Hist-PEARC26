Goal: automate retrieval of article PDFs from DOI list.

Planned pipeline:
1. Normalize DOI.
2. Try legal OA sources first:
   - Crossref metadata / deposited links
   - OpenAlex OA locations
   - Unpaywall
3. If no PDF found, fall back to browser automation with Playwright:
   - use persistent browser profile
   - authenticate with university SSO once
   - optionally route through VPN or EZproxy
   - open DOI landing page
   - click PDF/download button
   - save PDF
4. Keep logs/manifest of DOI, source used, success/failure, notes.
5. Save failed landing pages for manual review.

Tech stack:
- Python
- requests
- playwright
- pandas
- tenacity

Important notes:
- GPU not needed
- best access path is campus network, VPN, or EZproxy
- DOI usually resolves to landing page, not direct PDF

Usage:

```bash
uv pip install requests tenacity playwright
playwright install chromium
playwright install firefox

# First authenticated run if browser fallback is needed:
python 02_GettingPDFs/download_pdfs.py --headful

# Open a persistent Playwright browser just to log in, then close it:
python 02_GettingPDFs/download_pdfs.py --login-only --headful --playwright-browser firefox

# Retry a hard case with Firefox instead of Chromium:
python 02_GettingPDFs/download_pdfs.py --article-ids 243 --headful --playwright-browser firefox

# OA-only dry run for a small slice:
python 02_GettingPDFs/download_pdfs.py --limit 10 --disable-playwright
```

Outputs:
- PDFs are saved to `data/article_pdfs/a<article_id>.pdf`
- manifest is written to `02_GettingPDFs/manifest.json`
- manual link export is written to `02_GettingPDFs/pdf_link_export.html` at the end of every run
- failed landing pages are saved to `02_GettingPDFs/failed_pages/`

Notes:
- Set `UNPAYWALL_EMAIL` to enable Unpaywall lookup.
- The Playwright fallback reuses a persistent browser profile in `02_GettingPDFs/.playwright-profile/<browser>`, so you only need to complete institutional login once per browser.
