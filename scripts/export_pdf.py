"""Export index.html to an IEEE two-column A4 PDF with headless Chromium (owner: Sygne).

    pip install playwright && python -m playwright install chromium
    python scripts/export_pdf.py                 # -> FreshSense_Final_Blog.pdf
    python scripts/export_pdf.py --png           # also writes page PNGs to /tmp for a visual check

Equivalent manual route: open index.html in Chrome -> Ctrl/Cmd+P -> Destination "Save as PDF",
Paper size A4, Margins "Default", Scale 100, tick "Background graphics".
"""
import argparse
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


async def main(out: Path, png: bool):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.goto((ROOT / "index.html").as_uri(), wait_until="networkidle")
        await page.emulate_media(media="print")
        await page.pdf(path=str(out), prefer_css_page_size=True, print_background=True)
        await browser.close()
    try:
        from pypdf import PdfReader
        n = len(PdfReader(str(out)).pages)
        print(f"{out.name}: {n} pages", "(OK, >= 4)" if n >= 4 else "(WARNING: fewer than 4 pages!)")
    except ImportError:
        print(f"Saved {out} (pip install pypdf to get the page count)")
    if png:
        import subprocess
        subprocess.run(["pdftoppm", "-r", "70", "-png", str(out), "/tmp/blog_page"], check=False)
        print("page images: /tmp/blog_page-*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "FreshSense_Final_Blog.pdf"))
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    asyncio.run(main(Path(a.out), a.png))
