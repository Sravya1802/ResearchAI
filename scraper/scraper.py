"""
Publication scraping pipeline.

Combines a BeautifulSoup fast path for static HTML with a Selenium fallback
for JavaScript-heavy faculty pages. Extracts paper metadata (title, abstract,
authors, year) into a typed dataclass.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

logger = logging.getLogger(__name__)

YEAR_RE = re.compile(r"(?:19|20)\d{2}")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class Paper:
    """Structured representation of a scraped publication."""

    title: str
    abstract: str = ""
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    url: Optional[str] = None
    source: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialize the paper to a JSON-safe dictionary."""
        return asdict(self)


class PublicationScraper:
    """Scrape professor publication pages and extract paper metadata."""

    DEFAULT_HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_0) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        )
    }

    def __init__(
        self,
        request_timeout: int = 20,
        selenium_wait: int = 12,
        headless: bool = True,
    ) -> None:
        self.request_timeout = request_timeout
        self.selenium_wait = selenium_wait
        self.headless = headless
        self.session = requests.Session()
        self.session.headers.update(self.DEFAULT_HEADERS)

    def scrape(self, url: str, use_selenium: bool = False) -> List[Paper]:
        """Scrape a publication page (listing or single arXiv abstract)."""
        html = self._fetch_selenium(url) if use_selenium else self._fetch_static(url)
        if not html:
            return []

        if self._looks_like_arxiv_abstract(url):
            paper = self._parse_arxiv_abstract(html, url)
            papers = [paper] if paper else []
        else:
            papers = self._parse_listing(html, base_url=url)
        logger.info("Scraped %d papers from %s", len(papers), url)
        return papers

    @staticmethod
    def _looks_like_arxiv_abstract(url: str) -> bool:
        host = urlparse(url).netloc.lower()
        path = urlparse(url).path
        return "arxiv.org" in host and ("/abs/" in path or "/pdf/" in path)

    def _parse_arxiv_abstract(self, html: str, url: str) -> Optional[Paper]:
        """Extract a single Paper from an arxiv.org abstract page."""
        soup = BeautifulSoup(html, "html.parser")

        title_el = soup.find("h1", class_="title")
        title = ""
        if title_el:
            title = title_el.get_text(" ", strip=True)
            if title.lower().startswith("title:"):
                title = title[len("title:"):].strip()

        abstract = ""
        abstract_el = soup.find("blockquote", class_="abstract")
        if abstract_el:
            abstract = abstract_el.get_text(" ", strip=True)
            if abstract.lower().startswith("abstract:"):
                abstract = abstract[len("abstract:"):].strip()

        authors: List[str] = []
        authors_el = soup.find("div", class_="authors")
        if authors_el:
            for link in authors_el.find_all("a"):
                name = link.get_text(strip=True)
                if name:
                    authors.append(name)

        year: Optional[int] = None
        dateline = soup.find("div", class_="dateline") or soup.find("div", class_="submission-history")
        if dateline:
            match = YEAR_RE.search(dateline.get_text(" ", strip=True))
            if match:
                year = int(match.group())

        if not title and not abstract:
            return None

        return Paper(
            title=title or "Untitled arXiv submission",
            abstract=abstract,
            authors=authors[:10],
            year=year,
            url=url,
            source=urlparse(url).netloc,
        )

    def scrape_many(
        self, urls: Iterable[str], use_selenium: bool = False
    ) -> List[Paper]:
        """Scrape multiple URLs sequentially and aggregate results."""
        results: List[Paper] = []
        for url in urls:
            try:
                results.extend(self.scrape(url, use_selenium=use_selenium))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to scrape %s: %s", url, exc)
        return results

    def save(self, papers: List[Paper], out_path: str | Path) -> Path:
        """Persist papers to a JSON file and return the resolved path."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump([p.to_dict() for p in papers], fh, indent=2, ensure_ascii=False)
        return path

    def _fetch_static(self, url: str) -> str:
        response = self.session.get(url, timeout=self.request_timeout)
        response.raise_for_status()
        return response.text

    def _fetch_selenium(self, url: str) -> str:
        options = Options()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--disable-gpu")
        options.add_argument("--no-sandbox")
        options.add_argument("--window-size=1280,1800")

        driver = None
        try:
            driver = webdriver.Chrome(options=options)
            driver.get(url)
            WebDriverWait(driver, self.selenium_wait).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            time.sleep(1.0)
            return driver.page_source
        except (TimeoutException, WebDriverException) as exc:
            logger.warning("Selenium fetch failed for %s: %s", url, exc)
            return ""
        finally:
            if driver is not None:
                driver.quit()

    def _parse_listing(self, html: str, base_url: str) -> List[Paper]:
        soup = BeautifulSoup(html, "html.parser")
        source = urlparse(base_url).netloc

        blocks = self._find_candidate_blocks(soup)
        papers: List[Paper] = []
        for block in blocks:
            paper = self._extract_paper(block, base_url=base_url, source=source)
            if paper and paper.title:
                papers.append(paper)
        return self._deduplicate(papers)

    def _find_candidate_blocks(self, soup: BeautifulSoup) -> List[Tag]:
        """Locate the per-publication blocks within the page."""
        selectors = [
            "div.publication",
            "li.publication",
            "div.pub",
            "article.publication",
            "div.csl-entry",
            "li.csl-entry",
            "div.bib",
            "li.bib-entry",
        ]
        for selector in selectors:
            found = soup.select(selector)
            if found:
                return list(found)

        fallback: List[Tag] = []
        for tag_name in ("li", "p", "div"):
            for tag in soup.find_all(tag_name):
                text = tag.get_text(" ", strip=True)
                if not (80 < len(text) < 1500 and YEAR_RE.search(text)):
                    continue
                # Skip elements that are mostly other publication blocks (avoid double-counting)
                if any(child.name in ("li", "div", "article") for child in tag.find_all(recursive=False)):
                    continue
                fallback.append(tag)
        return fallback

    def _extract_paper(
        self,
        block: Tag,
        base_url: str,
        source: Optional[str],
    ) -> Optional[Paper]:
        text = WHITESPACE_RE.sub(" ", block.get_text(" ", strip=True))
        if not text:
            return None

        title = self._extract_title(block, text)
        if not title:
            return None

        return Paper(
            title=title,
            abstract=self._extract_abstract(block),
            authors=self._extract_authors(text, title),
            year=self._extract_year(text),
            url=self._extract_link(block, base_url),
            source=source,
        )

    @staticmethod
    def _extract_title(block: Tag, text: str) -> str:
        for tag in ("strong", "b", "h2", "h3", "h4", "a"):
            element = block.find(tag)
            if element and element.get_text(strip=True):
                return element.get_text(" ", strip=True)
        first = text.split(".")[0].strip()
        return first[:300]

    @staticmethod
    def _extract_abstract(block: Tag) -> str:
        for selector in ("p.abstract", "div.abstract", "span.abstract"):
            element = block.select_one(selector)
            if element:
                return WHITESPACE_RE.sub(" ", element.get_text(" ", strip=True))
        return ""

    @staticmethod
    def _extract_authors(text: str, title: str) -> List[str]:
        residue = text.replace(title, "", 1).strip(" .,-:;")
        head = re.split(r"[\.\(]", residue, maxsplit=1)[0]
        authors = [a.strip() for a in re.split(r",|;|\band\b", head) if a.strip()]
        return [a for a in authors if 2 < len(a) < 80][:10]

    @staticmethod
    def _extract_year(text: str) -> Optional[int]:
        match = YEAR_RE.search(text)
        return int(match.group()) if match else None

    @staticmethod
    def _extract_link(block: Tag, base_url: str) -> Optional[str]:
        anchor = block.find("a", href=True)
        if not anchor:
            return None
        return urljoin(base_url, anchor["href"])

    @staticmethod
    def _deduplicate(papers: List[Paper]) -> List[Paper]:
        seen: set[str] = set()
        unique: List[Paper] = []
        for paper in papers:
            key = paper.title.lower().strip()
            if key in seen:
                continue
            seen.add(key)
            unique.append(paper)
        return unique


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import argparse

    parser = argparse.ArgumentParser(description="Scrape a publication page.")
    parser.add_argument("url", help="Publication listing URL")
    parser.add_argument("--selenium", action="store_true", help="Use Selenium")
    parser.add_argument("--out", default="data/papers.json", help="Output JSON path")
    args = parser.parse_args()

    scraper = PublicationScraper()
    papers = scraper.scrape(args.url, use_selenium=args.selenium)
    out = scraper.save(papers, args.out)
    print(f"Saved {len(papers)} papers to {out}")
