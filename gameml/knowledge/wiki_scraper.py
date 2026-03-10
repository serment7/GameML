"""Game wiki scraper for knowledge base construction."""

import os
import time
import hashlib
import logging
from typing import List
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class WikiScraper:
    """Scrapes game wiki pages and stores clean text."""

    def __init__(self, profile_name: str, base_dir: str = "data"):
        self.profile_name = profile_name
        self.wiki_dir = os.path.join(base_dir, profile_name, "wiki")
        os.makedirs(self.wiki_dir, exist_ok=True)
        self._visited = set()
        self._rate_limit = 1.0  # seconds between requests

    def scrape_page(self, url: str) -> tuple:
        """Scrape a single wiki page and return (clean_text, soup_or_None).

        Returns soup only when a network fetch was made (for link extraction).
        Cached pages return None for soup.
        """
        # Check cache first
        url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
        cache_path = os.path.join(self.wiki_dir, f"{url_hash}.txt")
        if os.path.exists(cache_path):
            logger.debug(f"Wiki cache hit: {url}")
            self._visited.add(url)
            with open(cache_path, "r", encoding="utf-8") as f:
                return f.read(), None

        try:
            resp = requests.get(url, timeout=10, headers={
                "User-Agent": "GameML-Agent/0.1 (Research)"
            })
            resp.raise_for_status()
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {e}")
            return "", None

        soup = BeautifulSoup(resp.text, "html.parser")
        raw_soup = BeautifulSoup(resp.text, "html.parser")  # Keep for link extraction

        # Remove script, style, nav elements
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        # Extract main content
        content = soup.find("main") or soup.find("article") or soup.find("body")
        if content is None:
            return "", raw_soup

        text = content.get_text(separator="\n", strip=True)

        # Cache to file
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(f"URL: {url}\n\n{text}")

        self._visited.add(url)
        return text, raw_soup

    def scrape_wiki(self, start_url: str, max_pages: int = 100) -> List[str]:
        """Crawl wiki pages starting from a URL."""
        to_visit = [start_url]
        texts = []
        domain = urlparse(start_url).netloc

        while to_visit and len(texts) < max_pages:
            url = to_visit.pop(0)
            if url in self._visited:
                continue

            text, soup = self.scrape_page(url)
            if text:
                texts.append(text)

            # Find links on the same domain (only if we fetched from network)
            if soup:
                for link in soup.find_all("a", href=True):
                    href = urljoin(url, link["href"])
                    if urlparse(href).netloc == domain and href not in self._visited:
                        to_visit.append(href)
                # Rate limit only for network requests
                time.sleep(self._rate_limit)

        logger.info(f"Scraped {len(texts)} wiki pages for {self.profile_name}")
        return texts

    def load_cached(self) -> List[str]:
        """Load all cached wiki texts."""
        texts = []
        if not os.path.exists(self.wiki_dir):
            return texts
        for fname in os.listdir(self.wiki_dir):
            if fname.endswith(".txt"):
                path = os.path.join(self.wiki_dir, fname)
                with open(path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
        return texts
