"""RAG (Retrieval-Augmented Generation) engine for game knowledge."""

import os
import logging
from typing import List, Optional, Callable

from gameml.knowledge.embedder import TextEmbedder
from gameml.knowledge.vector_store import VectorStore
from gameml.knowledge.wiki_scraper import WikiScraper
from gameml.knowledge.youtube import YouTubeKnowledge

logger = logging.getLogger(__name__)

# progress_callback signature: (stage: str, detail: str, progress: float)
ProgressCallback = Optional[Callable[[str, str, float], None]]


class RAGEngine:
    """Retrieves relevant game knowledge for the strategic planner.

    Combines wiki pages and YouTube keyframe analysis into a single
    searchable vector store.
    """

    def __init__(
        self,
        profile_name: str,
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ):
        self.profile_name = profile_name
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.embedder = TextEmbedder(embedding_model)
        self.store = VectorStore()
        self._store_path = os.path.join("data", profile_name, "faiss", "index")

    # --- Knowledge base building -------------------------------------------

    def build_knowledge_base(
        self,
        wiki_urls: Optional[List[str]] = None,
        youtube_urls: Optional[List[str]] = None,
        max_wiki_pages: int = 100,
        progress_callback: ProgressCallback = None,
    ):
        """Build the vector store from wiki + YouTube content.

        Args:
            wiki_urls: List of wiki page URLs to scrape.
            youtube_urls: List of YouTube video URLs to analyze.
            max_wiki_pages: Max pages to crawl per wiki URL.
            progress_callback: Optional callable(stage, detail, progress).
        """
        all_chunks = []
        errors = []

        # Calculate weight for progress (wiki vs youtube vs embedding)
        has_wiki = bool(wiki_urls)
        has_yt = bool(youtube_urls)
        wiki_weight = 0.3 if has_wiki else 0.0
        yt_weight = 0.6 if has_yt else 0.0
        embed_weight = 0.1
        # Normalize
        total_weight = wiki_weight + yt_weight + embed_weight
        if total_weight > 0:
            wiki_weight /= total_weight
            yt_weight /= total_weight
            embed_weight /= total_weight

        # --- Wiki knowledge ---
        if wiki_urls:
            scraper = WikiScraper(self.profile_name)
            for i, url in enumerate(wiki_urls):
                wiki_progress = wiki_weight * i / len(wiki_urls)
                if progress_callback:
                    progress_callback(
                        "wiki",
                        f"Scraping wiki [{i+1}/{len(wiki_urls)}]: {url}",
                        wiki_progress,
                    )
                logger.info(f"Scraping wiki [{i+1}/{len(wiki_urls)}]: {url}")
                try:
                    texts = scraper.scrape_wiki(url, max_wiki_pages)
                    for text in texts:
                        chunks = TextEmbedder.chunk_text(
                            text, self.chunk_size, self.chunk_overlap
                        )
                        all_chunks.extend(chunks)
                except Exception as e:
                    msg = f"Wiki scrape failed for {url}: {e}"
                    logger.error(msg)
                    errors.append(msg)

        # Load cached wiki texts only if no wiki URLs were provided
        # (avoids duplicating chunks already scraped above)
        if not wiki_urls:
            scraper = WikiScraper(self.profile_name)
            for text in scraper.load_cached():
                all_chunks.extend(
                    TextEmbedder.chunk_text(text, self.chunk_size, self.chunk_overlap)
                )

        wiki_chunks = len(all_chunks)

        # --- YouTube knowledge ---
        if youtube_urls:
            yt = YouTubeKnowledge(profile_name=self.profile_name)
            base_progress = wiki_weight

            for i, url in enumerate(youtube_urls):
                video_base = base_progress + yt_weight * i / len(youtube_urls)
                video_span = yt_weight / len(youtube_urls)

                def yt_progress(stage, detail, p, _base=video_base, _span=video_span):
                    if progress_callback:
                        progress_callback(stage, detail, _base + _span * p)

                logger.info(f"Processing YouTube [{i+1}/{len(youtube_urls)}]: {url}")
                try:
                    descriptions = yt.process_video(url, progress_cb=yt_progress)
                    all_chunks.extend(descriptions)
                    if not descriptions:
                        errors.append(f"YouTube returned 0 descriptions: {url}")
                except Exception as e:
                    msg = f"YouTube processing failed for {url}: {e}"
                    logger.error(msg)
                    errors.append(msg)
                    if progress_callback:
                        progress_callback("youtube_error", msg, video_base + video_span)

        # Load cached YouTube descriptions only if no URLs were provided
        if not youtube_urls:
            yt_cached = YouTubeKnowledge(profile_name=self.profile_name)
            all_chunks.extend(yt_cached.get_cached_descriptions())

        yt_chunks = len(all_chunks) - wiki_chunks

        # --- Deduplicate ---
        seen = set()
        unique_chunks = []
        for c in all_chunks:
            key = c.strip()[:200]
            if key not in seen:
                seen.add(key)
                unique_chunks.append(c)

        if not unique_chunks:
            msg = "No content found to build knowledge base"
            logger.warning(msg)
            if errors:
                msg += f"\nErrors: {'; '.join(errors)}"
            if progress_callback:
                progress_callback("error", msg, 0.0)
            return 0

        # --- Embed and store ---
        embed_base = wiki_weight + yt_weight
        if progress_callback:
            progress_callback(
                "embedding",
                f"Embedding {len(unique_chunks)} chunks...",
                embed_base,
            )

        logger.info(f"Embedding {len(unique_chunks)} chunks...")
        embeddings = self.embedder.embed(unique_chunks)
        self.store = VectorStore()  # Fresh store
        self.store.add(unique_chunks, embeddings)

        # Save
        os.makedirs(os.path.dirname(self._store_path), exist_ok=True)
        self.store.save(self._store_path)

        summary = f"Done: {len(unique_chunks)} chunks (wiki: {wiki_chunks}, youtube: {yt_chunks})"
        if errors:
            summary += f" | {len(errors)} error(s)"
        if progress_callback:
            progress_callback("done", summary, 1.0)

        logger.info(f"Knowledge base built: {len(unique_chunks)} chunks saved")
        return len(unique_chunks)

    def add_wiki_urls(self, urls: List[str], max_pages: int = 100):
        """Add more wiki URLs to an existing knowledge base."""
        scraper = WikiScraper(self.profile_name)
        new_chunks = []
        for url in urls:
            try:
                texts = scraper.scrape_wiki(url, max_pages)
                for text in texts:
                    new_chunks.extend(
                        TextEmbedder.chunk_text(text, self.chunk_size, self.chunk_overlap)
                    )
            except Exception as e:
                logger.error(f"Wiki scrape failed for {url}: {e}")

        if new_chunks:
            embeddings = self.embedder.embed(new_chunks)
            self.store.add(new_chunks, embeddings)
            self.store.save(self._store_path)
            logger.info(f"Added {len(new_chunks)} wiki chunks to knowledge base")
        return len(new_chunks)

    def add_youtube_urls(self, urls: List[str]):
        """Add more YouTube videos to an existing knowledge base."""
        yt = YouTubeKnowledge(profile_name=self.profile_name)
        new_chunks = yt.process_videos(urls)

        if new_chunks:
            embeddings = self.embedder.embed(new_chunks)
            self.store.add(new_chunks, embeddings)
            self.store.save(self._store_path)
            logger.info(f"Added {len(new_chunks)} YouTube chunks to knowledge base")
        return len(new_chunks)

    # --- Loading and retrieval ---------------------------------------------

    def load(self):
        """Load existing knowledge base from disk."""
        if os.path.exists(self._store_path + ".faiss"):
            self.store.load(self._store_path)
            return True
        return False

    def retrieve(self, query: str) -> List[str]:
        """Retrieve relevant knowledge passages for a query."""
        if self.store.size == 0:
            return []

        query_emb = self.embedder.embed_single(query)
        results = self.store.search(query_emb, self.top_k)

        passages = [text for text, score in results]
        logger.debug(f"RAG retrieved {len(passages)} passages for query: {query[:80]}...")
        return passages

    def get_context_string(self, query: str) -> str:
        """Get formatted context string for LLM prompt."""
        passages = self.retrieve(query)
        if not passages:
            return "No relevant knowledge found."

        context = "=== Game Knowledge ===\n"
        for i, p in enumerate(passages, 1):
            context += f"\n[{i}] {p}\n"
        return context
