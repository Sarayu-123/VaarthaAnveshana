"""Lightweight external evidence retrieval via Google News RSS and Wikipedia."""

from concurrent.futures import ThreadPoolExecutor
import html
import json
import re
from typing import Dict, List, Tuple
from urllib.parse import quote, quote_plus
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

USER_AGENT = "VaarthaAnveshana/1.0 (https://github.com/Sarayu-123/VaarthaAnveshana)"
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+")
PUNCT_RE = re.compile(r"[^\w\s\u0900-\u0D7F]", re.UNICODE)
WS_RE = re.compile(r"\s+")

ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "they", "this", "to", "was", "were", "will", "with",
}

SUPPORTED_WIKI_LANGS = {"en", "hi", "te", "mr", "gu", "ta", "kn", "ml", "bn", "pa", "or"}


def build_search_query(text: str, lang: str = "en", max_terms: int = 6) -> str:
    """Extract concise query terms from submitted news text."""
    cleaned = URL_RE.sub(" ", text or "")
    cleaned = PUNCT_RE.sub(" ", cleaned)
    cleaned = WS_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    words = cleaned.split()
    if lang == "en":
        filtered = [w for w in words if w.lower() not in ENGLISH_STOPWORDS and len(w) > 1]
        if len(filtered) >= 3:
            words = filtered
    return " ".join(words[:max_terms])


def _fetch_google_news(query: str, lang: str, limit: int = 3, timeout: float = 2.5) -> List[Dict[str, str]]:
    """Query Google News RSS search for related news coverage."""
    hl = lang if lang in SUPPORTED_WIKI_LANGS else "en"
    ceid_lang = hl if hl in {"en", "hi", "te", "ta", "ml", "mr", "bn", "gu", "pa"} else "en"
    url = (
        f"https://news.google.com/rss/search?q={quote_plus(query)}"
        f"&hl={hl}-IN&gl=IN&ceid=IN:{ceid_lang}"
    )
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, str]] = []
    for item in root.findall("./channel/item")[:limit]:
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None and source_el.text else "Google News"

        # Google News titles commonly append " - Publisher"
        title = raw_title
        if source_name and raw_title.endswith(f" - {source_name}"):
            title = raw_title[: -len(f" - {source_name}")].strip()

        if title and link:
            items.append(
                {
                    "title": title,
                    "source": source_name,
                    "url": link,
                    "published_at": pub_date,
                    "snippet": "",
                    "kind": "news",
                }
            )
    return items


def _fetch_wikipedia(query: str, lang: str, limit: int = 2, timeout: float = 2.5) -> List[Dict[str, str]]:
    """Query Wikipedia search API for background factual context."""
    wiki_lang = lang if lang in SUPPORTED_WIKI_LANGS else "en"
    url = (
        f"https://{wiki_lang}.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote_plus(query)}&utf8=&format=json&srlimit={limit}"
    )
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = data.get("query", {}).get("search", [])
    items: List[Dict[str, str]] = []
    for entry in results[:limit]:
        title = (entry.get("title") or "").strip()
        raw_snippet = entry.get("snippet") or ""
        snippet = html.unescape(HTML_TAG_RE.sub("", raw_snippet)).strip()
        if title:
            items.append(
                {
                    "title": title,
                    "source": f"Wikipedia ({wiki_lang})",
                    "url": f"https://{wiki_lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                    "published_at": "",
                    "snippet": snippet,
                    "kind": "encyclopedia",
                }
            )
    return items


def retrieve_evidence(text: str, lang: str = "en", max_results: int = 4) -> Tuple[List[Dict[str, str]], str]:
    """Retrieve related news and Wikipedia context with graceful fallback."""
    query = build_search_query(text, lang=lang)
    if len(query) < 3:
        return [], "skipped"

    items: List[Dict[str, str]] = []
    errors = 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        news_fut = pool.submit(_fetch_google_news, query, lang, 3)
        wiki_fut = pool.submit(_fetch_wikipedia, query, lang, 2)

        for fut in (news_fut, wiki_fut):
            try:
                items.extend(fut.result(timeout=3.0))
            except Exception:
                errors += 1

    if not items and errors == 2:
        return [], "unavailable"
    return items[:max_results], "ok" if items else "no_matches"
