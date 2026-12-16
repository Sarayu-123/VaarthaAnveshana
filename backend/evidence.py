"""Lightweight external evidence retrieval via Google News RSS and Wikipedia."""

from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import html
import json
import re
import threading
import time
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

CLICKBAIT_FILLER = {
    "breaking", "urgent", "shocking", "viral", "secret", "miracle", "forward",
    "share", "deleted", "immediately", "overnight", "tonight", "tomorrow",
    "forever", "guaranteed", "every", "everyone", "claims", "claim", "fake",
    "hoax", "rumour", "rumor", "watch", "video", "now", "before",
}

SUPPORTED_WIKI_LANGS = {"en", "hi", "te", "mr", "gu", "ta", "kn", "ml", "bn", "pa", "or"}

_CACHE_LOCK = threading.Lock()
_EVIDENCE_CACHE: Dict[Tuple[str, str], Tuple[float, List[Dict[str, str]], str]] = {}
_CACHE_TTL_SECONDS = 300.0
_CACHE_MAX_ITEMS = 128


def format_pub_date(raw_date: str) -> str:
    """Format RFC-2822 RSS dates as compact 'DD Mon YYYY' strings."""
    raw = (raw_date or "").strip()
    if not raw:
        return ""
    try:
        dt = parsedate_to_datetime(raw)
        return dt.strftime("%d %b %Y")
    except Exception:
        return raw


def build_search_query(text: str, lang: str = "en", max_terms: int = 6) -> str:
    """Extract concise factual query terms, stripping URLs and clickbait filler."""
    cleaned = URL_RE.sub(" ", text or "")
    cleaned = PUNCT_RE.sub(" ", cleaned)
    cleaned = WS_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    words = cleaned.split()
    if lang == "en":
        non_stop = [
            w for w in words
            if w.lower() not in ENGLISH_STOPWORDS and len(w) > 1
        ]
        core = [w for w in non_stop if w.lower() not in CLICKBAIT_FILLER]
        words = core if len(core) >= 2 else (non_stop if len(non_stop) >= 2 else words)
    return " ".join(words[:max_terms])


def _parse_google_news_xml(xml_bytes: bytes, limit: int = 3) -> List[Dict[str, str]]:
    """Parse Google News RSS XML into normalized evidence dictionaries."""
    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, str]] = []
    for item in root.findall("./channel/item")[:limit]:
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = format_pub_date(item.findtext("pubDate") or "")
        source_el = item.find("source")
        source_name = (
            (source_el.text or "").strip()
            if source_el is not None and source_el.text
            else "Google News"
        )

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
    return _parse_google_news_xml(xml_bytes, limit=limit)


def _filter_wikipedia_results(
    results: List[dict],
    query: str,
    wiki_lang: str,
    limit: int = 2,
) -> List[Dict[str, str]]:
    """Keep only Wikipedia entries with genuine multi-term overlap against the query."""
    query_tokens = [t.lower() for t in query.split() if len(t) > 2]
    min_overlap = 2 if len(query_tokens) >= 2 else 1

    items: List[Dict[str, str]] = []
    for entry in results:
        title = (entry.get("title") or "").strip()
        raw_snippet = entry.get("snippet") or ""
        snippet = html.unescape(HTML_TAG_RE.sub("", raw_snippet)).strip()
        if not title:
            continue

        haystack = f"{title} {snippet}".lower()
        overlap = sum(1 for tok in set(query_tokens) if tok in haystack)
        if overlap < min_overlap:
            continue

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
        if len(items) >= limit:
            break
    return items


def _fetch_wikipedia(query: str, lang: str, limit: int = 2, timeout: float = 2.5) -> List[Dict[str, str]]:
    """Query Wikipedia search API for relevant background context."""
    wiki_lang = lang if lang in SUPPORTED_WIKI_LANGS else "en"
    url = (
        f"https://{wiki_lang}.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote_plus(query)}&utf8=&format=json&srlimit=5"
    )
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = data.get("query", {}).get("search", [])
    return _filter_wikipedia_results(results, query=query, wiki_lang=wiki_lang, limit=limit)


def retrieve_evidence(text: str, lang: str = "en", max_results: int = 5) -> Tuple[List[Dict[str, str]], str]:
    """Retrieve related news and Wikipedia context with caching and graceful fallback."""
    query = build_search_query(text, lang=lang)
    if len(query) < 3:
        return [], "skipped"

    cache_key = (lang, query.lower())
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _EVIDENCE_CACHE.get(cache_key)
        if cached and now - cached[0] < _CACHE_TTL_SECONDS:
            return list(cached[1]), cached[2]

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

    final_items = items[:max_results]
    status = "ok" if final_items else "no_matches"
    if status == "ok":
        with _CACHE_LOCK:
            if len(_EVIDENCE_CACHE) >= _CACHE_MAX_ITEMS:
                oldest_key = next(iter(_EVIDENCE_CACHE))
                _EVIDENCE_CACHE.pop(oldest_key, None)
            _EVIDENCE_CACHE[cache_key] = (now, list(final_items), status)
    return final_items, status
