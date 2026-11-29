"""
Collector de noticias financieras (NewsAPI + RSS, solo stocks).

Mejoras:
- RSS feeds en paralelo (ThreadPoolExecutor).
- Deduplica articulos por URL y firma semantica del titular.
- Limita longitud de descripcion para no inflar tokens del LLM.
- Salta NewsAPI si la key no esta configurada en vez de fallar el run.
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Optional

import feedparser
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

RSS_FEEDS = {
    "seeking_alpha":   "https://seekingalpha.com/feed.xml",
    "marketwatch":     "https://feeds.marketwatch.com/marketwatch/topstories/",
    "cnbc_markets":    "https://www.cnbc.com/id/15839069/device/rss/rss.html",
}


def _truncate(text: str, max_len: int = 280) -> str:
    if not text:
        return ""
    return text if len(text) <= max_len else text[: max_len - 1] + "\u2026"


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(requests.RequestException),
    reraise=False,
)
def _newsapi_request(query: str, api_key: str, days_back: int) -> list[dict]:
    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    resp = requests.get(
        "https://newsapi.org/v2/everything",
        params={
            "q": query,
            "from": from_date,
            "language": "en",
            "sortBy": "relevancy",
            "pageSize": 15,
            "apiKey": api_key,
        },
        timeout=12,
    )
    resp.raise_for_status()
    articles = resp.json().get("articles", [])
    return [
        {
            "title":       a.get("title") or "",
            "description": _truncate(a.get("description") or ""),
            "source":      (a.get("source") or {}).get("name") or "newsapi",
            "published":   a.get("publishedAt") or "",
            "url":         a.get("url") or "",
        }
        for a in articles
        if a.get("title")
    ]


def fetch_newsapi(query: str, days_back: int = 2) -> list[dict]:
    """Noticias via NewsAPI (silencioso si no hay key)."""
    api_key = os.getenv("NEWS_API_KEY", "")
    if not api_key or api_key.upper().startswith("REEMPLAZAR"):
        return []
    try:
        return _newsapi_request(query, api_key, days_back)
    except Exception as exc:
        logger.warning("NewsAPI '%s' failed: %s", query, exc)
        return []


def _parse_feed(source: str, url: str) -> list[dict]:
    try:
        feed = feedparser.parse(url, request_headers={"User-Agent": "Mozilla/5.0"})
        return [
            {
                "title":       entry.get("title", ""),
                "description": _truncate(entry.get("summary", "")),
                "source":      source,
                "published":   entry.get("published", ""),
                "url":         entry.get("link", ""),
            }
            for entry in feed.entries[:6]
            if entry.get("title")
        ]
    except Exception as exc:
        logger.warning("RSS '%s' failed: %s", source, exc)
        return []


def fetch_rss_feeds(feeds: Optional[dict] = None) -> list[dict]:
    """Lee todos los feeds en paralelo."""
    feeds = feeds or RSS_FEEDS
    articles: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, len(feeds))) as pool:
        futures = {pool.submit(_parse_feed, src, url): src for src, url in feeds.items()}
        for fut in as_completed(futures):
            articles.extend(fut.result())
    return articles


_STOPWORDS = {
    "the", "a", "an", "of", "in", "to", "for", "and", "or", "on", "as", "at",
    "by", "is", "are", "be", "with", "after", "before", "from", "this", "that",
    "it", "its", "these", "those", "into", "over", "up", "down",
}


def _title_signature(title: str) -> str:
    """Huella minuscula del titular para dedup semantico."""
    if not title:
        return ""
    import re as _re
    cleaned = _re.sub(r"[^a-z0-9 ]+", " ", title.lower())
    tokens = [w for w in cleaned.split() if w and w not in _STOPWORDS and len(w) > 2]
    return " ".join(sorted(tokens))


def _dedupe_by_url(articles: list[dict]) -> list[dict]:
    """Dedup por URL primero y luego por firma semantica del titular."""
    seen_urls: set[str] = set()
    seen_sigs: set[str] = set()
    out: list[dict] = []
    for a in articles:
        url_key = a.get("url") or ""
        sig = _title_signature(a.get("title", ""))
        if url_key and url_key in seen_urls:
            continue
        if sig and sig in seen_sigs:
            continue
        if url_key:
            seen_urls.add(url_key)
        if sig:
            seen_sigs.add(sig)
        out.append(a)
    return out


def _ticker_query(ticker: str, name: Optional[str] = None) -> str:
    """Construye una query NewsAPI mas precisa usando nombre de empresa + ticker."""
    if name and name.strip() and name.strip().upper() != ticker.upper():
        cleaned = name.strip()
        for suffix in (" Inc.", " Inc", " Corp.", " Corp", " Corporation",
                       " Ltd.", " Ltd", " Limited", " plc", " PLC", " AG",
                       " S.A.", " SA", " SE", " N.V.", " NV", " Group",
                       " Holdings", " Holding", " Co.", " Co",
                       " Therapeutics", " Pharmaceuticals"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
                break
        return f'"{cleaned}" OR "{ticker}"'
    return f'"{ticker}"'


def fetch_yfinance_news(ticker: str, max_items: int = 8) -> list[dict]:
    """
    Noticias gratuitas por ticker via yfinance (PR Newswire, GlobeNewswire,
    BusinessWire, Yahoo Finance). Cubre el punto ciego de hard_negative_veto
    para los finalistas que quedan fuera de la cuota de NewsAPI (o sin key).
    Soporta tanto el esquema legacy de yfinance como el esquema anidado `content`.
    """
    try:
        import yfinance as yf
        raw_items = yf.Ticker(ticker).news or []
    except Exception as exc:
        logger.debug("yfinance news %s failed: %s", ticker, exc)
        return []

    out: list[dict] = []
    for item in raw_items[:max_items]:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = (content.get("title") or "").strip()
        if not title:
            continue
        desc = content.get("summary") or content.get("description") or ""
        provider = content.get("provider")
        source = (
            (provider.get("displayName") if isinstance(provider, dict) else None)
            or content.get("publisher")
            or "yahoo_finance"
        )
        canon = content.get("canonicalUrl")
        url = (
            (canon.get("url") if isinstance(canon, dict) else None)
            or content.get("link")
            or content.get("url")
            or ""
        )
        published = content.get("pubDate") or content.get("providerPublishTime") or ""
        out.append({
            "title":       title,
            "description": _truncate(str(desc)),
            "source":      str(source),
            "published":   str(published),
            "url":         str(url),
        })
    return out


def fetch_all_news(
    tickers: list[str],
    *,
    ticker_names: Optional[dict[str, str]] = None,
    priority_tickers: Optional[set[str]] = None,
    max_ticker_queries: int = 25,
    ticker_days_back: int = 5,
    use_yfinance_fallback: bool = True,
) -> dict:
    """
    Recolecta noticias del mercado general y por ticker (solo stocks).
    `priority_tickers` (con earnings/catalysts) tienen prioridad en NewsAPI.
    `ticker_days_back=5` cubre el puente jueves->martes sin huecos.
    Cualquier ticker que reciba < 3 articulos de NewsAPI se complementa gratis
    con `fetch_yfinance_news` para garantizar cobertura del 100%.
    """
    market_query = "stock market earnings Federal Reserve inflation rates"

    ticker_names = ticker_names or {}
    priority_tickers = priority_tickers or set()

    rest = [t for t in tickers if t not in priority_tickers]
    selected = sorted(priority_tickers) + rest
    selected = selected[:max_ticker_queries]

    ticker_news: dict[str, list[dict]] = {}
    for t in selected:
        q = _ticker_query(t, ticker_names.get(t))
        ticker_news[t] = fetch_newsapi(q, days_back=ticker_days_back)

    if use_yfinance_fallback and tickers:
        need_yf = [t for t in tickers if len(ticker_news.get(t) or []) < 3]
        if need_yf:
            with ThreadPoolExecutor(max_workers=min(6, len(need_yf))) as pool:
                futs = {pool.submit(fetch_yfinance_news, t): t for t in need_yf}
                for fut in as_completed(futs):
                    t = futs[fut]
                    try:
                        extra = fut.result() or []
                    except Exception:
                        extra = []
                    if extra:
                        merged = _dedupe_by_url((ticker_news.get(t) or []) + extra)
                        ticker_news[t] = merged

    return {
        "market_general":  _dedupe_by_url(fetch_newsapi(market_query) + fetch_rss_feeds()),
        "ticker_specific": ticker_news,
    }
