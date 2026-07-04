"""
Collector de noticias financieras (NewsAPI + RSS).

Mejoras:
- RSS feeds en paralelo (ThreadPoolExecutor).
- Deduplica articulos por URL.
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

# Reuters (feeds.reuters.com) y el RSS de mercados de FT fueron discontinuados
# por sus proveedores y devolvian 404/HTML; eliminados para no gastar requests
# ni inyectar ruido. _parse_feed tolera fallos, asi que el resto es seguro.
RSS_FEEDS = {
    "seeking_alpha":   "https://seekingalpha.com/feed.xml",
    "coindesk":        "https://www.coindesk.com/arc/outboundfeeds/rss/",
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
    """
    Devuelve una "huella" minuscula del titular para dedup semantico:
      - lowercase
      - solo alfanumericos
      - quita stopwords
      - ordena los tokens (asi 'Apple beats earnings' == 'Earnings beat by Apple')
    """
    if not title:
        return ""
    import re as _re
    cleaned = _re.sub(r"[^a-z0-9 ]+", " ", title.lower())
    tokens = [w for w in cleaned.split() if w and w not in _STOPWORDS and len(w) > 2]
    return " ".join(sorted(tokens))


def _dedupe_by_url(articles: list[dict]) -> list[dict]:
    """
    Dedup por URL primero, luego por firma semantica del titular para coger
    casos como "X Earnings Beat" + "X beats earnings expectations" en
    distintas fuentes RSS.
    """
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
    """
    Construye una query NewsAPI mas precisa que solo el ticker.
    NewsAPI con un ticker corto (PLTR, RKLB...) devuelve mucho ruido (cobertura
    de ETFs que lo contienen, falsos positivos). Pasar el nombre legal o comun
    eleva mucho la senal/ruido.

    Resultado tipico: '("Palantir" OR "PLTR")'
    """
    if name and name.strip() and name.strip().upper() != ticker.upper():
        # Quitar sufijos legales (Inc, Corp, Ltd...) que generan ruido.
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


def _coin_query(coin_id: str, name: Optional[str] = None) -> str:
    """
    Query NewsAPI por moneda concreta. El coin_id de CoinGecko suele venir con
    guiones ('render-token', 'the-graph'); lo humanizamos y, si tenemos el
    nombre legible, lo usamos como senal principal.

    Resultado tipico: '"Render" crypto' / '"The Graph" crypto'
    """
    label = (name or coin_id.replace("-", " ")).strip()
    return f'"{label}" crypto'


def fetch_all_news(
    tickers: list[str],
    coins: list[str],
    *,
    ticker_names: Optional[dict[str, str]] = None,
    coin_names: Optional[dict[str, str]] = None,
    priority_tickers: Optional[set[str]] = None,
    max_ticker_queries: int = 12,
    max_coin_queries: int = 8,
) -> dict:
    """
    Recolecta noticias para mercado general, crypto y por ticker/moneda.

    Cambios respecto a la version inicial:
      - Soporta `ticker_names` para hacer queries por NOMBRE de empresa
        (mas senal y menos ruido que solo el simbolo bursatil).
      - `priority_tickers` (los que tienen catalyst detectado) entran SIEMPRE
        en la cuota de queries, aunque excedan max_ticker_queries.
      - max_ticker_queries default subio a 12 para cubrir mas finalistas con
        catalyst real (NewsAPI free tier tiene ~100 req/dia, queremos margen).
      - `coins` ahora SI se usa: cada moneda recibe noticias propias en
        `coin_specific` (antes todas compartian el mismo feed generico, lo que
        hacia que el sentimiento por crypto fuese identico para todas).
    """
    market_query = "stock market earnings Federal Reserve inflation rates"
    crypto_query = "bitcoin ethereum crypto market regulation"

    ticker_names = ticker_names or {}
    coin_names = coin_names or {}
    priority_tickers = priority_tickers or set()

    # Prioritarios primero (orden ALFABETICO: iterar un set es no determinista
    # y hacia que la cuota de queries variase entre runs identicos), luego el
    # resto en orden de entrada hasta el limite max_ticker_queries.
    rest = [t for t in tickers if t not in priority_tickers]
    selected = sorted(priority_tickers) + rest
    selected = selected[:max_ticker_queries]

    ticker_news: dict[str, list[dict]] = {}
    for t in selected:
        q = _ticker_query(t, ticker_names.get(t))
        ticker_news[t] = fetch_newsapi(q, days_back=3)

    # Noticias por moneda concreta (cuota propia para no agotar NewsAPI).
    coin_news: dict[str, list[dict]] = {}
    for c in (coins or [])[:max_coin_queries]:
        coin_news[c] = fetch_newsapi(_coin_query(c, coin_names.get(c)), days_back=3)

    return {
        "market_general":   _dedupe_by_url(fetch_newsapi(market_query) + fetch_rss_feeds()),
        "crypto_specific":  _dedupe_by_url(fetch_newsapi(crypto_query)),
        "coin_specific":    coin_news,
        "ticker_specific":  ticker_news,
    }
