"""
Crypto screener dinamico.

Consume directamente CoinGecko /coins/markets para descubrir candidatos
con rank entre 30-150 (alts liquidos pero no mega-caps) y aplica filtros
de momentum + volumen.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import requests

from collectors.crypto_collector import _HEADERS, _LIMITER, COINGECKO_BASE

logger = logging.getLogger(__name__)


@dataclass
class CryptoCandidate:
    coin_id: str
    symbol: str
    name: str
    market_cap_rank: int
    price: float
    market_cap: float
    volume_24h: float
    change_24h: Optional[float]
    change_7d: Optional[float]
    change_30d: Optional[float]
    ath_distance_pct: Optional[float]
    sparkline_7d: Optional[list]
    why_passed: list[str]
    momentum_score: float
    # Supply (para proxy de presion de dilucion/unlock -- ver A3 en onchain scorer)
    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None
    max_supply: Optional[float] = None


# ============================================================
# Exclusiones (F5 / A4): stablecoins, wrapped y liquid-staking tokens.
# No tienen asimetria de momentum y contaminan los finalistas + gastan LLM.
# ============================================================
_STABLE_SYMBOLS = {
    "usdt", "usdc", "dai", "busd", "tusd", "usdd", "fdusd", "pyusd", "usde",
    "frax", "lusd", "gusd", "usdp", "susd", "usdj", "eurt", "eurs", "eurc",
    "usdl", "usd0", "usdx", "crvusd", "gho", "dola", "mim", "ousd", "usds",
}
_WRAPPED_LST_SYMBOLS = {
    "wbtc", "weth", "wbnb", "wsteth", "steth", "reth", "cbeth", "weeth",
    "ezeth", "rseth", "wbeth", "sfrxeth", "frxeth", "meth", "ankreth",
    "oseth", "lseth", "stmatic", "msol", "jitosol", "bsol", "wpls", "wavax",
    "lbtc", "cbbtc", "tbtc", "solvbtc", "wnxm",
}
_WRAPPED_LST_NAME_KEYWORDS = (
    "wrapped", "staked ", "liquid staked", "restaked", "lido", "rocket pool",
)


def _is_excluded(
    coin: dict,
    extra_symbols: set[str],
    exclude_stable: bool,
    exclude_wrapped: bool,
) -> Optional[str]:
    """Devuelve el motivo de exclusion, o None si el coin pasa el filtro."""
    sym = (coin.get("symbol") or "").lower()
    name = (coin.get("name") or "").lower()

    if sym in extra_symbols:
        return f"manual_exclude ({sym})"

    if exclude_stable:
        if sym in _STABLE_SYMBOLS:
            return f"stablecoin ({sym})"
        # Heuristica de peg: precio ~$1 y volatilidad 7d casi nula.
        price = coin.get("current_price")
        ch7 = coin.get("price_change_percentage_7d_in_currency")
        if price and 0.95 <= price <= 1.05 and ch7 is not None and abs(ch7) < 1.5:
            return "stablecoin (peg heuristic)"

    if exclude_wrapped:
        if sym in _WRAPPED_LST_SYMBOLS:
            return f"wrapped/LST ({sym})"
        if any(kw in name for kw in _WRAPPED_LST_NAME_KEYWORDS):
            return f"wrapped/LST (name: {name[:24]})"

    return None


def _fetch_market_page(per_page: int = 250, page: int = 1) -> list[dict]:
    """Una pagina de /coins/markets ordenada por market cap desc."""
    _LIMITER.acquire()
    try:
        resp = requests.get(
            f"{COINGECKO_BASE}/coins/markets",
            params={
                "vs_currency": "usd",
                "order": "market_cap_desc",
                "per_page": per_page,
                "page": page,
                "sparkline": True,
                "price_change_percentage": "24h,7d,30d",
            },
            headers=_HEADERS,
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json() if isinstance(resp.json(), list) else []
    except Exception as exc:
        logger.error("CoinGecko markets page %d failed: %s", page, exc)
        return []


def _passes_any_of(coin: dict, any_of: list[dict]) -> tuple[bool, list[str]]:
    """Al menos UNA condicion de momentum debe cumplirse."""
    passed: list[str] = []
    ch_24h = coin.get("price_change_percentage_24h_in_currency")
    ch_7d  = coin.get("price_change_percentage_7d_in_currency")
    ch_30d = coin.get("price_change_percentage_30d_in_currency")
    sparkline = (coin.get("sparkline_in_7d") or {}).get("price") or []

    for cond in any_of:
        for key, val in cond.items():
            if key == "min_change_24h" and ch_24h is not None and ch_24h >= val:
                passed.append(f"24h={ch_24h:.1f}%>={val}%")
            elif key == "min_change_7d" and ch_7d is not None and ch_7d >= val:
                passed.append(f"7d={ch_7d:.1f}%>={val}%")
            elif key == "min_change_30d" and ch_30d is not None and ch_30d >= val:
                passed.append(f"30d={ch_30d:.1f}%>={val}%")
            elif key == "rsi_below_70" and val and sparkline:
                # RSI quick a partir del sparkline 7d
                rsi = _quick_rsi_from_sparkline(sparkline)
                if rsi is not None and rsi < 70:
                    passed.append(f"rsi7d={rsi:.0f}<70")
    return bool(passed), passed


def _quick_rsi_from_sparkline(prices: list[float], period: int = 14) -> Optional[float]:
    """RSI rapido sin pandas. Usa los ultimos `period` cambios."""
    if len(prices) < period + 1:
        return None
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains = [d for d in deltas[-period:] if d > 0]
    losses = [-d for d in deltas[-period:] if d < 0]
    avg_gain = sum(gains) / period if gains else 0
    avg_loss = sum(losses) / period if losses else 1e-9
    rs = avg_gain / avg_loss if avg_loss > 0 else 1e9
    return 100 - (100 / (1 + rs))


def _crypto_momentum_score(coin: dict) -> float:
    """
    Score 0-100 para crypto. Pondera 30d + 7d + 24h con pesos decrecientes
    (los moves mas recientes pesan mas) y un bonus por ATH distance moderada
    (lejos del all-time-high pero subiendo).
    """
    ch_24h = (coin.get("price_change_percentage_24h_in_currency") or 0)
    ch_7d  = (coin.get("price_change_percentage_7d_in_currency") or 0)
    ch_30d = (coin.get("price_change_percentage_30d_in_currency") or 0)
    score = 0.0

    # Cap fuerte porque crypto puede tener moves de +500% que son ruido
    score += max(min(ch_24h, 30), -10) / 30 * 30      # 0-30
    score += max(min(ch_7d, 80),  -20) / 80 * 35      # 0-35
    score += max(min(ch_30d, 150), -30) / 150 * 25    # 0-25

    # Bonus si esta a >50% del ATH (mucho recorrido potencial)
    ath = coin.get("ath")
    price = coin.get("current_price")
    if ath and price:
        ath_pct = (price / ath - 1) * 100   # negativo
        # zona ideal: -60% a -30% (recuperando pero queda margen)
        if -70 <= ath_pct <= -25:
            score += 10
        elif ath_pct < -90:
            score -= 5   # demasiado roto, probablemente muerto

    return round(min(max(score, 0), 100), 1)


def screen_crypto(cfg: dict) -> list[CryptoCandidate]:
    """
    Aplica los filtros del watchlist.yaml -> crypto_screener.
    Hace 1-2 llamadas a CoinGecko (250 coins/pagina).
    """
    min_rank = cfg.get("min_market_cap_rank", 30)
    max_rank = cfg.get("max_market_cap_rank", 150)
    min_volume = cfg.get("min_volume_usd", 10_000_000)
    min_mc = cfg.get("min_market_cap_usd", 100_000_000)
    any_of = cfg.get("any_of", [])
    max_candidates = cfg.get("max_candidates", 10)

    # Exclusiones (F5 / A4)
    exclude_stable = cfg.get("exclude_stablecoins", True)
    exclude_wrapped = cfg.get("exclude_wrapped_lst", True)
    extra_symbols = {s.lower() for s in (cfg.get("exclude_symbols") or [])}

    # Una sola pagina de 250 es suficiente para cubrir rank<=150
    coins = _fetch_market_page(per_page=250, page=1)
    if not coins:
        return []

    logger.info("Screening %d crypto assets...", len(coins))

    candidates: list[CryptoCandidate] = []
    n_excluded = 0
    for coin in coins:
        rank = coin.get("market_cap_rank")
        if rank is None or rank < min_rank or rank > max_rank:
            continue
        if (coin.get("total_volume") or 0) < min_volume:
            continue
        if (coin.get("market_cap") or 0) < min_mc:
            continue

        excl_reason = _is_excluded(coin, extra_symbols, exclude_stable, exclude_wrapped)
        if excl_reason:
            n_excluded += 1
            logger.debug("Excluded %s: %s", coin.get("id"), excl_reason)
            continue

        ok_any, why = _passes_any_of(coin, any_of)
        if not ok_any:
            continue

        price = coin.get("current_price")
        ath = coin.get("ath")
        ath_dist = (price / ath - 1) * 100 if ath and price else None

        candidates.append(CryptoCandidate(
            coin_id=coin["id"],
            symbol=coin.get("symbol", "").upper(),
            name=coin.get("name", coin["id"]),
            market_cap_rank=rank,
            price=price or 0,
            market_cap=coin.get("market_cap") or 0,
            volume_24h=coin.get("total_volume") or 0,
            change_24h=coin.get("price_change_percentage_24h_in_currency"),
            change_7d=coin.get("price_change_percentage_7d_in_currency"),
            change_30d=coin.get("price_change_percentage_30d_in_currency"),
            ath_distance_pct=round(ath_dist, 2) if ath_dist is not None else None,
            sparkline_7d=(coin.get("sparkline_in_7d") or {}).get("price"),
            why_passed=why,
            momentum_score=_crypto_momentum_score(coin),
            circulating_supply=coin.get("circulating_supply"),
            total_supply=coin.get("total_supply"),
            max_supply=coin.get("max_supply"),
        ))

    candidates.sort(key=lambda c: c.momentum_score, reverse=True)
    final = candidates[:max_candidates]
    logger.info(
        "Crypto screening: %d passed, %d excluded (stable/wrapped), top %d selected",
        len(candidates), n_excluded, len(final),
    )
    return final
