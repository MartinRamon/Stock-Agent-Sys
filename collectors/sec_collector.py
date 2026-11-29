"""
Colector SEC EDGAR para small-caps. Dos fuentes oficiales y gratuitas:

  1. EDGAR REST `companyfacts` (XBRL): rellena HUECOS de fundamentales que
     yfinance deja en None para small-caps. Solo conceptos limpios y bien
     definidos: revenue_growth, profit_margin (net), current_ratio.
  2. Form 4 via edgartools: insider trading autoritativo. El codigo 'P'
     (compra en mercado abierto) es la senal de conviccion del scout; ignora
     grants ('A'), gifts ('G'), ejercicios ('M') y retenciones fiscales ('F').

Requiere la env var SEC_EDGAR_USER_AGENT (la SEC OBLIGA a identificarse con
algo del estilo "Nombre Apellido email@dominio"; sin ello bloquea la IP).
Si no esta puesta, o edgartools no esta instalado, o falla la red, las
funciones devuelven None y el pipeline sigue con yfinance (degradacion).
"""
from __future__ import annotations

import logging
import os
import statistics
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from collectors.stock_collector import _safe_number

logger = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

_8K_ITEM_LABELS = {
    "1.01": "material_agreement",
    "1.02": "termination_material_agreement",
    "2.01": "acquisition_or_disposition",
    "2.02": "earnings_results",
    "2.05": "restructuring_exit",
    "3.01": "delisting_notice",
    "3.02": "unregistered_equity_sale",
    "4.02": "financial_restatement",
    "5.02": "executive_change",
    "7.01": "reg_fd_disclosure",
    "8.01": "other_material_event",
}
_SHELF_FORMS = {"S-3", "S-3ASR", "F-3", "424B5", "424B4", "424B3"}
_ACTIVE_OFFERING_FORMS = {"424B5", "424B4"}

# Conceptos us-gaap (con variantes; se prueban en orden hasta encontrar datos).
_REVENUE_CONCEPTS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
)
_NET_INCOME_CONCEPTS = ("NetIncomeLoss", "ProfitLoss")
_ASSETS_CURRENT_CONCEPTS = ("AssetsCurrent",)
_LIAB_CURRENT_CONCEPTS = ("LiabilitiesCurrent",)

_INSIDER_BUY_CODES = {"P"}    # open-market / private purchase
_INSIDER_SELL_CODES = {"S"}   # open-market / private sale

_cik_map: Optional[dict] = None      # cache por ejecucion {TICKER: "0000320193"}
_identity_set = False                 # edgar.set_identity ya llamado?


def _user_agent() -> Optional[str]:
    ua = os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    return ua or None


def sec_available() -> bool:
    """True si hay identidad SEC configurada (condicion necesaria para usar EDGAR)."""
    return _user_agent() is not None


def _headers() -> dict:
    return {"User-Agent": _user_agent() or "", "Accept-Encoding": "gzip, deflate"}


def _ticker_cik_map() -> dict:
    """Mapa TICKER->CIK (10 digitos, zero-padded). Cacheado por ejecucion."""
    global _cik_map
    if _cik_map is not None:
        return _cik_map
    _cik_map = {}
    try:
        r = requests.get(_TICKERS_URL, headers=_headers(), timeout=15)
        r.raise_for_status()
        for row in (r.json() or {}).values():
            tk = str(row.get("ticker", "")).upper()
            cik = row.get("cik_str")
            if tk and cik is not None:
                _cik_map[tk] = f"{int(cik):010d}"
    except Exception as exc:
        logger.warning("SEC ticker->CIK map fetch failed: %s", exc)
    return _cik_map


def _get_cik(ticker: str) -> Optional[str]:
    return _ticker_cik_map().get(ticker.upper())


def _ensure_identity() -> bool:
    """Configura edgar.set_identity una sola vez. False si no es posible."""
    global _identity_set
    if _identity_set:
        return True
    ua = _user_agent()
    if not ua:
        return False
    try:
        import edgar
        edgar.set_identity(ua)
        _identity_set = True
        return True
    except Exception as exc:
        logger.warning("edgartools no disponible / set_identity fallo: %s", exc)
        return False


# ----------------------------------------------------------------------
# Fundamentales (companyfacts) -- solo para rellenar huecos de yfinance
# ----------------------------------------------------------------------
def _usd_entries(facts: dict, concepts: tuple) -> list:
    for c in concepts:
        node = facts.get("us-gaap", {}).get(c)
        if not node:
            continue
        entries = (node.get("units", {}) or {}).get("USD")
        if entries:
            return entries
    return []


def _annual_flow(facts: dict, concepts: tuple) -> list:
    """
    Valores anuales (10-K, fp=FY, duracion >= 300d si start existe) de un
    concepto de FLUJO (revenue, net income), deduplicados por anyo fiscal y
    ordenados del mas reciente al mas antiguo. Devuelve lista de floats.
    """
    entries = _usd_entries(facts, concepts)
    by_fy: dict = {}
    for e in entries:
        if e.get("val") is None or not e.get("end"):
            continue
        if not str(e.get("form", "")).startswith("10-K") or e.get("fp") != "FY":
            continue
        if e.get("start"):
            try:
                days = (
                    datetime.fromisoformat(e["end"]).date()
                    - datetime.fromisoformat(e["start"]).date()
                ).days
                if days < 300:
                    continue
            except Exception:
                pass
        fy = e.get("fy")
        if fy is None:
            continue
        cur = by_fy.get(fy)
        if cur is None or e["end"] > cur["end"]:
            by_fy[fy] = e
    ordered = sorted(by_fy.values(), key=lambda e: e["end"], reverse=True)
    return [float(e["val"]) for e in ordered]


def _latest_instant(facts: dict, concepts: tuple) -> Optional[float]:
    """Valor mas reciente de un concepto de BALANCE (instantaneo), por fecha 'end'."""
    entries = _usd_entries(facts, concepts)
    valid = [e for e in entries if e.get("val") is not None and e.get("end")]
    if not valid:
        return None
    return float(max(valid, key=lambda e: e["end"])["val"])


def fetch_sec_fundamentals(ticker: str) -> Optional[dict]:
    """
    Deriva fundamentales fiables desde EDGAR companyfacts. Devuelve solo las
    claves que ha podido calcular (None si no hay datos). Devuelve None si no
    hay identidad SEC, no se resuelve el CIK o falla la descarga.
    """
    if not sec_available():
        return None
    cik = _get_cik(ticker)
    if not cik:
        return None
    try:
        r = requests.get(_COMPANYFACTS_URL.format(cik=cik), headers=_headers(), timeout=20)
        if r.status_code != 200:
            return None
        facts = (r.json() or {}).get("facts", {})
    except Exception as exc:
        logger.debug("companyfacts %s failed: %s", ticker, exc)
        return None

    revenues = _annual_flow(facts, _REVENUE_CONCEPTS)
    net_income = _annual_flow(facts, _NET_INCOME_CONCEPTS)
    assets_cur = _latest_instant(facts, _ASSETS_CURRENT_CONCEPTS)
    liab_cur = _latest_instant(facts, _LIAB_CURRENT_CONCEPTS)

    out: dict = {"source": "sec_companyfacts"}
    # revenue_growth (YoY, fraccion: 0.30 = +30%)
    if len(revenues) >= 2 and revenues[1]:
        out["revenue_growth"] = round(revenues[0] / revenues[1] - 1, 4)
    # profit_margin (net income / revenue, fraccion)
    if revenues and revenues[0] and net_income:
        out["profit_margin"] = round(net_income[0] / revenues[0], 4)
    # current_ratio (activo corriente / pasivo corriente)
    if assets_cur is not None and liab_cur:
        out["current_ratio"] = round(assets_cur / liab_cur, 3)

    # Si no se pudo derivar nada util, no devolver el marcador suelto.
    return out if len(out) > 1 else None


# ----------------------------------------------------------------------
# SUE / PEAD (companyfacts trimestral) -- carril de descubrimiento
# ----------------------------------------------------------------------
_QNUM = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}


def _quarterly_flow_with_dates(facts: dict, concepts: tuple) -> tuple[dict, Optional[str]]:
    """
    Como `_quarterly_flow`, pero devuelve tambien la fecha ISO `end` del
    trimestre mas reciente para poder verificar frescura del PEAD.
    """
    entries = _usd_entries(facts, concepts)
    by_q: dict = {}
    for e in entries:
        val, start, end = e.get("val"), e.get("start"), e.get("end")
        fy, fp = e.get("fy"), e.get("fp")
        if val is None or not start or not end or fy is None or not fp:
            continue
        try:
            days = (datetime.fromisoformat(end).date() - datetime.fromisoformat(start).date()).days
        except Exception:
            continue
        if not (60 <= days <= 100):    # solo un trimestre (no YTD ni anual)
            continue
        key = (int(fy), str(fp))
        cur = by_q.get(key)
        if cur is None or end > cur[1]:
            by_q[key] = (float(val), end)
    latest_end = max((v[1] for v in by_q.values()), default=None)
    return {k: v[0] for k, v in by_q.items()}, latest_end


def _quarterly_flow(facts: dict, concepts: tuple) -> dict:
    """
    Valores TRIMESTRALES (duracion ~90 dias) de un concepto de flujo, mapeados
    por (anyo_fiscal, periodo_fiscal). Descarta YTD y anuales.
    """
    by_q, _ = _quarterly_flow_with_dates(facts, concepts)
    return by_q


def _compute_sue(
    by_q: dict,
    *,
    latest_end: Optional[str] = None,
    max_age_days: int = 120,
    now: Optional[datetime] = None,
) -> Optional[float]:
    """
    SUE (Foster-Olsen-Shevlin, paseo aleatorio estacional):
      - Para cada trimestre toma la diferencia interanual val[t] - val[t-4Q].
      - Si `latest_end` se aporta, exige frescura (<= max_age_days): el drift
        PEAD expira si el ultimo 10-Q es antiguo.
      - Estandariza contra la desviacion tipica del historico PREVIO
        (`series[-9:-1]`, sin contaminar `std` con el shock actual). Si el
        historico previo tiene varianza 0 (diffs constantes previas a un shock),
        cae a `pstdev(series[-8:])` (sigue devolviendo None si toda la serie es
        plana). Clampeado a [-10, +10].
    """
    if latest_end is not None and max_age_days > 0:
        try:
            ref = (now or datetime.now(timezone.utc)).date()
            end_d = datetime.fromisoformat(str(latest_end)[:10]).date()
            if (ref - end_d).days > max_age_days:
                return None
        except Exception:
            pass

    diffs: dict = {}
    for (fy, fp), val in by_q.items():
        prev = by_q.get((fy - 1, fp))
        if prev is not None:
            diffs[(fy, fp)] = val - prev
    if len(diffs) < 4:
        return None
    keys = sorted(diffs.keys(), key=lambda k: (k[0], _QNUM.get(k[1], 0)))
    series = [diffs[k] for k in keys]
    prior = series[-9:-1]
    std = statistics.pstdev(prior) if len(prior) >= 3 else 0.0
    if std == 0:
        std = statistics.pstdev(series[-8:])
    if std == 0:
        return None
    sue = diffs[keys[-1]] / std
    return round(max(-10.0, min(10.0, sue)), 2)


def fetch_sec_quarterly_sue(ticker: str, *, max_age_days: int = 120) -> Optional[float]:
    """
    SUE (sorpresa de beneficios estandarizada) desde EDGAR companyfacts usando
    net income trimestral con filtro de frescura PEAD.
    """
    if not sec_available():
        return None
    cik = _get_cik(ticker)
    if not cik:
        return None
    try:
        r = requests.get(_COMPANYFACTS_URL.format(cik=cik), headers=_headers(), timeout=20)
        if r.status_code != 200:
            return None
        facts = (r.json() or {}).get("facts", {})
    except Exception as exc:
        logger.debug("companyfacts SUE %s failed: %s", ticker, exc)
        return None
    by_q, latest_end = _quarterly_flow_with_dates(facts, _NET_INCOME_CONCEPTS)
    return _compute_sue(by_q, latest_end=latest_end, max_age_days=max_age_days)


# ----------------------------------------------------------------------
# Insiders (Form 4 via edgartools) -- fuente autoritativa
# ----------------------------------------------------------------------
def fetch_sec_insider(ticker: str, lookback_days: int = 90) -> Optional[dict]:
    """
    Resumen de insider trading desde Form 4 (SEC), MISMA forma que
    stock_collector.fetch_insider_transactions:
      {n_buys, n_sells, net_shares, value_usd, last_action, source}
    Cuenta SOLO transacciones discrecionales de mercado: compras (codigo 'P')
    y ventas (codigo 'S'). Ignora grants/gifts/ejercicios/retenciones.
    Devuelve None si no hay identidad SEC, edgartools no esta, o falla la red.
    """
    if not _ensure_identity():
        return None
    out = {"n_buys": 0, "n_sells": 0, "net_shares": 0, "value_usd": 0.0,
           "last_action": None, "source": "sec_form4"}
    try:
        import edgar
        cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date()
        company = edgar.Company(ticker)
        filings = company.get_filings(form="4")
        if filings is None:
            return None
        last_action: Optional[str] = None
        # Revisamos hasta 40 Form 4 recientes; paramos al cruzar el cutoff.
        for filing in filings.head(40):
            fdate = getattr(filing, "filing_date", None)
            if fdate is not None:
                try:
                    fdate = fdate if hasattr(fdate, "year") else datetime.fromisoformat(str(fdate)).date()
                    if fdate < cutoff:
                        break
                except Exception:
                    pass
            try:
                form4 = filing.obj()
                activities = form4.get_transaction_activities()
            except Exception:
                continue
            for act in activities or []:
                code = (getattr(act, "code", "") or "").upper()
                shares = _safe_number(getattr(act, "shares", 0)) or 0
                value = _safe_number(getattr(act, "value", 0)) or 0
                if code in _INSIDER_BUY_CODES:
                    out["n_buys"] += 1
                    out["net_shares"] += int(shares)
                    out["value_usd"] += value
                    last_action = "Purchase"
                elif code in _INSIDER_SELL_CODES:
                    out["n_sells"] += 1
                    out["net_shares"] -= int(shares)
                    out["value_usd"] -= value
                    last_action = "Sale"
        out["last_action"] = last_action
        return out
    except Exception as exc:
        logger.debug("Form 4 insider %s failed: %s", ticker, exc)
        return None


# ----------------------------------------------------------------------
# R4: Filings recientes SEC 8-K + S-3/424B5 (eventos materiales y dilucion)
# ----------------------------------------------------------------------
def parse_recent_sec_filings(
    recent: dict,
    *,
    days_8k: int = 14,
    days_shelf: int = 45,
    days_active_offering: int = 21,
    now: Optional[datetime] = None,
) -> dict:
    """
    Parsea el bloque `filings.recent` de SEC submissions (funcion pura testeable).
    Detecta:
      - `recent_8k_events`: 8-K/8-K/A en ultimos `days_8k` con sus item codes.
      - `shelf_dilution_risk`: True si hubo S-3/424B5 en ultimos `days_shelf` dias.
      - `active_offering_424b5`: True si hubo suplemento de oferta 424B5/424B4 en
        ultimos `days_active_offering` dias (senal fuerte de dilucion activa).
      - `critical_8k_flags`: delisting (3.01), restatement (4.02) o emision
        no registrada (3.02) en ultimos `days_8k` dias.
    """
    ref = (now or datetime.now(timezone.utc)).date()
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    items_list = recent.get("items") or []

    recent_8k: list[dict] = []
    recent_offerings: list[dict] = []
    critical_flags: list[str] = []
    active_offering = False

    n = min(len(forms), len(dates))
    for i in range(n):
        form = str(forms[i] or "").strip().upper()
        fdate_str = str(dates[i] or "")[:10]
        try:
            age_days = (ref - datetime.fromisoformat(fdate_str).date()).days
        except Exception:
            continue
        if age_days < 0:
            continue

        if form in ("8-K", "8-K/A") and age_days <= days_8k:
            raw_items = items_list[i] if i < len(items_list) else []
            if isinstance(raw_items, str):
                raw_items = [x.strip() for x in raw_items.split(",") if x.strip()]
            labels = [
                _8K_ITEM_LABELS.get(str(code).strip(), str(code).strip())
                for code in (raw_items or [])
            ]
            recent_8k.append({
                "date": fdate_str,
                "form": form,
                "items": labels[:6],
            })
            for code in (raw_items or []):
                c = str(code).strip()
                if c in ("3.01", "3.02", "4.02"):
                    critical_flags.append(f"8-K Item {c} ({_8K_ITEM_LABELS[c]}) @ {fdate_str}")

        elif form in _SHELF_FORMS and age_days <= days_shelf:
            recent_offerings.append({"date": fdate_str, "form": form, "age_days": age_days})
            if form in _ACTIVE_OFFERING_FORMS and age_days <= days_active_offering:
                active_offering = True

    return {
        "recent_8k_events": recent_8k[:5],
        "recent_offerings": recent_offerings[:5],
        "shelf_dilution_risk": bool(recent_offerings),
        "active_offering_424b5": active_offering,
        "critical_8k_flags": critical_flags[:5],
    }


def fetch_sec_recent_filings(
    ticker: str,
    *,
    days_8k: int = 14,
    days_shelf: int = 45,
) -> Optional[dict]:
    """Descarga `/submissions/CIK{cik}.json` y detecta 8-K y diluciones S-3/424B5."""
    if not sec_available():
        return None
    cik = _get_cik(ticker)
    if not cik:
        return None
    try:
        r = requests.get(_SUBMISSIONS_URL.format(cik=cik), headers=_headers(), timeout=15)
        if r.status_code != 200:
            return None
        recent = ((r.json() or {}).get("filings") or {}).get("recent") or {}
        if not recent:
            return None
        parsed = parse_recent_sec_filings(recent, days_8k=days_8k, days_shelf=days_shelf)
        # Solo devolvemos si hay algun evento relevante (ahorra tokens)
        if parsed["recent_8k_events"] or parsed["recent_offerings"] or parsed["critical_8k_flags"]:
            return parsed
        return None
    except Exception as exc:
        logger.debug("SEC submissions %s failed: %s", ticker, exc)
        return None
