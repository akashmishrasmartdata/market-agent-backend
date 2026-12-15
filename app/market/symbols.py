"""
Names people use -> Yahoo-style symbols. Indices, commodities and currencies have fixed aliases; any company is found
with Yahoo's search (NSE first, then BSE). NSE shares end in .NS (BSE .BO), MCX futures in .MCX, NSE currency futures
in .CDS (those two exist only with Upstox).

With Upstox (UPSTOX_ACCESS_TOKEN) the system covers Indian markets only: NSE, BSE, MCX and NSE currency futures. Prices
abroad (US shares, S&P 500, COMEX, Brent) are refused, not shown.

The default watchlist is a starting point the owner edits in the agent's design; it is NOT a maintained copy of the
Nifty 50 constituents (those change twice a year).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .. import config

# alias (lower case) -> (symbol, display name, kind)
ALIASES: Dict[str, tuple] = {
    "nifty": ("^NSEI", "Nifty 50", "index"),
    "nifty 50": ("^NSEI", "Nifty 50", "index"),
    "nifty50": ("^NSEI", "Nifty 50", "index"),
    "bank nifty": ("^NSEBANK", "Nifty Bank", "index"),
    "banknifty": ("^NSEBANK", "Nifty Bank", "index"),
    "nifty bank": ("^NSEBANK", "Nifty Bank", "index"),
    "nifty it": ("^CNXIT", "Nifty IT", "index"),
    "sensex": ("^BSESN", "BSE Sensex", "index"),
    "india vix": ("^INDIAVIX", "India VIX", "index"),
    "vix": ("^INDIAVIX", "India VIX", "index"),
    "gold": ("GC=F", "Gold futures (COMEX)", "commodity"),
    "comex gold": ("GC=F", "Gold futures (COMEX)", "commodity"),
    "international gold": ("GC=F", "Gold futures (COMEX)", "commodity"),
    "silver": ("SI=F", "Silver futures (COMEX)", "commodity"),
    "comex silver": ("SI=F", "Silver futures (COMEX)", "commodity"),
    "crude": ("BZ=F", "Brent crude futures", "commodity"),
    "crude oil": ("BZ=F", "Brent crude futures", "commodity"),
    "brent": ("BZ=F", "Brent crude futures", "commodity"),
    "wti": ("CL=F", "WTI crude futures", "commodity"),
    "gold etf": ("GOLDBEES.NS", "Nippon India Gold ETF (GOLDBEES, INR)", "etf"),
    "silver etf": ("SILVERBEES.NS", "Nippon India Silver ETF (SILVERBEES, INR)", "etf"),
    "usdinr": ("INR=X", "USD/INR", "currency"),
    "usd inr": ("INR=X", "USD/INR", "currency"),
    "rupee": ("INR=X", "USD/INR", "currency"),
    "dollar rupee": ("INR=X", "USD/INR", "currency"),
}

# Indian indices: symbol -> (Upstox instrument key, display name). Upstox carries them all; Yahoo knows only some (the
# made-up symbols such as ^NIFTYPVTBANK exist only here, so without Upstox they have no data).
INDICES: Dict[str, tuple] = {
    "^NSEI": ("NSE_INDEX|Nifty 50", "Nifty 50"),
    "^NSMIDCP": ("NSE_INDEX|Nifty Next 50", "Nifty Next 50"),
    "^CRSLDX": ("NSE_INDEX|Nifty 500", "Nifty 500"),
    "^NIFTYMID100": ("NSE_INDEX|NIFTY MIDCAP 100", "Nifty Midcap 100"),
    "^NIFTYSML100": ("NSE_INDEX|NIFTY SMLCAP 100", "Nifty Smallcap 100"),
    "^NSEBANK": ("NSE_INDEX|Nifty Bank", "Nifty Bank"),
    "^CNXFIN": ("NSE_INDEX|Nifty Fin Service", "Nifty Financial Services"),
    "^NIFTYPVTBANK": ("NSE_INDEX|Nifty Pvt Bank", "Nifty Private Bank"),
    "^CNXPSUBANK": ("NSE_INDEX|Nifty PSU Bank", "Nifty PSU Bank"),
    "^CNXIT": ("NSE_INDEX|Nifty IT", "Nifty IT"),
    "^CNXAUTO": ("NSE_INDEX|Nifty Auto", "Nifty Auto"),
    "^CNXPHARMA": ("NSE_INDEX|Nifty Pharma", "Nifty Pharma"),
    "^CNXFMCG": ("NSE_INDEX|Nifty FMCG", "Nifty FMCG"),
    "^CNXMETAL": ("NSE_INDEX|Nifty Metal", "Nifty Metal"),
    "^CNXENERGY": ("NSE_INDEX|Nifty Energy", "Nifty Energy"),
    "^CNXREALTY": ("NSE_INDEX|Nifty Realty", "Nifty Realty"),
    "^CNXINFRA": ("NSE_INDEX|Nifty Infra", "Nifty Infrastructure"),
    "^CNXMEDIA": ("NSE_INDEX|Nifty Media", "Nifty Media"),
    "^INDIAVIX": ("NSE_INDEX|India VIX", "India VIX"),
    "^BSESN": ("BSE_INDEX|SENSEX", "BSE Sensex"),
    "^BSEBANKEX": ("BSE_INDEX|BANKEX", "BSE Bankex"),
    "^BSE500": ("BSE_INDEX|BSE500", "BSE 500"),
    "^BSEMID150": ("BSE_INDEX|MID150", "BSE MidCap 150"),
    "^BSESML250": ("BSE_INDEX|SML250", "BSE SmallCap 250"),
}
for _sym, (_, _name) in INDICES.items():
    ALIASES.setdefault(_name.lower(), (_sym, _name, "index"))
for _key, _sym in {"finnifty": "^CNXFIN", "fin nifty": "^CNXFIN", "nifty fin service": "^CNXFIN", "nifty midcap": "^NIFTYMID100",
                   "midcap": "^NIFTYMID100", "nifty smallcap": "^NIFTYSML100", "smallcap": "^NIFTYSML100", "bankex": "^BSEBANKEX",
                   "nifty private bank": "^NIFTYPVTBANK", "nifty pvt bank": "^NIFTYPVTBANK", "nifty psu bank": "^CNXPSUBANK"}.items():
    ALIASES.setdefault(_key, (_sym, INDICES[_sym][1], "index"))

# Futures, from Upstox only: symbol -> (Upstox segment, underlying, display name, what the price is per). Each symbol is
# the nearest monthly contract, rolling to the next one after its last trading day (like GOLD1! on charting sites).
# MCX_FO = MCX commodities; NCD_FO = NSE currency futures (in rupees per unit of the other currency).
FUTURES: Dict[str, tuple] = {
    "GOLD.MCX": ("MCX_FO", "GOLD", "Gold futures (MCX)", "per 10 g"),
    "GOLDM.MCX": ("MCX_FO", "GOLDM", "Gold mini futures (MCX)", "per 10 g"),
    "SILVER.MCX": ("MCX_FO", "SILVER", "Silver futures (MCX)", "per kg"),
    "SILVERM.MCX": ("MCX_FO", "SILVERM", "Silver mini futures (MCX)", "per kg"),
    "CRUDEOIL.MCX": ("MCX_FO", "CRUDEOIL", "Crude oil futures (MCX)", "per barrel"),
    "NATURALGAS.MCX": ("MCX_FO", "NATURALGAS", "Natural gas futures (MCX)", "per mmBtu"),
    "COPPER.MCX": ("MCX_FO", "COPPER", "Copper futures (MCX)", "per kg"),
    "ZINC.MCX": ("MCX_FO", "ZINC", "Zinc futures (MCX)", "per kg"),
    "ALUMINIUM.MCX": ("MCX_FO", "ALUMINIUM", "Aluminium futures (MCX)", "per kg"),
    "LEAD.MCX": ("MCX_FO", "LEAD", "Lead futures (MCX)", "per kg"),
    "NICKEL.MCX": ("MCX_FO", "NICKEL", "Nickel futures (MCX)", "per kg"),
    "MENTHAOIL.MCX": ("MCX_FO", "MENTHAOIL", "Mentha oil futures (MCX)", "per kg"),
    "COTTON.MCX": ("MCX_FO", "COTTON", "Cotton futures (MCX)", "per bale"),
    "CARDAMOM.MCX": ("MCX_FO", "CARDAMOM", "Cardamom futures (MCX)", "per kg"),
    "USDINR.CDS": ("NCD_FO", "USDINR", "US dollar futures (NSE)", "per $1"),
    "EURINR.CDS": ("NCD_FO", "EURINR", "Euro futures (NSE)", "per €1"),
    "GBPINR.CDS": ("NCD_FO", "GBPINR", "British pound futures (NSE)", "per £1"),
    "JPYINR.CDS": ("NCD_FO", "JPYINR", "Japanese yen futures (NSE)", "per ¥100"),
}
for _sym, (_seg, _u, _name, _) in FUTURES.items():
    _kind = "currency" if _seg == "NCD_FO" else "commodity"
    _short = _name.split(" futures")[0].lower()
    _venue = "mcx" if _seg == "MCX_FO" else "nse"
    for _key in (f"{_venue} {_short}", f"{_short} {_venue}", f"{_u.lower()} {_venue}", f"{_venue} {_u.lower()}", _u.lower()):
        ALIASES.setdefault(_key, (_sym, _name, _kind))
for _key in ("zinc", "aluminium", "aluminum", "lead", "nickel", "mentha oil", "cotton", "cardamom", "gold mini", "silver mini"):
    _sym = {"aluminum": "ALUMINIUM.MCX", "mentha oil": "MENTHAOIL.MCX", "gold mini": "GOLDM.MCX", "silver mini": "SILVERM.MCX"}.get(_key, f"{_key.upper()}.MCX")
    ALIASES.setdefault(_key, (_sym, FUTURES[_sym][2], "commodity"))

# With Upstox the plain names mean the Indian price (MCX, NSE currency futures); without it they mean the price abroad.
INDIAN_ALIASES = {
    "gold": "GOLD.MCX", "silver": "SILVER.MCX", "crude": "CRUDEOIL.MCX", "crude oil": "CRUDEOIL.MCX", "natural gas": "NATURALGAS.MCX",
    "copper": "COPPER.MCX", "usdinr": "USDINR.CDS", "usd inr": "USDINR.CDS", "usd/inr": "USDINR.CDS", "rupee": "USDINR.CDS",
    "dollar": "USDINR.CDS", "dollar rupee": "USDINR.CDS", "us dollar": "USDINR.CDS", "eurinr": "EURINR.CDS", "euro": "EURINR.CDS",
    "gbpinr": "GBPINR.CDS", "pound": "GBPINR.CDS", "jpyinr": "JPYINR.CDS", "yen": "JPYINR.CDS",
}

# Futures carry only the current contract's history on Upstox (expired contracts are not given for MCX), too short for a
# full prediction; for gold and silver the NSE ETFs follow the Indian price with years of history.
FORECAST_INSTEAD = {"GOLD.MCX": "GOLDBEES.NS", "GOLDM.MCX": "GOLDBEES.NS", "SILVER.MCX": "SILVERBEES.NS", "SILVERM.MCX": "SILVERBEES.NS"}

NAMES_BY_SYMBOL = {sym: name for sym, name, _ in ALIASES.values()}
KIND_BY_SYMBOL = {sym: kind for sym, _, kind in ALIASES.values()}

DEFAULT_WATCHLIST = [
    "^NSEI", "^NSEBANK", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "SBIN.NS", "BHARTIARTL.NS",
    "ITC.NS", "LT.NS", "GOLDBEES.NS",
]



def macro_list() -> List[tuple]:
    """What the macro snapshot reads: Indian prices (with Upstox), else the same things from Yahoo."""
    if config.UPSTOX_ACCESS_TOKEN:
        return [
            ("^NSEI", "Nifty 50"), ("^BSESN", "BSE Sensex"), ("^INDIAVIX", "India VIX"), ("USDINR.CDS", "USD/INR (NSE futures)"),
            ("GOLD.MCX", "Gold (MCX)"), ("SILVER.MCX", "Silver (MCX)"), ("CRUDEOIL.MCX", "Crude oil (MCX)"),
        ]
    return [("^NSEI", "Nifty 50"), ("^INDIAVIX", "India VIX"), ("INR=X", "USD/INR"), ("BZ=F", "Brent crude"), ("GC=F", "Gold")]


def is_indian(symbol: str) -> bool:
    """Listed in India: NSE/BSE shares and ETFs, the Indian indices, MCX and NSE currency futures."""
    return symbol.endswith((".NS", ".BO")) or symbol in FUTURES or symbol in INDICES


def not_indian(text: str) -> str:
    return (
        f"{text} is not traded in India. This system shows Indian markets only: NSE and BSE shares, Indian indices, "
        "MCX commodities and NSE currency futures"
    )


def symbol_hint() -> str:
    """The symbols an agent design may use, for the builder."""
    if config.UPSTOX_ACCESS_TOKEN:
        return (
            "Symbols cover Indian markets only: NSE shares end in .NS (BSE .BO); Nifty 50 is ^NSEI, Bank Nifty ^NSEBANK, "
            "Sensex ^BSESN, India VIX ^INDIAVIX; MCX futures GOLD.MCX, SILVER.MCX, CRUDEOIL.MCX, NATURALGAS.MCX, COPPER.MCX; "
            "NSE currency futures USDINR.CDS, EURINR.CDS; gold/silver ETFs GOLDBEES.NS, SILVERBEES.NS (use these for gold "
            "and silver forecasts: futures have too little history). No US or other foreign markets."
        )
    return (
        "Symbols are Yahoo Finance symbols: NSE shares end in .NS, Nifty 50 is ^NSEI, Bank Nifty ^NSEBANK, Sensex ^BSESN, "
        "gold GC=F, silver SI=F, Brent BZ=F, gold ETF GOLDBEES.NS."
    )

# --- rupees ----------------------------------------------------------------------------------------------------------
# Every price is shown in rupees. A price quoted abroad is converted at each day's exchange rate (data.in_rupees), and
# gold, silver and crude get the units Indian markets quote them in (abroad they are per troy ounce and per barrel).
# These are international prices in rupees, not MCX prices: Indian prices also carry import duty and GST.
TROY_OUNCE_GRAMS = 31.1034768
INR_UNITS: Dict[str, tuple] = {
    "GC=F": (10 / TROY_OUNCE_GRAMS, "per 10 g"),
    "SI=F": (1000 / TROY_OUNCE_GRAMS, "per kg"),
    "BZ=F": (1.0, "per barrel"),
    "CL=F": (1.0, "per barrel"),
}
# Currencies Yahoo quotes in hundredths (London pence and the like): currency -> (currency, divide by).
SUBUNITS: Dict[str, tuple] = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ZAc": ("ZAR", 100.0), "ILA": ("ILS", 100.0)}


def is_points(symbol: str) -> bool:
    """Indices and yields (^...) are points or percent, not money: they get no currency and are never converted."""
    return symbol.startswith("^")


def fx_symbol(currency: str) -> str:
    """Yahoo's rupees-per-unit rate for a currency: INR=X is USD/INR; the others are XXXINR=X."""
    return "INR=X" if currency == "USD" else f"{currency}INR=X"


_TICKER = re.compile(r"^\^?[A-Z0-9&\-]{1,20}(\.(NS|BO|MCX|CDS)|=F|=X)?$")


def is_symbol(text: str) -> bool:
    return bool(_TICKER.match(text.strip()))


def alias(text: str, indian_only: bool = True) -> Optional[dict]:
    """A known name -> {symbol, name, kind}. With Upstox, a name of something abroad gives None (unless indian_only is
    False, to say why it is not shown)."""
    key = re.sub(r"\s+", " ", text.strip().lower())
    if config.UPSTOX_ACCESS_TOKEN and key in INDIAN_ALIASES:
        sym = INDIAN_ALIASES[key]
        return {"symbol": sym, "name": FUTURES[sym][2], "kind": kind_of(sym)}
    hit = ALIASES.get(key)
    if not hit or (indian_only and config.UPSTOX_ACCESS_TOKEN and not is_indian(hit[0])):
        return None
    return {"symbol": hit[0], "name": hit[1], "kind": hit[2]}


def local_matches(query: str, limit: int = 8) -> List[dict]:
    """Indices and futures whose name or code contains the query (Yahoo's search does not know MCX or NSE futures)."""
    q = query.strip().lower()
    if len(q) < 2:
        return []
    out = []
    for sym, (_, name) in INDICES.items():
        if q in name.lower() or q in sym.lower():
            out.append({"symbol": sym, "name": name, "exchange": "BSE" if INDICES[sym][0].startswith("BSE") else "NSE", "kind": "index"})
    for sym, (seg, u, name, _) in FUTURES.items():
        if q in name.lower() or q in u.lower():
            out.append({"symbol": sym, "name": name, "exchange": "MCX" if seg == "MCX_FO" else "NSE", "kind": kind_of(sym)})
    return out[:limit]


def kind_of(symbol: str) -> str:
    if symbol in KIND_BY_SYMBOL:
        return KIND_BY_SYMBOL[symbol]
    if symbol.startswith("^"):
        return "index"
    if symbol in FUTURES:
        return "currency" if FUTURES[symbol][0] == "NCD_FO" else "commodity"
    if symbol.endswith("=F"):
        return "commodity"
    if symbol.endswith("=X"):
        return "currency"
    return "stock"


def rank_quotes(quotes: List[dict]) -> List[dict]:
    """Yahoo search results, Indian listings first (NSE, then BSE), equities and indices before the rest."""

    def score(q: dict) -> tuple:
        sym = str(q.get("symbol", ""))
        exch = 0 if sym.endswith(".NS") else 1 if sym.endswith(".BO") else 2
        typ = 0 if q.get("quoteType") in ("EQUITY", "INDEX", "ETF") else 1
        return (exch, typ)

    out = []
    for q in sorted(quotes, key=score):
        sym = q.get("symbol")
        if not sym:
            continue
        out.append(
            {
                "symbol": sym,
                "name": q.get("longname") or q.get("shortname") or sym,
                "exchange": q.get("exchDisp") or q.get("exchange") or "",
                "kind": {"EQUITY": "stock", "INDEX": "index", "ETF": "etf", "FUTURE": "commodity", "CURRENCY": "currency"}.get(
                    q.get("quoteType", ""), str(q.get("quoteType", "")).lower()
                ),
            }
        )
    return out


# The Nifty 50 as published by NSE Indices (niftyindices.com, ind_nifty50list.csv) on 2026-12-11. It changes twice a
# year: the model validation uses today's members, so stocks that left the index are not in it (survivorship bias).
NIFTY50 = [
    f"{s}.NS"
    for s in (
        "ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BSE BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL CIPLA "
        "COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HINDALCO HINDUNILVR ICICIBANK ITC INFY "
        "INDIGO JSWSTEEL JIOFIN KOTAKBANK LT M&M MARUTI MAXHEALTH NTPC NESTLEIND ONGC POWERGRID RELIANCE SBILIFE "
        "SHRIRAMFIN SBIN SUNPHARMA TCS TATACONSUM TMPV TATASTEEL TECHM TITAN TRENT ULTRACEMCO"
    ).split()
]
