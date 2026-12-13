import json
import logging
import math
import os
import re
import sqlite3
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
from scipy.stats import norm

from app.data.instrument_loader import parse_expiry_info

logger = logging.getLogger(__name__)

WEEKDAY_ADJUSTMENTS = {
    "Wednesday": 350,
    "Thursday": 250,
    "Friday": 150,
    "Monday": 0,
    "Tuesday": -100,
    "Expiry": -100,
}

# SENSEX always uses ATM strike (nearest 100 multiple of spot) in OIPulse Mode
# regardless of weekday or expiry day (no day-based offset adjustments).
SENSEX_WEEKDAY_ADJUSTMENTS = {
    "Friday": 0,
    "Monday": 0,
    "Tuesday": 0,
    "Wednesday": 0,
    "Thursday": 0,
    "Expiry": 0,
}

# Reasonable spot/strike sanity bounds per index to prevent cross-index LTP leakage
# (e.g., SENSEX ~84,500 leaking into NIFTY ~25,900 contract/strike construction).
INDEX_SPOT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "NIFTY": (5_000.0, 50_000.0),
    "SENSEX": (45_000.0, 150_000.0),
    "BANKNIFTY": (20_000.0, 100_000.0),
    "FINNIFTY": (10_000.0, 50_000.0),
    "MIDCPNIFTY": (5_000.0, 30_000.0),
    "BANKEX": (25_000.0, 120_000.0),
}


def is_valid_spot_for_underlying(spot_or_strike: float, underlying: str = "NIFTY") -> bool:
    """Returns True if spot_or_strike lies within sane market bounds for the given index."""
    try:
        val = float(spot_or_strike)
    except Exception:
        return False
    if val <= 0.0:
        return False
    und = str(underlying or "NIFTY").strip().upper()
    bounds = INDEX_SPOT_BOUNDS.get(und)
    if bounds is None:
        return True
    lo, hi = bounds
    return lo <= val <= hi


def is_nifty_expiry_day(
    check_date: Union[date, datetime, str],
    underlying: str = "NIFTY",
    available_expiries: Optional[List[str]] = None,
) -> bool:
    """
    Verifies daily whether check_date is the expiry day for the underlying index.
    Accurately accounts for holiday preponements:
    - Normal weekly expiry for NIFTY / FINNIFTY is Tuesday.
    - If Tuesday (or the normal expiry day) is an NSE trading holiday,
      the expiry is preponed to the preceding business day (typically Monday).
    - Checks DEFAULT_INDEX_EXPIRIES, nearest resolved expiry, and NSE holiday calendar.
    """
    if isinstance(check_date, str):
        for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y"):
            try:
                check_date = datetime.strptime(check_date.strip(), fmt).date()
                break
            except Exception:
                pass
    if isinstance(check_date, datetime):
        check_date = check_date.date()
    if not isinstance(check_date, date):
        return False

    und = str(underlying).strip().upper()

    # 1. Check against available or default configured expiries
    exp_list = available_expiries
    if not exp_list:
        try:
            from app.data.instrument_loader import DEFAULT_INDEX_EXPIRIES
            exp_list = DEFAULT_INDEX_EXPIRIES.get(und, [])
        except Exception:
            exp_list = []

    check_str_iso = check_date.strftime("%Y-%m-%d")
    check_str_disp = check_date.strftime("%d-%b-%Y").upper()
    for e in exp_list:
        e_clean = str(e).strip().upper()
        if e_clean in (check_str_iso, check_str_disp):
            return True

    # 2. Check if tomorrow is a holiday and normal weekly expiry would fall tomorrow
    try:
        from app.data.instrument_loader import NSE_HOLIDAYS_2026
        # If today is Monday (weekday 0) and Tuesday (check_date + 1 day) is an exchange holiday:
        tue_date = check_date + timedelta(days=1)
        if check_date.weekday() == 0 and (tue_date.strftime("%Y-%m-%d") in NSE_HOLIDAYS_2026 or tue_date in NSE_HOLIDAYS_2026):
            return True
    except Exception:
        pass

    # 3. Check resolve_nearest_expiry_date
    try:
        nearest_dt, _ = resolve_nearest_expiry_date(check_date, underlying=und, available_expiries=exp_list)
        if nearest_dt == check_date:
            return True
    except Exception:
        pass

    # 4. Standard weekly expiry (Thursday for SENSEX, Tuesday for NIFTY/FINNIFTY) if not a holiday
    target_exp_weekday = 3 if und == "SENSEX" else 1
    if check_date.weekday() == target_exp_weekday:
        try:
            from app.data.instrument_loader import NSE_HOLIDAYS_2026
            if check_date.strftime("%Y-%m-%d") not in NSE_HOLIDAYS_2026 and check_date not in NSE_HOLIDAYS_2026:
                return True
        except Exception:
            return True

    return False


def calculate_oipulse_strike_and_type(
    ltp: float,
    current_day: str,
    oi_strength: float,
    underlying: str = "NIFTY",
    ce_strength: float = 20.0,
    pe_strength: float = -20.0,
    is_expiry: Optional[bool] = None,
    candle_date: Optional[date] = None,
) -> Tuple[Optional[int], str]:
    """
    Implements OIPulse Strike and Option Type Resolution:
    1. Calculate lower bound based on underlying strike step:
       - NIFTY / FINNIFTY: 50 points -> ((int(LTP) - 1) // 50) * 50 + 1
       - BANKNIFTY: 100 points -> ((int(LTP) - 1) // 100) * 100 + 1
       - MIDCPNIFTY: 25 points -> ((int(LTP) - 1) // 25) * 25 + 1
    2. Adjust based on weekday or Expiry Day:
       Wednesday: +350, Thursday: +250, Friday: +150, Monday: 0, Tuesday: -100
       Expiry Day (Tuesday, or preponed holiday expiry like Monday when Tue is holiday): -100
    3. Signal based on OIStrength:
       > ce_strength  -> CE: strike = previous_bound + adjustment - 1
       < pe_strength  -> PE: strike = previous_bound - adjustment - 1
       otherwise -> No Signal
    """
    if ltp is None or oi_strength is None:
        return None, "No Signal"

    # Verify whether today is Expiry Day
    if is_expiry is None and candle_date is not None:
        is_expiry = is_nifty_expiry_day(candle_date, underlying)

    day_clean = current_day.strip().capitalize() if current_day else "Monday"

    # Step 1: Calculate lower bound
    und = underlying.strip().upper()
    if not is_valid_spot_for_underlying(float(ltp), und):
        logger.warning(
            "Rejected out-of-range spot LTP %.2f for underlying %s (cross-index guard).",
            float(ltp), und,
        )
        return None, "No Signal"
    step = 100 if und in ("BANKNIFTY", "SENSEX") else (25 if und == "MIDCPNIFTY" else 50)
    previous_bound = ((int(float(ltp)) - 1) // step) * step + 1

    # Step 2 & 3: Determine optionTypeResult
    if oi_strength > ce_strength:
        option_type = "CE"
    elif oi_strength < pe_strength:
        option_type = "PE"
    else:
        option_type = "No Signal"

    # SENSEX in OIPulse Mode: ALWAYS use rolling ATM strike based on SENSEX spot price
    # (nearest 100-point multiple) for CE/PE according to OI strength — never apply day-of-week
    # or expiry-day offset adjustments.
    if und == "SENSEX":
        if option_type in ("CE", "PE"):
            return get_sensex_atm_strike(float(ltp)), option_type
        return None, "No Signal"

    # Step 4: Determine adjustment based on Expiry Day or Weekday
    adj_table = WEEKDAY_ADJUSTMENTS
    default_exp_day = "Tuesday"
    if is_expiry or day_clean in ("Expiry", default_exp_day):
        adjustment = -100
    elif day_clean in adj_table:
        adjustment = adj_table[day_clean]
    else:
        logger.debug("Day '%s' not in Monday-Friday adjustments", current_day)
        return None, "No Signal"

    # Step 5: Calculate strike and ensure valid strike step multiple (e.g. 100 for SENSEX/BANKNIFTY)
    if option_type == "CE":
        raw_strike = int(previous_bound + adjustment - 1)
        strike = int(round(raw_strike / step) * step) if (raw_strike % step != 0) else raw_strike
    elif option_type == "PE":
        raw_strike = int(previous_bound - adjustment - 1)
        strike = int(round(raw_strike / step) * step) if (raw_strike % step != 0) else raw_strike
    else:
        strike = None

    return strike, option_type


def resolve_dual_ce_pe_watchlist(
    ltp: float,
    underlying: str = "NIFTY",
    candle_date: Optional[Union[date, datetime]] = None,
    current_day: Optional[str] = None,
    available_expiries: Optional[List[str]] = None,
    is_expiry: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Resolves BOTH CE and PE option watchlist contracts simultaneously w.r.t.
    the current weekday / expiry-day adjustment and underlying spot LTP,
    regardless of OI Strength direction or neutral band.

    Day adjustments for NIFTY / BANKNIFTY / FINNIFTY / MIDCPNIFTY:
      - Wednesday: +350 (e.g. NIFTY 26000 -> 26350 CE & 25650 PE)
      - Thursday:  +250 (e.g. NIFTY 26000 -> 26250 CE & 25750 PE)
      - Friday:    +150 (e.g. NIFTY 26000 -> 26150 CE & 25850 PE)
      - Monday:       0 (e.g. NIFTY 26000 -> 26000 CE & 26000 PE)
      - Tuesday / Expiry Day: -100 (e.g. NIFTY 26000 -> 25900 CE & 26100 PE)

    For SENSEX: always uses ATM 100-point multiple (adjustment = 0) for both CE and PE.
    """
    und = str(underlying or "NIFTY").strip().upper()
    if candle_date is None:
        c_date = date.today()
    elif isinstance(candle_date, datetime):
        c_date = candle_date.date()
    else:
        c_date = candle_date

    day_clean = str(current_day or c_date.strftime("%A")).strip().capitalize()
    if day_clean in ("Saturday", "Sunday"):
        day_clean = "Friday"

    if is_expiry is None:
        is_expiry = is_nifty_expiry_day(c_date, underlying=und, available_expiries=available_expiries)

    expiry_date, (expiry_display, expiry_code) = resolve_nearest_expiry_date(
        c_date, underlying=und, available_expiries=available_expiries
    )

    spot_val = float(ltp or 0.0)
    if spot_val <= 0.0 or not is_valid_spot_for_underlying(spot_val, und):
        if spot_val > 0.0:
            logger.warning(
                "Rejected out-of-range spot LTP %.2f for dual CE/PE watchlist on %s (cross-index guard).",
                spot_val, und,
            )
        return {
            "underlying": und,
            "ltp": 0.0,
            "weekday": day_clean,
            "is_expiry_day": bool(is_expiry),
            "adjustment": 0,
            "expiry_date": expiry_date,
            "expiry_display": expiry_display,
            "expiry_code": expiry_code,
            "ce_strike": None,
            "pe_strike": None,
            "ce_symbol": None,
            "pe_symbol": None,
            "ce_valid": False,
            "pe_valid": False,
        }

    if und == "SENSEX":
        adjustment = 0
        atm_strike = get_sensex_atm_strike(spot_val)
        ce_strike = atm_strike
        pe_strike = atm_strike
    else:
        step = 100 if und == "BANKNIFTY" else (25 if und == "MIDCPNIFTY" else 50)
        if is_expiry or day_clean in ("Expiry", "Tuesday"):
            adjustment = -100
        else:
            adjustment = WEEKDAY_ADJUSTMENTS.get(day_clean, 0)

        # Base strike aligned to step multiple (e.g. NIFTY 26000 -> 26000, 26025 -> 26000)
        base_strike = (int(spot_val) // step) * step
        raw_ce = int(base_strike + adjustment)
        raw_pe = int(base_strike - adjustment)
        ce_strike = int(round(raw_ce / step) * step) if (raw_ce % step != 0) else raw_ce
        pe_strike = int(round(raw_pe / step) * step) if (raw_pe % step != 0) else raw_pe

    ce_cand = f"{und}{expiry_code}{ce_strike}CE"
    pe_cand = f"{und}{expiry_code}{pe_strike}PE"
    ce_valid, _ = validate_oipulse_contract_symbol(ce_cand, underlying=und)
    pe_valid, _ = validate_oipulse_contract_symbol(pe_cand, underlying=und)

    return {
        "underlying": und,
        "ltp": spot_val,
        "weekday": day_clean,
        "is_expiry_day": bool(is_expiry),
        "adjustment": adjustment,
        "expiry_date": expiry_date,
        "expiry_display": expiry_display,
        "expiry_code": expiry_code,
        "ce_strike": ce_strike if ce_valid else None,
        "pe_strike": pe_strike if pe_valid else None,
        "ce_symbol": ce_cand if ce_valid else None,
        "pe_symbol": pe_cand if pe_valid else None,
        "ce_valid": ce_valid,
        "pe_valid": pe_valid,
    }


def resolve_nearest_expiry(
    candle_date: date,
    underlying: str = "NIFTY",
    available_expiries: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """
    Resolves the nearest upcoming weekly Tuesday expiry for a given date.
    Returns (display_dt, sym_code), e.g. ("01-SEP-2026", "26S01").
    Every week Tuesday is expiry day:
    - September 2026: 01-Sep, 08-Sep, 15-Sep, 22-Sep, 29-Sep
    """
    _, info = resolve_nearest_expiry_date(
        candle_date, underlying=underlying, available_expiries=available_expiries
    )
    return info


def resolve_nearest_expiry_date(
    candle_date: date,
    underlying: str = "NIFTY",
    available_expiries: Optional[List[str]] = None,
) -> Tuple[date, Tuple[str, str]]:
    """
    Resolves the nearest upcoming weekly Tuesday expiry for a given date.
    Returns (expiry_date, (display_dt, sym_code)).
    """
    # 1. If list of available expiries not provided, check DEFAULT_INDEX_EXPIRIES
    was_explicit = bool(available_expiries)
    if not available_expiries:
        try:
            from app.data.instrument_loader import DEFAULT_INDEX_EXPIRIES
            available_expiries = DEFAULT_INDEX_EXPIRIES.get(str(underlying).upper(), [])
        except Exception:
            available_expiries = []

    # If list of available expiries provided or resolved from default, search for earliest >= candle_date
    if available_expiries:
        valid_expiries = []
        for exp in available_expiries:
            exp_clean = str(exp).strip()
            exp_dt = None
            for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y"):
                try:
                    exp_dt = datetime.strptime(exp_clean, fmt).date()
                    break
                except Exception:
                    pass
            if exp_dt and exp_dt >= candle_date:
                valid_expiries.append((exp_dt, exp_clean))

        if valid_expiries:
            valid_expiries.sort(key=lambda x: x[0])
            best_dt, best_str = valid_expiries[0]
            if not was_explicit and (best_dt - candle_date).days > 8:
                pass  # Fall through to regular weekly calculation
            else:
                return best_dt, parse_expiry_info(best_str)

    # 2. Weekly expiry calculation (Thursday for SENSEX, Tuesday for NIFTY/FINNIFTY):
    weekday = candle_date.weekday()
    target_exp_weekday = 3 if str(underlying).strip().upper() == "SENSEX" else 1
    if weekday <= target_exp_weekday:
        days_ahead = target_exp_weekday - weekday
    else:
        days_ahead = 7 + target_exp_weekday - weekday

    exp_dt = candle_date + timedelta(days=days_ahead)

    # Check if target Tuesday is an exchange holiday; if so, prepone to Monday (or previous business day)
    try:
        from app.data.instrument_loader import NSE_HOLIDAYS_2026
        if exp_dt.strftime("%Y-%m-%d") in NSE_HOLIDAYS_2026 or exp_dt in NSE_HOLIDAYS_2026:
            preponed_dt = exp_dt - timedelta(days=1)
            if candle_date <= preponed_dt:
                exp_dt = preponed_dt
    except Exception:
        pass

    exp_str = exp_dt.strftime("%d-%b-%Y").upper()
    return exp_dt, parse_expiry_info(exp_str)


def get_sensex_atm_strike(spot_price: float) -> int:
    """Calculates ATM strike for SENSEX using 100 strike interval."""
    if not spot_price or spot_price <= 0:
        return 80000
    return int(round(float(spot_price) / 100.0) * 100)


def fetch_sensex_rolling_expiries(candle_date: Optional[Union[date, datetime]] = None, count: int = 6) -> List[str]:
    """Generates rolling weekly Thursday expiries for SENSEX."""
    if not candle_date:
        candle_date = date.today()
    elif isinstance(candle_date, datetime):
        candle_date = candle_date.date()

    thursdays = []
    curr = candle_date
    while len(thursdays) < count:
        days_to_thu = (3 - curr.weekday()) % 7
        thu = curr + timedelta(days=days_to_thu)
        try:
            from app.data.instrument_loader import NSE_HOLIDAYS_2026
            if thu.strftime("%Y-%m-%d") in NSE_HOLIDAYS_2026 or thu in NSE_HOLIDAYS_2026:
                preponed = thu - timedelta(days=1)
                if preponed >= candle_date:
                    thu = preponed
        except Exception:
            pass
        exp_str = thu.strftime("%d-%b-%Y").upper()
        if exp_str not in thursdays:
            thursdays.append(exp_str)
        curr = thu + timedelta(days=1)
    return thursdays


def resolve_sensex_atm_contract(
    spot_price: float,
    option_type: str = "CE",
    candle_date: Optional[Union[date, datetime]] = None,
) -> Tuple[Optional[str], int, str]:
    """
    Constructs active SENSEX ATM option contract symbol.
    Returns (contract_symbol, strike, expiry_display), e.g. ("SENSEX26D0379800CE", 79800, "03-DEC-2026").
    """
    if not candle_date:
        candle_date = date.today()
    elif isinstance(candle_date, datetime):
        candle_date = candle_date.date()

    strike = get_sensex_atm_strike(spot_price)
    opt = str(option_type).strip().upper()
    if opt not in ("CE", "PE"):
        opt = "CE"

    exp_dt, (exp_display, exp_code) = resolve_nearest_expiry_date(candle_date, underlying="SENSEX")
    symbol = f"SENSEX{exp_code}{strike}{opt}"
    return symbol, strike, exp_display


def validate_oipulse_contract_symbol(
    symbol: str, underlying: str = "NIFTY"
) -> Tuple[bool, str]:
    """
    Validates dynamically constructed contract symbol:
    - Symbol string is non-empty
    - Starts with underlying (e.g. NIFTY, BANKNIFTY)
    - Ends with CE or PE
    - Strike price is positive integer and matches strike step
    - Expiry code is formatted properly
    """
    if not symbol or not isinstance(symbol, str):
        return False, "Empty or invalid contract symbol"

    und = underlying.strip().upper()
    sym = symbol.strip().upper()

    if not sym.startswith(und):
        return False, f"Symbol '{sym}' does not start with underlying '{und}'"

    if not (sym.endswith("CE") or sym.endswith("PE")):
        return False, f"Symbol '{sym}' must end with 'CE' or 'PE'"

    rem = sym[len(und):-2]  # e.g., '26S0124000', '26D0383600', or '26SEP22900'

    # Standard compact NSE/BSE expiry code is 5 characters (e.g. 26OCT, 26S01, 26D03).
    # Parse expiry prefix first so weekly day digits (like '03' in '26D03') are never merged into strike!
    if len(rem) > 5 and rem[:5].isalnum() and rem[5:].isdigit():
        expiry_code = rem[:5]
        strike_str = rem[5:]
    else:
        match = re.search(r"(\d{4,6})$", rem)
        if not match:
            return False, f"Unable to extract strike price from symbol '{sym}'"
        strike_str = match.group(1)
        expiry_code = rem[:-len(strike_str)]

    strike = int(strike_str)
    step = 100 if und in ("BANKNIFTY", "SENSEX") else (25 if und == "MIDCPNIFTY" else 50)
    if strike <= 0 or strike % step != 0:
        return False, f"Strike {strike} is not a valid multiple of {step} for {und}"
    if not is_valid_spot_for_underlying(float(strike), und):
        return False, f"Strike {strike} is out of valid range for {und} (possible cross-index pollution)"

    if len(expiry_code) < 4:
        return False, f"Invalid expiry code '{expiry_code}' in symbol '{sym}'"

    return True, f"Valid contract symbol: {sym}"


def parse_oipulse_contract_symbol(
    symbol: str, underlying: str = "NIFTY"
) -> Optional[Dict[str, Any]]:
    """
    Parses a constructed contract symbol (e.g. 'NIFTY26OCT22400PE' or 'NIFTY26S0124000CE')
    into its components: underlying, expiry_code, strike, and option_type (CE/PE).
    """
    if not symbol or not isinstance(symbol, str):
        return None
    und = underlying.strip().upper()
    sym = symbol.strip().upper()
    if not sym.startswith(und):
        for idx in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"):
            if sym.startswith(idx):
                und = idx
                break
        else:
            return None
    if not (sym.endswith("CE") or sym.endswith("PE")):
        return None
    opt_type = sym[-2:]
    rem = sym[len(und):-2]
    step = 100 if und in ("BANKNIFTY", "SENSEX") else (25 if und == "MIDCPNIFTY" else 50)

    # Standard compact NSE expiry code is 5 characters (e.g. 26OCT, 26S01, 26O19)
    if len(rem) > 5 and rem[:5].isalnum() and rem[5:].isdigit() and (int(rem[5:]) % step == 0):
        strike = int(rem[5:])
        expiry_code = rem[:5]
    else:
        match = re.search(r"(\d{4,6})$", rem)
        if not match:
            return None
        strike_str = match.group(1)
        strike = int(strike_str)
        expiry_code = rem[:-len(strike_str)]

    return {
        "underlying": und,
        "symbol": sym,
        "expiry_code": expiry_code,
        "strike": strike,
        "option_type": opt_type,
    }




_OPTION_MARKET_CACHE: Dict[str, Dict[datetime, Dict[str, float]]] = {}
_OPTION_DF_CACHE: Dict[str, pd.DataFrame] = {}
_OPTION_BROKER_FETCH_ATTEMPTED: set = set()


def _parse_contract_expiry_date(contract_symbol: str) -> Optional[date]:
    """Extracts the contract expiry date from a compact NIFTY/SENSEX option symbol, if possible."""
    sym = str(contract_symbol or "").strip().upper().replace(" ", "")
    # Weekly format: NIFTY26D0825200PE or SENSEX26D1083300CE -> YY + month_char + DD
    m_wk = re.match(r"^[A-Z]+(\d{2})([1-9OND])(\d{2})\d+(?:CE|PE)$", sym)
    if m_wk:
        yy = 2000 + int(m_wk.group(1))
        mc = m_wk.group(2)
        dd = int(m_wk.group(3))
        month_map = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "O": 10, "N": 11, "D": 12}
        mm = month_map.get(mc)
        if mm:
            try:
                return date(yy, mm, dd)
            except Exception:
                return None
    # Monthly format: NIFTY26DEC25200PE -> assume end of that month
    m_mo = re.match(r"^[A-Z]+(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d+(?:CE|PE)$", sym)
    if m_mo:
        yy = 2000 + int(m_mo.group(1))
        mo_map = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
        mm = mo_map.get(m_mo.group(2))
        if mm:
            try:
                next_mo = date(yy + (1 if mm == 12 else 0), 1 if mm == 12 else mm + 1, 1)
                return next_mo - timedelta(days=1)
            except Exception:
                return None
    return None


def _normalize_option_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes an option OHLCV DataFrame to naive sorted 1-minute rows within market hours."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"])
    if out.empty:
        return out
    if out["timestamp"].dt.tz is not None:
        out["timestamp"] = out["timestamp"].dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
        else:
            out[col] = 0.0
    out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return out


def _index_option_df_to_cache(cache_key: str, df: Optional[pd.DataFrame]) -> None:
    """Indexes a normalized option OHLCV DataFrame into both DataFrame and minute-dict caches."""
    dt_map: Dict[datetime, Dict[str, float]] = {}
    if df is not None and not df.empty:
        _OPTION_DF_CACHE[cache_key] = df
        for _, row in df.iterrows():
            ts_val = row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"]
            norm_ts = ts_val.replace(second=0, microsecond=0)
            dt_map[norm_ts] = {
                "open": float(row.get("open", 0.0)),
                "high": float(row.get("high", 0.0)),
                "low": float(row.get("low", 0.0)),
                "close": float(row.get("close", 0.0)),
                "volume": float(row.get("volume", 0.0)),
            }
    _OPTION_MARKET_CACHE[cache_key] = dt_map


def get_option_market_dataframe(
    contract_symbol: str,
    target_date: Optional[date] = None,
    timeframe_minutes: int = 1,
    auto_fetch_broker: bool = True,
) -> Optional[pd.DataFrame]:
    """
    Loads the real historical 1-minute OHLCV DataFrame for an option contract symbol:
      1. Checks in-memory cache and local CSV cache (`data/<symbol>_1m.csv`).
      2. If `target_date` is missing from local CSV AND the contract is not yet expired,
         automatically fetches real broker historical candles from Angel One SmartAPI
         and persists/merges them to `data/<symbol>_1m.csv` for permanent reuse.
    Returns normalized DataFrame (sorted ascending by naive timestamp), or None if unavailable.
    """
    if not contract_symbol:
        return None

    sym_clean = str(contract_symbol).strip().upper().replace(" ", "")
    cache_key = f"{sym_clean}_{timeframe_minutes}"

    # 1. Load from disk into cache on first lookup
    if cache_key not in _OPTION_MARKET_CACHE:
        sym_lower = sym_clean.lower()
        possible_paths = [
            os.path.join("data", f"{sym_lower}_{timeframe_minutes}m.csv"),
            os.path.join("data", f"{sym_lower}_1m.csv"),
            os.path.join("data", f"{sym_lower}_5m.csv"),
            os.path.join("data", f"{sym_lower}.csv"),
            os.path.join("data", "options", f"{sym_clean}.csv"),
            os.path.join("data", "options", f"{sym_lower}.csv"),
            os.path.join("data", "options", f"{sym_lower}_{timeframe_minutes}m.csv"),
        ]
        loaded_df = None
        for p in possible_paths:
            if os.path.exists(p):
                try:
                    df = pd.read_csv(p)
                    if not df.empty and "timestamp" in df.columns:
                        loaded_df = _normalize_option_df(df)
                        break
                except Exception:
                    pass
        _index_option_df_to_cache(cache_key, loaded_df)

    existing_df = _OPTION_DF_CACHE.get(cache_key)

    # Check if target_date is already covered in existing_df
    has_target_date = False
    if existing_df is not None and not existing_df.empty:
        if target_date is None:
            has_target_date = True
        else:
            t_d = target_date.date() if isinstance(target_date, datetime) else target_date
            has_target_date = bool((existing_df["timestamp"].dt.date == t_d).any())

    # 2. Auto-fetch real broker candles from Angel One SmartAPI when date is missing & contract is unexpired
    if (
        auto_fetch_broker
        and not has_target_date
        and target_date is not None
        and not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        t_d = target_date.date() if isinstance(target_date, datetime) else target_date
        attempt_key = (sym_clean, t_d, timeframe_minutes)
        exp_dt = _parse_contract_expiry_date(sym_clean)
        # Only query broker API for active (unexpired) contracts — Angel One removes expired scrips
        is_unexpired = (exp_dt is None) or (exp_dt >= date.today())
        if attempt_key not in _OPTION_BROKER_FETCH_ATTEMPTED and is_unexpired:
            _OPTION_BROKER_FETCH_ATTEMPTED.add(attempt_key)
            try:
                from app.gateways.gateway_factory import get_gateway
                gw = get_gateway("ANGELONE_SEETHA")
                if gw and (gw.is_connected() or gw.ensure_authenticated()):
                    # Fetch a small multi-day window ending at min(today, exp_dt) so nearby dates cache in one call
                    fetch_start = t_d
                    fetch_end = min(date.today(), exp_dt) if exp_dt else date.today()
                    if fetch_end < fetch_start:
                        fetch_end = fetch_start
                    df_broker = gw.fetch_historical_candles(
                        symbol=sym_clean,
                        instrument_key="",
                        timeframe_minutes=timeframe_minutes,
                        start_date=fetch_start,
                        end_date=fetch_end,
                    )
                    if df_broker is not None and not df_broker.empty and "timestamp" in df_broker.columns:
                        df_new = _normalize_option_df(df_broker)
                        if not df_new.empty:
                            if existing_df is not None and not existing_df.empty:
                                merged = pd.concat([existing_df, df_new], ignore_index=True)
                                merged = _normalize_option_df(merged)
                            else:
                                merged = df_new
                            # Persist merged real broker candles permanently to data/<sym>_1m.csv
                            try:
                                os.makedirs("data", exist_ok=True)
                                save_path = os.path.join("data", f"{sym_clean.lower()}_{timeframe_minutes}m.csv")
                                merged.to_csv(save_path, index=False)
                                logger.info(
                                    "Cached %d real broker %dm candles for %s -> %s",
                                    len(merged), timeframe_minutes, sym_clean, save_path,
                                )
                            except Exception as save_err:
                                logger.debug("Could not persist option CSV for %s: %s", sym_clean, save_err)
                            _index_option_df_to_cache(cache_key, merged)
                            existing_df = merged
            except Exception as brk_err:
                logger.debug("Broker historical option fetch skipped for %s (%s): %s", sym_clean, t_d, brk_err)

    return existing_df if (existing_df is not None and not existing_df.empty) else None


def get_option_market_candle(
    contract_symbol: str,
    candle_dt: Any,
    timeframe_minutes: int = 1,
    auto_fetch_broker: bool = True,
) -> Optional[Dict[str, float]]:
    """
    Retrieves live / actual market candle for the contract at the specified datetime.
    Automatically fetches and caches real broker candles from Angel One SmartAPI when
    missing locally for unexpired contracts.
    Returns dict with keys: open, high, low, close, volume or None if not found.
    """
    if not contract_symbol:
        return None

    if isinstance(candle_dt, str):
        try:
            candle_dt = pd.to_datetime(candle_dt)
        except Exception:
            return None
    if hasattr(candle_dt, "to_pydatetime"):
        candle_dt = candle_dt.to_pydatetime()
    if hasattr(candle_dt, "tzinfo") and candle_dt.tzinfo is not None:
        candle_dt = candle_dt.replace(tzinfo=None)

    target_d = candle_dt.date() if hasattr(candle_dt, "date") else None
    sym_clean = str(contract_symbol).strip().upper().replace(" ", "")
    cache_key = f"{sym_clean}_{timeframe_minutes}"

    # Ensure local CSV (and broker auto-fetch if missing target_date) is loaded
    dt_dict = _OPTION_MARKET_CACHE.get(cache_key)
    norm_dt = candle_dt.replace(second=0, microsecond=0)
    if dt_dict is None or (norm_dt not in dt_dict and auto_fetch_broker):
        get_option_market_dataframe(
            contract_symbol=sym_clean,
            target_date=target_d,
            timeframe_minutes=timeframe_minutes,
            auto_fetch_broker=auto_fetch_broker,
        )
        dt_dict = _OPTION_MARKET_CACHE.get(cache_key)

    if not dt_dict:
        return None

    if norm_dt in dt_dict:
        return dt_dict[norm_dt]

    # Look for candle within +/- 1 minute
    for delta_sec in (-60, 60):
        nearby_dt = norm_dt + timedelta(seconds=delta_sec)
        if nearby_dt in dt_dict:
            return dt_dict[nearby_dt]

    return None


def calculate_option_price(
    underlying_price: float,
    strike_price: float,
    option_type: str,
    candle_dt: datetime,
    expiry_dt: date,
    iv: float = 0.14,
    r: float = 0.07,
    contract_symbol: Optional[str] = None,
    use_market_data: bool = True,
    price_col: str = "close",
) -> float:
    """
    Calculates realistic option premium:
    1. First attempts to match with real live market data (actual option candles)
       for the appropriate strike and contract symbol.
    2. Falls back to realistic Black-Scholes formula when real market candles are not available.
    """
    if underlying_price is None or strike_price is None or strike_price <= 0:
        return 50.0

    # 1. Match with live market data if enabled
    if use_market_data:
        sym = contract_symbol
        if not sym and expiry_dt is not None:
            try:
                _, (_, exp_code) = resolve_nearest_expiry_date(
                    candle_dt.date() if hasattr(candle_dt, "date") else candle_dt,
                    underlying="NIFTY",
                )
                sym = f"NIFTY{exp_code}{int(strike_price)}{option_type}"
            except Exception:
                sym = None

        if sym:
            real_cand = get_option_market_candle(sym, candle_dt)
            if real_cand is not None and real_cand.get(price_col, 0.0) > 0:
                return round(float(real_cand[price_col]), 2)

    # 2. Black-Scholes formula fallback
    exp_datetime = datetime.combine(expiry_dt, datetime.min.time()).replace(hour=15, minute=30)
    if hasattr(candle_dt, "tzinfo") and candle_dt.tzinfo is not None:
        candle_dt = candle_dt.replace(tzinfo=None)
    time_diff = (exp_datetime - candle_dt).total_seconds()
    # Floor T at 1 minute to avoid negative or zero division near/after 15:30 on expiry day
    T = max(time_diff / (365.25 * 86400), 1 / (365.25 * 1440))
    S = float(underlying_price)
    K = float(strike_price)

    try:
        d1 = (math.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * math.sqrt(T))
        d2 = d1 - iv * math.sqrt(T)
        if option_type == "CE":
            price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return round(max(price, 0.5), 2)
    except Exception as e:
        logger.debug("BSM option pricing calculation error: %s", e)
        return round(max(abs(S - K), 0.5), 2)


def _has_valid_volume(df: Optional[pd.DataFrame]) -> bool:
    if df is None or df.empty or "volume" not in df.columns:
        return False
    vols = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    return bool((vols > 0.0).any())


def fetch_option_market_candles(
    contract_symbol: str,
    start_date: Any,
    end_date: Any,
    timeframe_minutes: int = 1,
    gateway: Optional[Any] = None,
    instrument_key: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """
    Retrieves market historical data / option chain candles for the contract:
    1. Check broker gateway (Kotak Neo historical candles) first when gateway is provided
    2. Check local cache (data/options/{symbol}.csv) if it has valid non-zero volume
    Returns DataFrame if found, else None.
    """
    # 1. Broker Gateway check (primary for live/intraday option candles with real volume)
    if gateway and hasattr(gateway, "fetch_historical_candles"):
        try:
            df_g = gateway.fetch_historical_candles(
                symbol=contract_symbol,
                instrument_key=instrument_key or contract_symbol,
                timeframe_minutes=timeframe_minutes,
                start_date=start_date,
                end_date=end_date,
            )
            if df_g is not None and not df_g.empty and _has_valid_volume(df_g):
                try:
                    sym_c = str(contract_symbol or "").lower().replace(" ", "").strip()
                    if sym_c and os.path.isdir("data"):
                        cache_p = os.path.join("data", f"{sym_c}_{timeframe_minutes}m.csv")
                        to_save = df_g.copy()
                        if os.path.exists(cache_p):
                            prev_df = pd.read_csv(cache_p)
                            if not prev_df.empty and _has_valid_volume(prev_df):
                                prev_df = prev_df[pd.to_numeric(prev_df["volume"], errors="coerce").fillna(0) > 0]
                                to_save = pd.concat([prev_df, to_save], ignore_index=True)
                                to_save["timestamp"] = pd.to_datetime(to_save["timestamp"])
                                to_save = to_save.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
                        to_save.to_csv(cache_p, index=False)
                except Exception:
                    pass
                return df_g
        except Exception as e:
            logger.debug("Gateway historical candles for %s note: %s", contract_symbol, e)

    # 2. Local options cache check
    sym_lower = str(contract_symbol or "").lower().strip()
    candidate_paths = [
        os.path.join("data", f"{sym_lower}_{timeframe_minutes}m.csv"),
        os.path.join("data", f"{sym_lower}_1m.csv"),
        os.path.join("data", f"{sym_lower}_5m.csv"),
        os.path.join("data", f"{sym_lower}.csv"),
        os.path.join("data", "options", f"{contract_symbol}.csv"),
        os.path.join("data", "options", f"{sym_lower}.csv"),
        os.path.join("data", "options", f"{sym_lower}_{timeframe_minutes}m.csv"),
    ]
    for local_path in candidate_paths:
        if os.path.exists(local_path):
            try:
                df = pd.read_csv(local_path)
                if not df.empty and "timestamp" in df.columns and _has_valid_volume(df):
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    return df
            except Exception as e:
                logger.debug("Error loading local option CSV %s: %s", local_path, e)

    return None


def build_option_candles_from_underlying(
    underlying_df: pd.DataFrame,
    strike_price: float,
    option_type: str,
    expiry_dt: date,
    iv: float = 0.14,
    r: float = 0.07,
) -> pd.DataFrame:
    """
    Synthesizes realistic option OHLC candles from underlying index candles using BSM pricing.
    Ensures valid high/low bounds and standard option volume.
    """
    if underlying_df is None or underlying_df.empty:
        return pd.DataFrame()

    rows = []
    for _, row in underlying_df.iterrows():
        ts = pd.to_datetime(row["timestamp"])
        cd_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.now()

        o_p = calculate_option_price(row["open"], strike_price, option_type, cd_dt, expiry_dt, iv, r)
        c_p = calculate_option_price(row["close"], strike_price, option_type, cd_dt, expiry_dt, iv, r)

        if option_type == "CE":
            h_p = calculate_option_price(row["high"], strike_price, option_type, cd_dt, expiry_dt, iv, r)
            l_p = calculate_option_price(row["low"], strike_price, option_type, cd_dt, expiry_dt, iv, r)
        else:
            h_p = calculate_option_price(row["low"], strike_price, option_type, cd_dt, expiry_dt, iv, r)
            l_p = calculate_option_price(row["high"], strike_price, option_type, cd_dt, expiry_dt, iv, r)

        real_high = max(h_p, o_p, c_p)
        real_low = max(0.5, min(l_p, o_p, c_p))
        raw_vol = float(row.get("volume", 0) or 0)
        if raw_vol <= 0 or raw_vol == 50000.0:
            move_pct = abs(c_p - o_p) / max(1.0, o_p)
            rng_pct = (real_high - real_low) / max(1.0, o_p)
            vol = int(round(50000.0 * (1.0 + move_pct * 15.0 + rng_pct * 5.0)))
        else:
            vol = int(raw_vol)

        rows.append({
            "timestamp": ts,
            "open": round(o_p, 2),
            "high": round(real_high, 2),
            "low": round(real_low, 2),
            "close": round(c_p, 2),
            "volume": vol,
        })

    return pd.DataFrame(rows)


def get_or_fetch_active_option_candles(
    contract_symbol: str,
    underlying_candles: Optional[pd.DataFrame] = None,
    gateway: Optional[Any] = None,
    timeframe_minutes: int = 1,
    start_date: Any = None,
    end_date: Any = None,
    underlying: str = "NIFTY",
    instrument_key: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """
    Retrieves or synthesizes live candles for the active option contract:
    1. Try broker gateway (Kotak Neo historical candles)
    2. Try local cache in data/options/{symbol}.csv or data/{symbol_lower}_{tf}m.csv
    3. Synthesize from underlying_candles using parsed strike & expiry
    """
    # 1. Gateway or local cache
    cached = fetch_option_market_candles(
        contract_symbol=contract_symbol,
        start_date=start_date,
        end_date=end_date,
        timeframe_minutes=timeframe_minutes,
        gateway=gateway,
        instrument_key=instrument_key,
    )
    if cached is not None and not cached.empty:
        return cached

    # Check local fallback patterns
    fb_paths = [
        os.path.join("data", f"{contract_symbol.lower()}_{timeframe_minutes}m.csv"),
        os.path.join("data", f"{contract_symbol.lower()}_5m.csv"),
        os.path.join("data", f"{contract_symbol.lower()}_1m.csv"),
    ]
    for p in fb_paths:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                if not df.empty and "timestamp" in df.columns and _has_valid_volume(df):
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    return df
            except Exception:
                pass

    # 2. Synthesize from underlying candles
    if underlying_candles is not None and not underlying_candles.empty:
        und_source = underlying_candles
        if str(underlying or "NIFTY").upper() == "NIFTY":
            try:
                med_c = float(pd.to_numeric(und_source["close"], errors="coerce").median())
                if med_c > 35000.0 and os.path.exists("data/nifty_spot_1m.csv"):
                    spot_df = pd.read_csv("data/nifty_spot_1m.csv")
                    if not spot_df.empty and "timestamp" in spot_df.columns:
                        spot_df["timestamp"] = pd.to_datetime(spot_df["timestamp"])
                        und_source = spot_df
            except Exception:
                pass
        parsed = parse_oipulse_contract_symbol(contract_symbol, underlying=underlying)
        if parsed:
            exp_dt, _ = resolve_nearest_expiry_date(
                und_source.iloc[-1]["timestamp"].date()
                if hasattr(und_source.iloc[-1]["timestamp"], "date")
                else datetime.now().date(),
                underlying=parsed["underlying"],
            )
            syn_df = build_option_candles_from_underlying(
                underlying_df=und_source,
                strike_price=float(parsed["strike"]),
                option_type=parsed["option_type"],
                expiry_dt=exp_dt,
            )
            if not syn_df.empty:
                return syn_df

    return None



def parse_strength_value(val) -> Optional[float]:
    """Parses raw strength string like '-109%', '+8%', '55%' to float."""
    if val is None:
        return None
    val_str = str(val).replace("%", "").replace("+", "").strip()
    try:
        return float(val_str)
    except Exception:
        return None


def get_oipulse_record_from_db(
    candle_dt: datetime, db_path: str = "data/backtest.db", underlying: str = "NIFTY"
) -> Tuple[Optional[float], Optional[float]]:
    """
    Queries the index-specific OI Pulse table in SQLite DB for matching Date and Time:
      - SENSEX -> `oi_strength_sensex` (LTP >= 50000)
      - NIFTY  -> `oi_strength` (LTP 10000..45000)
    Date in DB is formatted as DD-MM-YYYY (e.g. 01-09-2026).
    Time in DB is formatted as HH:MM:SS (e.g. 13:21:00).
    Returns (ltp, oi_strength).
    """
    if not os.path.exists(db_path):
        return None, None

    und = str(underlying or "NIFTY").strip().upper()
    is_sensex = (und == "SENSEX")
    table_name = "oi_strength_sensex" if is_sensex else "oi_strength"
    ltp_clause = (
        "CAST(LTP AS REAL) >= 50000.0"
        if is_sensex
        else ("CAST(LTP AS REAL) >= 10000.0 AND CAST(LTP AS REAL) <= 45000.0" if und == "NIFTY" else "CAST(LTP AS REAL) > 0")
    )

    date_str1 = candle_dt.strftime("%d-%m-%Y")
    date_str2 = candle_dt.strftime("%Y-%m-%d")
    time_str = candle_dt.strftime("%H:%M:%S")

    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        # Check table existence
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
        if not cur.fetchone():
            conn.close()
            return None, None

        # 1. Exact match on Date and Time
        cur.execute(
            f"SELECT LTP, Strength FROM {table_name} WHERE (Date = ? OR Date = ?) AND Time = ? AND {ltp_clause} LIMIT 1",
            (date_str1, date_str2, time_str),
        )
        row = cur.fetchone()

        # 2. Fallback to latest reading <= candle time on that date
        if not row:
            cur.execute(
                f"SELECT LTP, Strength FROM {table_name} WHERE (Date = ? OR Date = ?) AND Time <= ? AND {ltp_clause} ORDER BY Time DESC LIMIT 1",
                (date_str1, date_str2, time_str),
            )
            row = cur.fetchone()

        # 3. Fallback to first reading on that date
        if not row:
            cur.execute(
                f"SELECT LTP, Strength FROM {table_name} WHERE (Date = ? OR Date = ?) AND {ltp_clause} ORDER BY Time ASC LIMIT 1",
                (date_str1, date_str2),
            )
            row = cur.fetchone()

        conn.close()

        if row:
            ltp = float(row[0]) if row[0] is not None else None
            oi_strength = parse_strength_value(row[1])
            return ltp, oi_strength

    except Exception as e:
        logger.debug("Error reading %s from DB: %s", table_name, e)

    return None, None


def resolve_oipulse_option(
    underlying: str,
    candle_dt: datetime,
    db_path: str = "data/backtest.db",
    available_expiries: Optional[List[str]] = None,
    live_ltp: Optional[float] = None,
    live_strength: Optional[float] = None,
    ce_strength: float = 20.0,
    pe_strength: float = -20.0,
) -> Dict[str, Any]:
    """
    Comprehensive dynamic resolver for OIPulse Mode:
    - Fetches LTP and OI Strength (from DB or live parameters)
    - Resolves optionTypeResult (CE/PE/No Signal) and strikePriceResult using ce_strength / pe_strength thresholds
    - Resolves nearest Tuesday expiry and formatted NSE symbol code
    - Validates dynamically constructed contract symbol
    - Builds the active contract tradingsymbol (e.g. NIFTY26S0124000CE)
    """
    und = underlying.strip().upper()

    # Get LTP and Strength
    ltp = live_ltp
    oi_strength = live_strength
    if ltp is None or oi_strength is None:
        db_ltp, db_strength = get_oipulse_record_from_db(candle_dt, db_path=db_path, underlying=und)
        if ltp is None:
            ltp = db_ltp
        if oi_strength is None:
            oi_strength = db_strength

    current_day = candle_dt.strftime("%A")
    is_exp = is_nifty_expiry_day(candle_dt.date(), underlying=und, available_expiries=available_expiries)
    strike, option_type = calculate_oipulse_strike_and_type(
        ltp, current_day, oi_strength, underlying=und, ce_strength=ce_strength, pe_strength=pe_strength,
        is_expiry=is_exp, candle_date=candle_dt.date()
    )
    expiry_date, (expiry_display, expiry_code) = resolve_nearest_expiry_date(
        candle_dt.date(), underlying=und, available_expiries=available_expiries
    )

    if strike is not None and option_type in ("CE", "PE"):
        candidate_symbol = f"{und}{expiry_code}{strike}{option_type}"
        is_valid, reason = validate_oipulse_contract_symbol(candidate_symbol, underlying=und)
        if is_valid:
            resolved_symbol = candidate_symbol
            has_signal = True
            signal = "LONG" if option_type == "CE" else "SHORT"
        else:
            resolved_symbol = und
            has_signal = False
            signal = "HOLD"
    else:
        candidate_symbol = und
        resolved_symbol = und
        has_signal = False
        signal = "HOLD"
        is_valid = True
        reason = "Neutral/No Signal"

    return {
        "underlying": und,
        "candle_dt": candle_dt,
        "current_day": current_day,
        "is_expiry_day": is_exp,
        "ltp": ltp,
        "oi_strength": oi_strength,
        "ce_strength": ce_strength,
        "pe_strength": pe_strength,
        "strike": strike,
        "option_type": option_type,
        "expiry_date": expiry_date,
        "expiry_display": expiry_display,
        "expiry_code": expiry_code,
        "resolved_symbol": resolved_symbol,
        "candidate_symbol": candidate_symbol,
        "is_valid_symbol": is_valid,
        "validation_reason": reason,
        "has_signal": has_signal,
        "signal": signal,
    }


def get_live_oipulse_status(
    underlying: str = "NIFTY",
    db_path: str = "data/backtest.db",
    ce_strength: float = 20.0,
    pe_strength: float = -20.0,
    live_spot_ltp: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Fetches the latest dynamic 1-minute OI Pulse trigger from the SQLite DB/scheduler,
    and calculates the active rotating option contract according to OI Pulse logic:
    OI Pulse Strength > CE/PE > OI Pulse LTP > Strike price > Nearest Tuesday expiry.
    """
    from scripts.schedule_oipulse_strength import get_latest_oipulse_row
    from pathlib import Path

    db_p = Path(db_path)
    if not db_p.is_absolute():
        project_root = Path(__file__).resolve().parent.parent.parent
        db_p = project_root / db_path

    und = underlying.strip().upper()
    row = get_latest_oipulse_row(db_p, prefer_memory=True, underlying=und)

    if not row:
        now = datetime.now()
        day_name = now.strftime("%A")
        if day_name in ("Saturday", "Sunday"):
            day_name = "Friday"
        is_exp = is_nifty_expiry_day(now.date(), underlying=underlying)
        default_ltp = float(live_spot_ltp) if (und == "SENSEX" and live_spot_ltp and float(live_spot_ltp) > 40000.0) else (80000.0 if und == "SENSEX" else 22600.0)
        return {
            "has_data": False,
            "trigger_no": 1,
            "trigger_time": now.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now.strftime("%d-%m-%Y"),
            "time": now.strftime("%H:%M"),
            "ltp": default_ltp,
            "strength_str": "0%",
            "strength_val": 0.0,
            "ce_strength": ce_strength,
            "pe_strength": pe_strength,
            "option_type": "No Signal",
            "strike": None,
            "expiry_display": "",
            "expiry_code": "",
            "resolved_symbol": underlying,
            "has_active_instrument": False,
            "active_instrument": None,
            "weekday": day_name,
            "is_expiry_day": is_exp,
            "expiry_tag": "🔥 Expiry Day (Holiday Preponed)" if (is_exp and ((day_name != "Tuesday" and und != "SENSEX") or (day_name != "Thursday" and und == "SENSEX"))) else ("🔥 Expiry Day" if is_exp else "Non-Expiry"),
            "adjustment": 0 if und == "SENSEX" else (-100 if is_exp else WEEKDAY_ADJUSTMENTS.get(day_name, 0)),
        }

    raw_tc = row.get("Trigger_Count")
    raw_id = row.get("id") or 1
    if raw_tc and 0 < int(raw_tc) < 50000:
        trigger_no = int(raw_tc)
    elif raw_id > 50000:
        trigger_no = max(1, raw_id - 82680)
    else:
        trigger_no = raw_id
    trigger_time = row.get("Trigger_Time") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    date_str = str(row.get("Date") or "").strip()
    time_str = str(row.get("Time") or "").strip()
    ltp = float(row.get("LTP") or 0.0)
    if und == "SENSEX":
        if live_spot_ltp is not None and float(live_spot_ltp) > 40000.0:
            ltp = float(live_spot_ltp)
        elif ltp < 50000.0:
            try:
                from app.gateways.gateway_factory import get_gateway
                gw_bse = get_gateway("ANGELONE")
                spot_q = gw_bse.get_ltp("SENSEX")
                if spot_q and float(spot_q) > 50000:
                    ltp = float(spot_q)
                else:
                    ltp = 80000.0
            except Exception:
                ltp = 80000.0
    elif und == "NIFTY":
        if live_spot_ltp is not None and is_valid_spot_for_underlying(float(live_spot_ltp), "NIFTY"):
            ltp = float(live_spot_ltp)
        elif not is_valid_spot_for_underlying(ltp, "NIFTY"):
            # Guard against cross-index LTP pollution (e.g. ~84k SENSEX LTP cached in oipulse_live_cache.json)
            ltp = 0.0
            try:
                from app.gateways.gateway_factory import get_gateway
                gw_nse = get_gateway("ANGELONE")
                spot_q = gw_nse.get_ltp("NIFTY")
                if spot_q and is_valid_spot_for_underlying(float(spot_q), "NIFTY"):
                    ltp = float(spot_q)
            except Exception:
                pass
    strength_str = str(row.get("Strength") or "0%").strip()
    strength_val = parse_strength_value(strength_str)
    if strength_val is None:
        strength_val = 0.0

    candle_dt = None
    if date_str:
        for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                d = datetime.strptime(date_str, fmt).date()
                t = None
                if time_str and time_str.upper() != "EOD":
                    for t_fmt in ("%H:%M:%S", "%H:%M"):
                        try:
                            t = datetime.strptime(time_str, t_fmt).time()
                            break
                        except ValueError:
                            pass
                if t is None:
                    t = datetime.min.time().replace(hour=15, minute=15)
                candle_dt = datetime.combine(d, t)
                break
            except ValueError:
                pass

    if candle_dt is None:
        candle_dt = datetime.now()

    current_day = candle_dt.strftime("%A")
    if current_day in ("Saturday", "Sunday"):
        current_day = "Friday"

    und = underlying.strip().upper()
    is_exp = is_nifty_expiry_day(candle_dt.date(), underlying=und)
    strike, option_type = calculate_oipulse_strike_and_type(
        ltp, current_day, strength_val, underlying=und, ce_strength=ce_strength, pe_strength=pe_strength,
        is_expiry=is_exp, candle_date=candle_dt.date()
    )

    expiry_date, (expiry_display, expiry_code) = resolve_nearest_expiry_date(
        candle_dt.date(), underlying=und
    )

    has_active = False
    active_inst = None
    resolved_sym = und

    if strike is not None and option_type in ("CE", "PE"):
        cand_sym = f"{und}{expiry_code}{strike}{option_type}"
        is_valid, _ = validate_oipulse_contract_symbol(cand_sym, underlying=und)
        if is_valid:
            resolved_sym = cand_sym
            active_inst = cand_sym
            has_active = True
        else:
            resolved_sym = cand_sym
            active_inst = None
            has_active = False

    adj_table = SENSEX_WEEKDAY_ADJUSTMENTS if und == "SENSEX" else WEEKDAY_ADJUSTMENTS
    normal_exp_day = "Thursday" if und == "SENSEX" else "Tuesday"
    return {
        "has_data": True,
        "trigger_no": trigger_no,
        "trigger_time": trigger_time,
        "date": date_str,
        "time": time_str,
        "ltp": ltp,
        "strength_str": strength_str,
        "strength_val": strength_val,
        "ce_strength": ce_strength,
        "pe_strength": pe_strength,
        "option_type": option_type,
        "strike": strike,
        "expiry_date": expiry_date,
        "expiry_display": expiry_display,
        "expiry_code": expiry_code,
        "resolved_symbol": resolved_sym,
        "has_active_instrument": has_active,
        "active_instrument": active_inst,
        "weekday": current_day,
        "is_expiry_day": is_exp,
        "expiry_tag": "🔥 Expiry Day (Holiday Preponed)" if (is_exp and current_day != normal_exp_day) else ("🔥 Expiry Day" if is_exp else "Non-Expiry"),
        "adjustment": 0 if und == "SENSEX" else (-100 if is_exp else adj_table.get(current_day, 0)),
    }

