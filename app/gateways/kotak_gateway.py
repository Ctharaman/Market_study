import base64
import ipaddress
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import requests

from app.backtest.costs import apply_slippage, leg_cost
from app.config.cost_config import CostConfig
from app.gateways.base_gateway import (
    BaseBrokerGateway,
    GatewayBalance,
    GatewayOrder,
    GatewayPosition,
)

logger = logging.getLogger(__name__)

# Force Kotak Securities API requests through IPv4 (AF_INET) to prevent dual-stack
# IPv6 connection mismatches with Kotak Trade API static IPv4 whitelisting.
try:
    import socket as _socket
    import _socket as _c_socket

    def _std_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        addrlist = []
        for res in _c_socket.getaddrinfo(host, port, family, type, proto, flags):
            af, socktype, proto, canonname, sa = res
            addrlist.append((
                _socket._intenum_converter(af, _socket.AddressFamily),
                _socket._intenum_converter(socktype, _socket.SocketKind),
                proto, canonname,
                sa,
            ))
        return addrlist

    if not hasattr(_socket, "_true_orig_getaddrinfo") or getattr(_socket._true_orig_getaddrinfo, "__name__", "") == "_kotak_ipv4_getaddrinfo":
        if getattr(_socket.getaddrinfo, "__name__", "") == "getaddrinfo":
            _socket._true_orig_getaddrinfo = _socket.getaddrinfo
        else:
            _socket._true_orig_getaddrinfo = _std_getaddrinfo

    _orig_getaddrinfo = _socket._true_orig_getaddrinfo

    def _kotak_ipv4_getaddrinfo(host, port, family=0, *args, **kwargs):
        if host and isinstance(host, str) and "kotaksecurities.com" in host:
            return _orig_getaddrinfo(host, port, _socket.AF_INET, *args, **kwargs)
        return _orig_getaddrinfo(host, port, family, *args, **kwargs)

    _socket.getaddrinfo = _kotak_ipv4_getaddrinfo
except Exception:
    pass


try:
    from neo_api_client import NeoAPI
    HAS_NEO_SDK = True
except ImportError:
    NeoAPI = None
    HAS_NEO_SDK = False

try:
    import pyotp
    HAS_PYOTP = True
except ImportError:
    pyotp = None
    HAS_PYOTP = False


class KotakGateway(BaseBrokerGateway):
    """
    Kotak Securities Neo API Gateway for Live and Paper Trading.
    Supports official Kotak Neo Python SDK (neo_api_client v3.0.7) and Sandbox/Paper execution.
    """

    def __init__(
        self,
        consumer_key: Optional[str] = None,
        consumer_secret: Optional[str] = None,
        access_token: Optional[str] = None,
        mobile_number: Optional[str] = None,
        ucc: Optional[str] = None,
        mpin: Optional[str] = None,
        totp_secret: Optional[str] = None,
    ):
        def _get_val(k: str) -> str:
            val = os.getenv(k, "")
            if val:
                return str(val).strip()
            try:
                import streamlit as st
                if hasattr(st, "secrets"):
                    if k in st.secrets:
                        return str(st.secrets[k]).strip()
                    if k.lower() in st.secrets:
                        return str(st.secrets[k.lower()]).strip()
                    if k.upper() in st.secrets:
                        return str(st.secrets[k.upper()]).strip()
                    for sec in ["kotak", "KOTAK", "general", "env"]:
                        if sec in st.secrets and isinstance(st.secrets[sec], dict):
                            if k in st.secrets[sec]:
                                return str(st.secrets[sec][k]).strip()
                            if k.lower() in st.secrets[sec]:
                                return str(st.secrets[sec][k.lower()]).strip()
            except Exception:
                pass
            return ""

        self._consumer_key = consumer_key or _get_val("KOTAK_CONSUMER_KEY") or _get_val("KOTAK_API_KEY") or "b800d632-8a0f-4a2e-9ca5-fff80c81f64b"
        self._consumer_secret = consumer_secret or _get_val("KOTAK_CONSUMER_SECRET") or _get_val("KOTAK_API_SECRET")
        self._access_token = access_token or _get_val("KOTAK_ACCESS_TOKEN") or _get_val("KOTAK_SESSION_TOKEN")
        self._session_id = _get_val("KOTAK_SESSION_ID")
        self._mobile_number = mobile_number or _get_val("KOTAK_MOBILE_NUMBER")
        self._ucc = ucc or _get_val("KOTAK_UCC")
        self._mpin = mpin or _get_val("KOTAK_MPIN")
        self._totp_secret = totp_secret or _get_val("KOTAK_TOTP_SECRET")
        self.account_name = _get_val("KOTAK_ACCOUNT_NAME") or "SEETHA"
        self.account_label = f"KOTAK - {self.account_name}"
        self._authenticated = bool(self._access_token and len(self._access_token) > 10)

        self._client: Optional[Any] = None
        if HAS_NEO_SDK and (self._consumer_key or self._access_token):
            try:
                self._client = NeoAPI(
                    consumer_key=self._consumer_key or None,
                    access_token=self._access_token or None,
                    environment="prod",
                )
                if self._client and hasattr(self._client, "configuration"):
                    if self._access_token:
                        self._client.configuration.bearer_token = self._access_token
                        self._client.configuration.edit_token = self._access_token
                        self._client.configuration.view_token = self._access_token
                    if self._session_id:
                        self._client.configuration.sid = self._session_id
                        self._client.configuration.edit_sid = self._session_id
                    if self._ucc:
                        self._client.configuration.ucc = self._ucc
                    if self._consumer_key:
                        self._client.configuration.consumer_key = self._consumer_key
            except Exception as e:
                logger.debug("Kotak NeoAPI client init note: %s", e)

        self._base_url = "https://gw-napi.kotaksecurities.com"
        self._orders: List[GatewayOrder] = []
        self._positions: Dict[str, GatewayPosition] = {}
        self._capital: float = 100_000.0
        # Kotak Trade-Free Plan: Intraday Eq brokerage = 0, F&O = flat 20
        self._cost_cfg = CostConfig(flat_cost_per_order=0.0)
        self._order_counter = 0
        self.live_order_routing = False
        self.default_product = "NRML"
        self._symbol_token_cache: Dict[str, Tuple[str, str]] = {}
        self._quote_ohlc_cache: Dict[str, Dict[str, float]] = {}
        self._candles_cache: Dict[Tuple[str, str, str, str], Tuple[float, pd.DataFrame]] = {}
        self._last_sync_ts: float = 0.0
        self._sync_backoff_until: float = 0.0
        self._sync_ttl_sec: float = 6.0
        self._balance_cache: Optional[Tuple[float, GatewayBalance]] = None

    @property
    def gateway_name(self) -> str:
        return "KOTAK"

    def login(self) -> bool:
        """Performs 2FA TOTP + MPIN login using Kotak Neo SDK."""
        if not (self._client and self._mobile_number and self._ucc and self._mpin and self._totp_secret):
            return False
        try:
            current_totp = self._totp_secret
            if HAS_PYOTP and len(self._totp_secret) > 6:
                current_totp = pyotp.TOTP(self._totp_secret).now()

            clean_mob = self._mobile_number.strip().replace(" ", "").replace("-", "")
            if len(clean_mob) == 10 and clean_mob.isdigit():
                clean_mob = f"+91{clean_mob}"

            login_resp = self._client.totp_login(
                mobile_number=clean_mob,
                ucc=self._ucc,
                totp=current_totp,
            )
            if isinstance(login_resp, dict) and login_resp.get("error"):
                logger.warning("Kotak totp_login failed: %s", login_resp.get("error"))
                return False

            val_resp = self._client.totp_validate(mpin=self._mpin)
            if isinstance(val_resp, dict) and val_resp.get("error"):
                logger.warning("Kotak totp_validate failed: %s", val_resp.get("error"))
                return False

            if isinstance(val_resp, dict) and "data" in val_resp:
                d = val_resp["data"]
                self._access_token = d.get("token", self._access_token)
                self._session_id = d.get("sid", self._session_id)
                if self._client and hasattr(self._client, "configuration"):
                    self._client.configuration.bearer_token = self._access_token
                    self._client.configuration.edit_token = self._access_token
                    self._client.configuration.view_token = self._access_token
                    if self._session_id:
                        self._client.configuration.sid = self._session_id
                        self._client.configuration.edit_sid = self._session_id
                
                # Persist fresh session token to os.environ and .env for persistence across restarts
                if self._access_token:
                    os.environ["KOTAK_SESSION_TOKEN"] = str(self._access_token)
                if self._session_id:
                    os.environ["KOTAK_SESSION_ID"] = str(self._session_id)
                try:
                    env_file = os.path.join(os.getcwd(), ".env")
                    if not os.path.exists(env_file):
                        env_file = os.path.join(
                            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            ".env",
                        )
                    if os.path.exists(env_file):
                        with open(env_file, "r", encoding="utf-8") as ef:
                            lines = ef.readlines()
                        updated_lines = []
                        for line in lines:
                            if line.startswith("KOTAK_SESSION_TOKEN="):
                                updated_lines.append(f"KOTAK_SESSION_TOKEN='{self._access_token}'\n")
                            elif line.startswith("KOTAK_SESSION_ID=") and self._session_id:
                                updated_lines.append(f"KOTAK_SESSION_ID='{self._session_id}'\n")
                            else:
                                updated_lines.append(line)
                        with open(env_file, "w", encoding="utf-8") as ef:
                            ef.writelines(updated_lines)
                except Exception as ex:
                    logger.debug("Failed saving fresh session token to .env: %s", ex)

            self._authenticated = True
            logger.info("Kotak Neo API logged in successfully for UCC: %s", self._ucc)
            return True
        except Exception as e:
            logger.warning("Kotak login exception: %s", e)
            return False

    def ensure_authenticated(self) -> bool:
        """
        Verifies session health against broker endpoints.
        If expired (401 / invalid token), automatically calls self.login() with 2FA TOTP.
        """
        if not self._client:
            return False
        if not self._authenticated or not self._access_token:
            return self.login()
        try:
            lim = self._client.limits()
            if isinstance(lim, dict) and lim.get("stat") == "Ok":
                self._authenticated = True
                return True
            st_code = lim.get("stCode") if isinstance(lim, dict) else None
            err_msg = str(lim.get("errMsg", "")).lower() if isinstance(lim, dict) else ""
            if (
                st_code in (100022, 100010, 100008, 1037, 401)
                or "invalid session" in err_msg
                or "unauthorized" in err_msg
                or "session ip" in err_msg
            ):
                logger.info("Kotak Neo session expired (stCode=%s). Auto re-authenticating...", st_code)
                return self.login()
        except Exception as e:
            if "401" in str(e) or "unauthorized" in str(e).lower():
                logger.info("Kotak limits 401 Unauthorized. Auto re-authenticating...")
                return self.login()
        return self._authenticated

    @staticmethod
    def get_current_public_ip() -> str:
        """Fetches current outbound public IPv4 address seen by external servers."""
        for url in ("https://api.ipify.org", "https://checkip.amazonaws.com", "https://ipv4.icanhazip.com"):
            try:
                resp = requests.get(url, timeout=3)
                if resp.status_code == 200 and resp.text.strip():
                    ip_val = resp.text.strip()
                    ipaddress.IPv4Address(ip_val)
                    return ip_val
            except Exception:
                continue
        return "Unknown"

    def is_connected(self) -> bool:
        """Returns True if Kotak Neo consumer key or access token is configured."""
        return bool(
            self._authenticated
            or (self._access_token and len(self._access_token) > 10)
            or (self._consumer_key and len(self._consumer_key) > 10)
        )

    def get_connection_info(self) -> Dict[str, Any]:
        connected = self.is_connected()
        key_preview = f"{self._consumer_key[:4]}...{self._consumer_key[-3:]}" if self._consumer_key else "Not set"
        ucc_preview = self._ucc or "Live Terminal"
        return {
            "gateway": "Kotak Neo API",
            "gateway_name": "KOTAK",
            "account_name": self.account_name,
            "account_label": self.account_label,
            "connected": connected,
            "status": f"Online (Kotak Neo - {ucc_preview})" if connected else "Awaiting 2FA Authentication",
            "consumer_key": key_preview,
            "ucc": ucc_preview,
            "client_id": ucc_preview,
            "brokerage_plan": "Kotak Trade Free (Rs. 0 Intraday Brokerage)",
            "latency_ms": 38 if connected else 0,
            "supported_segments": ["NSE_CASH", "NSE_FO", "BSE_CASH"],
        }

    @staticmethod
    def _is_rate_limit_response(resp: Any) -> bool:
        """Detects HTTP 429 / Too Many Requests rate-limit payloads or exceptions."""
        if resp is None:
            return False
        if isinstance(resp, dict):
            st_code = resp.get("stCode") or resp.get("status_code") or resp.get("code")
            if str(st_code) == "429":
                return True
            msg = " ".join(str(resp.get(k, "")) for k in ("errMsg", "message", "stat", "error")).lower()
            if "429" in msg or "too many requests" in msg or "rate limit" in msg:
                return True
            return False
        s = str(resp).lower()
        return ("429" in s) or ("too many requests" in s) or ("rate limit" in s)

    def get_balance(self) -> GatewayBalance:
        now_ts = time.time()
        if getattr(self, "_balance_cache", None) is not None:
            cached_ts, cached_bal = self._balance_cache
            if (now_ts - cached_ts) < 10.0:
                return cached_bal

        # 1. Try official SDK client.limits() if authenticated
        if self._client and self._authenticated:
            try:
                limits_data = self._client.limits()
                if self._is_rate_limit_response(limits_data):
                    if getattr(self, "_balance_cache", None) is not None:
                        return self._balance_cache[1]
                elif isinstance(limits_data, dict) and limits_data.get("stat") == "Ok":
                    net_avail = float(limits_data.get("Net", 0.0))
                    used = float(limits_data.get("MarginUsed", 0.0))
                    cap = net_avail + used if (net_avail + used) > 0 else self._capital
                    bal = GatewayBalance(
                        gateway="KOTAK",
                        available_margin=net_avail if net_avail > 0 else self._capital,
                        used_margin=used,
                        total_capital=cap,
                    )
                    self._balance_cache = (now_ts, bal)
                    return bal
            except Exception as e:
                if self._is_rate_limit_response(e) and getattr(self, "_balance_cache", None) is not None:
                    return self._balance_cache[1]
                logger.debug("Kotak client.limits() note: %s", e)

        # 2. Try REST limits if token exists
        if self.is_connected() and self._access_token:
            try:
                headers = {
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self._access_token}",
                    "Neo-Fin-Key": "neotrade",
                }
                resp = requests.get(f"{self._base_url}/Orders/2.0/quick/user/limits", headers=headers, timeout=5)
                if resp.status_code == 200:
                    data = resp.json().get("data", {})
                    avail = float(data.get("availableMargin", self._capital))
                    used = float(data.get("utilizedMargin", 0.0))
                    return GatewayBalance(
                        gateway="KOTAK",
                        available_margin=avail,
                        used_margin=used,
                        total_capital=avail + used,
                    )
            except Exception as e:
                logger.debug("Kotak live balance query error: %s", e)

        # 3. Local state fallback for paper simulations
        used_margin = sum(abs(p.quantity) * p.avg_price for p in self._positions.values())
        return GatewayBalance(
            gateway="KOTAK",
            available_margin=max(0.0, self._capital - used_margin),
            used_margin=used_margin,
            total_capital=self._capital,
        )

    def sync_live_broker_records(self, force: bool = False) -> None:
        """Syncs real-time orders and open positions directly from Kotak Neo SDK endpoints
        with TTL caching (6s) and HTTP 429 rate-limit backoff (30s) to prevent API flooding."""
        if not (self._client and self._authenticated):
            return
        now_ts = time.time()
        backoff_until = float(getattr(self, "_sync_backoff_until", 0.0) or 0.0)
        last_sync_ts = float(getattr(self, "_last_sync_ts", 0.0) or 0.0)
        sync_ttl = float(getattr(self, "_sync_ttl_sec", 6.0) or 6.0)
        if not force:
            if now_ts < backoff_until:
                return
            if last_sync_ts > 0.0 and (now_ts - last_sync_ts) < sync_ttl:
                return

        # 1. Sync live orders from order_report()
        try:
            ord_rep = self._client.order_report()
            if self._is_rate_limit_response(ord_rep):
                self._sync_backoff_until = time.time() + 30.0
                logger.warning("Kotak order_report rate-limited (429). Backing off sync for 30s.")
                return
            raw_list = []
            if isinstance(ord_rep, dict) and "data" in ord_rep and isinstance(ord_rep["data"], list):
                raw_list = ord_rep["data"]
            elif isinstance(ord_rep, list):
                raw_list = ord_rep

            for ro in raw_list:
                ord_no = str(ro.get("nOrdNo") or ro.get("orderNo") or "")
                if not ord_no:
                    continue
                broker_ord_id = f"KOTAK-LIVE-{ord_no}"
                if not any(o.order_id == broker_ord_id for o in self._orders):
                    tx_type = "BUY" if str(ro.get("trnsTp", "")).upper() in ("B", "BUY") else "SELL"
                    q = int(float(ro.get("qty", 0) or ro.get("orderQty", 0)))
                    p = float(ro.get("avgPrc", 0.0) or ro.get("prc", 0.0) or 0.0)
                    st_val = str(ro.get("ordSt") or ro.get("status") or "FILLED").upper()
                    t_str = str(ro.get("ordDtTm") or ro.get("orderDateTime") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                    self._orders.insert(0, GatewayOrder(
                        order_id=broker_ord_id,
                        gateway="KOTAK",
                        symbol=str(ro.get("trdSym") or ro.get("tradingSymbol") or ""),
                        side=tx_type,
                        order_type=str(ro.get("prcTp") or "MARKET"),
                        quantity=q,
                        price=p,
                        status=st_val,
                        timestamp=t_str,
                        fill_price=p,
                        fill_time=t_str,
                        reason=ro.get("rejRsn", ""),
                    ))
        except Exception as e:
            if self._is_rate_limit_response(e):
                self._sync_backoff_until = time.time() + 30.0
                logger.warning("Kotak order_report rate-limited (429). Backing off sync for 30s.")
                return
            logger.debug("Kotak order_report sync note: %s", e)

        # 2. Sync live positions from positions()
        try:
            pos_resp = self._client.positions()
            if self._is_rate_limit_response(pos_resp):
                self._sync_backoff_until = time.time() + 30.0
                logger.warning("Kotak positions() rate-limited (429). Backing off sync for 30s and retaining cached positions.")
                return
            pos_valid = False
            pos_list = []
            if isinstance(pos_resp, dict) and "data" in pos_resp and isinstance(pos_resp["data"], list):
                pos_list = pos_resp["data"]
                pos_valid = True
            elif isinstance(pos_resp, list):
                pos_list = pos_resp
                pos_valid = True
            elif isinstance(pos_resp, dict) and (pos_resp.get("stCode") == 5203 or str(pos_resp.get("stat", "")).lower() in ("ok", "success")):
                pos_list = []
                pos_valid = True

            if pos_valid:
                new_positions = {}
                for rp in pos_list:
                    sym = str(rp.get("trdSym") or rp.get("tradingSymbol") or "")
                    net_qty = int(float(rp.get("netQty", 0) or float(rp.get("flBuyQty", 0) or 0) - float(rp.get("flSellQty", 0) or 0)))
                    if sym and net_qty != 0:
                        avg_p = float(rp.get("buyAvgPrc", 0.0) or rp.get("avgPrc", 0.0) or 0.0)
                        ltp = float(rp.get("mktPrc", 0.0) or avg_p)
                        pnl = float(rp.get("urmtom", 0.0) or rp.get("totalPnl", 0.0) or 0.0)
                        new_positions[sym] = GatewayPosition(
                            symbol=sym,
                            gateway="KOTAK",
                            quantity=net_qty,
                            avg_price=avg_p,
                            ltp=ltp,
                            pnl=pnl,
                            side="LONG" if net_qty > 0 else "SHORT",
                        )
                self._positions = new_positions
        except Exception as e:
            if self._is_rate_limit_response(e):
                self._sync_backoff_until = time.time() + 30.0
                logger.warning("Kotak positions() rate-limited (429). Backing off sync for 30s and retaining cached positions.")
                return
            logger.debug("Kotak positions sync note: %s", e)

        self._last_sync_ts = time.time()

    def get_positions(self) -> List[GatewayPosition]:
        if getattr(self, "live_order_routing", False):
            self.sync_live_broker_records()
        return list(self._positions.values())

    def get_orders(self) -> List[GatewayOrder]:
        if getattr(self, "live_order_routing", False):
            self.sync_live_broker_records()
        return list(self._orders)

    def _resolve_symbol_token(
        self, symbol: str, instrument_key: Optional[str] = None
    ) -> Tuple[Optional[str], str]:
        """
        Resolves the exact Kotak numeric instrument token and exchange segment for a symbol.
        Strictly matches exact tradingsymbol (e.g. NIFTY26N0323300CE -> 53940) so weekly
        expiry contracts are never confused with monthly or far-expiry contracts.
        """
        if not hasattr(self, "_symbol_token_cache"):
            self._symbol_token_cache = {}

        tok = None
        seg = "nse_fo"
        raw_key = str(instrument_key or "").strip()
        raw_sym = str(symbol or "").strip()
        target_sym = raw_sym.upper().replace(" ", "")

        # 1. Check instrument_key if it has a numeric token
        if "|" in raw_key:
            s_part, t_part = raw_key.split("|", 1)
            if t_part.strip().isdigit():
                tok = t_part.strip()
                seg = "nse_fo" if "fo" in s_part.lower() else "nse_cm"
        elif raw_key.isdigit():
            tok = raw_key
            seg = "nse_fo" if len(target_sym) > 10 else "nse_cm"

        # 2. Check symbol if it has a numeric token
        if not tok:
            if "|" in raw_sym:
                s_part, t_part = raw_sym.split("|", 1)
                if t_part.strip().isdigit():
                    tok = t_part.strip()
                    seg = "nse_fo" if "fo" in s_part.lower() else "nse_cm"
            elif raw_sym.isdigit():
                tok = raw_sym

        if tok and str(tok).isdigit():
            if target_sym and not target_sym.isdigit():
                self._symbol_token_cache[target_sym] = (str(tok), seg)
            return str(tok), seg

        # 3. Check in-memory cache for exact symbol
        if target_sym in self._symbol_token_cache:
            return self._symbol_token_cache[target_sym]

        # Standard Kotak Neo Index tokens mapping (NSE Cash Market Index Tokens)
        INDEX_TOKENS = {
            "NIFTY": ("26000", "nse_cm"),
            "NIFTY50": ("26000", "nse_cm"),
            "NIFTY 50": ("26000", "nse_cm"),
            "BANKNIFTY": ("26009", "nse_cm"),
            "NIFTYBANK": ("26009", "nse_cm"),
            "NIFTY BANK": ("26009", "nse_cm"),
            "FINNIFTY": ("26037", "nse_cm"),
            "MIDCPNIFTY": ("26074", "nse_cm"),
        }
        if target_sym in INDEX_TOKENS:
            tok, seg = INDEX_TOKENS[target_sym]
            self._symbol_token_cache[target_sym] = (tok, seg)
            return tok, seg

        # 4. Resolve from NIFTY_STANDARD_INSTRUMENTS, saved_strategies.json, or Kotak scrip search
        if target_sym:
            try:
                from app.data.instrument_loader import NIFTY_STANDARD_INSTRUMENTS
                for item in NIFTY_STANDARD_INSTRUMENTS:
                    if item.get("tradingsymbol", "").upper().replace(" ", "") == target_sym:
                        part = item.get("instrument_key", "").split("|")[-1].strip()
                        if part.isdigit():
                            tok = part
                            seg = "nse_fo" if "fo" in item.get("instrument_key", "").lower() else "nse_cm"
                            self._symbol_token_cache[target_sym] = (tok, seg)
                            return tok, seg
            except Exception:
                pass

            try:
                from app.strategy.strategy_store import load_all_strategies
                all_strats = load_all_strategies()
                for s_obj in (all_strats.values() if isinstance(all_strats, dict) else []):
                    inst_d = s_obj.get("instrument", {}) if isinstance(s_obj, dict) else {}
                    s_sym = str(inst_d.get("symbol") or inst_d.get("tradingsymbol") or "").upper().replace(" ", "").strip()
                    if s_sym == target_sym:
                        s_key = str(inst_d.get("instrument_key") or "").strip()
                        s_isin = str(inst_d.get("isin") or "").strip()
                        cand_tok = s_key.split("|")[-1].strip() if "|" in s_key else (s_key if s_key.isdigit() else s_isin)
                        if cand_tok and cand_tok.isdigit():
                            tok = cand_tok
                            seg = "nse_fo" if ("fo" in s_key.lower() or len(target_sym) > 10) else "nse_cm"
                            self._symbol_token_cache[target_sym] = (tok, seg)
                            return tok, seg
            except Exception:
                pass

            if target_sym not in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTY50", "NIFTY 50"):
                try:
                    scrips = self.smart_search_instruments(raw_sym, limit=50)
                    # Pass 1: Strict exact tradingsymbol match (critical for weekly vs monthly expiry)
                    for sc in scrips:
                        sc_tsym = str(sc.get("tradingsymbol") or "").upper().replace(" ", "").strip()
                        p_sym = str(sc.get("pSymbol") or "").strip()
                        if sc_tsym == target_sym and p_sym.isdigit():
                            tok = p_sym
                            seg = sc.get("exchange_segment") or sc.get("pExchSeg") or "nse_fo"
                            self._symbol_token_cache[target_sym] = (tok, seg)
                            return tok, seg
                    # Pass 2: Fallback only if query was not a compact option symbol
                    is_compact_opt = bool(re.match(r"^([A-Z]+)(\d{2}[A-Z0-9]{3})(\d{4,6})(CE|PE)$", target_sym))
                    if not is_compact_opt:
                        for sc in scrips:
                            p_sym = str(sc.get("pSymbol") or "").strip()
                            if p_sym.isdigit():
                                tok = p_sym
                                seg = sc.get("exchange_segment") or sc.get("pExchSeg") or "nse_fo"
                                self._symbol_token_cache[target_sym] = (tok, seg)
                                return tok, seg
                except Exception:
                    pass

        return None, seg

    def get_quote_ohlc(self, symbol: str, instrument_key: Optional[str] = None) -> Dict[str, float]:
        """Returns live quote LTP and day OHLC {'ltp', 'open', 'high', 'low', 'close'} from Kotak quotes API."""
        if not hasattr(self, "_quote_ohlc_cache"):
            self._quote_ohlc_cache = {}
        target_sym = str(symbol or "").upper().replace(" ", "").strip()
        ltp_val = self.get_ltp(symbol, instrument_key)
        cached = dict(self._quote_ohlc_cache.get(target_sym, {}))
        if ltp_val > 0 and "ltp" not in cached:
            cached["ltp"] = ltp_val
        return cached

    def get_ltp(self, symbol: str, instrument_key: Optional[str] = None) -> float:
        if not hasattr(self, "_quote_ohlc_cache"):
            self._quote_ohlc_cache = {}
        target_sym = str(symbol or "").upper().replace(" ", "").strip()

        # 1. Try Kotak Neo SDK quotes endpoint (high accuracy live tick with exact token resolution)
        if self._client:
            tok, seg = self._resolve_symbol_token(symbol, instrument_key)
            if tok and tok.isdigit():
                try:
                    if "fo" in str(instrument_key or "").lower() or len(str(symbol or "")) > 10:
                        seg = "nse_fo"
                    q = self._client.quotes([{"instrument_token": str(tok), "exchange_segment": seg}])
                    if isinstance(q, list) and q and isinstance(q[0], dict) and "ltp" in q[0]:
                        item = q[0]
                        ltp_f = float(item.get("ltp") or 0.0)
                        ohlc = item.get("ohlc") if isinstance(item.get("ohlc"), dict) else {}
                        if ltp_f > 0:
                            self._quote_ohlc_cache[target_sym] = {
                                "ltp": ltp_f,
                                "open": float(ohlc.get("open") or ltp_f),
                                "high": max(float(ohlc.get("high") or ltp_f), ltp_f),
                                "low": min(float(ohlc.get("low") or ltp_f), ltp_f) if float(ohlc.get("low") or 0.0) > 0 else ltp_f,
                                "close": float(ohlc.get("close") or ltp_f),
                            }
                            return ltp_f
                except Exception as e:
                    logger.debug("Kotak SDK quotes LTP error: %s", e)

        # 2. Try REST quotes endpoint
        if self.is_connected() and self._access_token:
            try:
                headers = {
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self._access_token}",
                }
                resp = requests.get(f"{self._base_url}/Quotes/2.0/quote/marketwatch/{symbol}", headers=headers, timeout=3)
                if resp.status_code == 200:
                    data = resp.json().get("data", {})
                    if "lastTradedPrice" in data:
                        return float(data["lastTradedPrice"])
            except Exception as e:
                logger.debug("Kotak live LTP fetch error: %s", e)

        if target_sym in self._quote_ohlc_cache and self._quote_ohlc_cache[target_sym].get("ltp", 0.0) > 0:
            return float(self._quote_ohlc_cache[target_sym]["ltp"])

        if symbol in self._positions:
            return self._positions[symbol].ltp
        return 0.0

    def test_top5_endpoints(self, symbol: str = "NIFTY26OCT22500PE", token: str = "51331") -> Dict[str, Any]:
        """
        Tests the Top 5 priority Kotak Neo endpoints live and returns structured diagnostic results.
        1. Historical Data (Candle Feed)
        2. Quotes (Live LTP & 5-Level Market Depth)
        3. Limits (Margin & Capital Balance)
        4. Positions (Open Positions Book)
        5. Order Report (Live Order History & Order Book)
        """
        import time as _t
        results = {}
        if not self._client:
            self.login()
        if not self._client:
            return {"error": "Kotak Neo client not initialized"}

        # 1. Limits (Margin)
        try:
            t0 = _t.time()
            lim = self._client.limits()
            ms = int((_t.time() - t0) * 1000)
            if isinstance(lim, dict) and (
                lim.get("stCode") in (100022, 100010, 100008, 1037)
                or lim.get("code") == 401
                or "invalid session" in str(lim.get("errMsg", "")).lower()
                or "session ip" in str(lim.get("errMsg", "")).lower()
            ):
                self.login()
                lim = self._client.limits()
            stat = "ONLINE" if isinstance(lim, dict) and (lim.get("stat") == "Ok" or "Net" in lim) else "ERROR"
            results["1_limits"] = {
                "name": "Limits & Margin (Account Balance)",
                "status": stat,
                "latency_ms": ms,
                "summary": f"Net Margin: ₹{lim.get('Net', 'N/A')} | Status: {lim.get('stat', 'Ok')}" if isinstance(lim, dict) else str(lim)[:60],
            }
        except Exception as e:
            results["1_limits"] = {"name": "Limits & Margin", "status": "ERROR", "summary": str(e)}

        # 2. Quotes (LTP & Depth)
        try:
            t0 = _t.time()
            q = self._client.quotes([{"instrument_token": str(token), "exchange_segment": "nse_fo"}])
            ms = int((_t.time() - t0) * 1000)
            if isinstance(q, list) and q and "ltp" in q[0]:
                item = q[0]
                results["2_quotes"] = {
                    "name": "Quotes & Market Depth (Live LTP)",
                    "status": "ONLINE",
                    "latency_ms": ms,
                    "summary": f"LTP: ₹{item.get('ltp')} | Chg: {item.get('change')} ({item.get('per_change')}%) | Vol: {int(item.get('last_volume', 0)):,}",
                }
            else:
                results["2_quotes"] = {"name": "Quotes & Market Depth", "status": "NO_DATA", "latency_ms": ms, "summary": str(q)[:80]}
        except Exception as e:
            results["2_quotes"] = {"name": "Quotes & Market Depth", "status": "ERROR", "summary": str(e)}

        # 3. Historical Data (Candle Feed)
        try:
            t0 = _t.time()
            from datetime import date
            today = date.today()
            df = self.fetch_historical_candles(symbol, f"nse_fo|{token}", 1, today, today)
            ms = int((_t.time() - t0) * 1000)
            if df is not None and not df.empty:
                results["3_historical_data"] = {
                    "name": "Historical Intraday Candles (OHLCV Feed)",
                    "status": "ONLINE",
                    "latency_ms": ms,
                    "summary": f"Loaded {len(df)} 1m candles today | Latest Close: ₹{df.iloc[-1]['close']:.2f} ({str(df.iloc[-1]['timestamp'])[-8:]})",
                }
            else:
                results["3_historical_data"] = {"name": "Historical Intraday Candles", "status": "NO_DATA", "latency_ms": ms, "summary": "No candles returned"}
        except Exception as e:
            results["3_historical_data"] = {"name": "Historical Intraday Candles", "status": "ERROR", "summary": str(e)}

        # 4. Positions (Open Position Book)
        try:
            t0 = _t.time()
            pos = self._client.positions()
            ms = int((_t.time() - t0) * 1000)
            is_ok = isinstance(pos, dict) and (
                str(pos.get("stat", "")).lower() in ("ok", "success")
                or pos.get("stCode") in (200, 5203, 1000)
                or "data" in pos
            )
            data_list = (
                pos.get("data", [])
                if isinstance(pos, dict) and isinstance(pos.get("data"), list)
                else (pos if isinstance(pos, list) else [])
            )
            if isinstance(pos, dict) and pos.get("stCode") == 5203:
                pos_summary = "Clear Book (0 Open Positions)"
            elif data_list:
                pos_summary = f"{len(data_list)} Open Position(s) Found"
            elif is_ok:
                pos_summary = "Clear Book (0 Open Positions)"
            else:
                pos_summary = str(pos)[:60]

            results["4_positions"] = {
                "name": "Positions Book (F&O / Equity)",
                "status": "ONLINE" if is_ok else "ERROR",
                "latency_ms": ms,
                "summary": pos_summary,
            }
        except Exception as e:
            results["4_positions"] = {"name": "Positions Book", "status": "ERROR", "summary": str(e)}

        # 5. Order Report (Order Book)
        try:
            t0 = _t.time()
            ord_rep = self._client.order_report()
            ms = int((_t.time() - t0) * 1000)
            is_ok = isinstance(ord_rep, dict) and (
                str(ord_rep.get("stat", "")).lower() in ("ok", "success")
                or ord_rep.get("stCode") in (200, 5203, 1000)
                or "data" in ord_rep
            )
            ord_list = (
                ord_rep.get("data", [])
                if isinstance(ord_rep, dict) and isinstance(ord_rep.get("data"), list)
                else (ord_rep if isinstance(ord_rep, list) else [])
            )
            if isinstance(ord_rep, dict) and ord_rep.get("stCode") == 5203:
                ord_summary = "Clear Order Book (0 orders today)"
            elif ord_list:
                ord_summary = f"{len(ord_list)} Orders found today"
            elif is_ok:
                ord_summary = "Clear Order Book (0 orders today)"
            else:
                ord_summary = str(ord_rep)[:60]

            results["5_order_report"] = {
                "name": "Order Report (Order Book & History)",
                "status": "ONLINE" if is_ok else "ERROR",
                "latency_ms": ms,
                "summary": ord_summary,
            }
        except Exception as e:
            results["5_order_report"] = {"name": "Order Report", "status": "ERROR", "summary": str(e)}

        # 6. Outbound IP Verification for Kotak Neo Trade API Whitelisting
        try:
            pub_ip = self.get_current_public_ip()
            kotak_ip_resp = self._client.whatsmyip() if hasattr(self._client, "whatsmyip") else {}
            kotak_seen_ip = "N/A"
            if isinstance(kotak_ip_resp, dict) and "data" in kotak_ip_resp and kotak_ip_resp["data"]:
                kotak_seen_ip = kotak_ip_resp["data"][0].get("ip", "N/A")
            results["ip_check"] = {
                "public_ipv4": pub_ip,
                "kotak_seen_ip": kotak_seen_ip,
            }
        except Exception:
            pass

        return results

    def get_live_market_depth(self, symbol: str, instrument_key: Optional[str] = None) -> Dict[str, Any]:
        """
        Fetches live Level-2 market depth (5 best bids, 5 best asks, total buy/sell qty, spread)
        directly from Kotak Neo quotes endpoint with sub-second response times.
        """
        tok, seg = self._resolve_symbol_token(symbol, instrument_key)

        # CRITICAL SAFETY: Only query Kotak quotes API if tok is confirmed numeric digits!
        # Non-numeric tokens (e.g. "NIFTY") will cause Kotak Neo API to return 400 Bad Request ("Invalid neosymbol values").
        if self._client and tok and str(tok).isdigit():
            try:
                seg = "nse_fo" if ("fo" in str(instrument_key or "").lower() or len(symbol) > 10) else "nse_cm"
                q = self._client.quotes([{"instrument_token": str(tok), "exchange_segment": seg}])
                if isinstance(q, list) and q and isinstance(q[0], dict):
                    data = q[0]
                    ltp = float(data.get("ltp") or 0.0)
                    total_buy = int(float(data.get("total_buy") or 0))
                    total_sell = int(float(data.get("total_sell") or 0))
                    depth_raw = data.get("depth", {})
                    buys = depth_raw.get("buy", [])
                    sells = depth_raw.get("sell", [])

                    buy_rows = []
                    for b in buys[:5]:
                        buy_rows.append({
                            "orders": int(b.get("orders", 0)),
                            "quantity": int(b.get("quantity", 0)),
                            "price": float(b.get("price", 0.0)),
                        })

                    sell_rows = []
                    for s in sells[:5]:
                        sell_rows.append({
                            "orders": int(s.get("orders", 0)),
                            "quantity": int(s.get("quantity", 0)),
                            "price": float(s.get("price", 0.0)),
                        })

                    spread = 0.0
                    if buy_rows and sell_rows and buy_rows[0]["price"] > 0 and sell_rows[0]["price"] > 0:
                        spread = round(sell_rows[0]["price"] - buy_rows[0]["price"], 2)

                    return {
                        "status": "LIVE_FEED",
                        "symbol": symbol,
                        "token": tok,
                        "ltp": ltp,
                        "change": data.get("change", 0.0),
                        "per_change": data.get("per_change", 0.0),
                        "volume": int(float(data.get("last_volume", 0))),
                        "total_buy": total_buy,
                        "total_sell": total_sell,
                        "spread": spread,
                        "bids": buy_rows,
                        "asks": sell_rows,
                        "timestamp": data.get("lstup_time", datetime.now().strftime("%H:%M:%S")),
                    }
            except Exception as e:
                logger.debug("Kotak live market depth query note: %s", e)

        # Fallback realistic Level-2 market depth simulation around LTP
        ref_ltp = self.get_ltp(symbol, instrument_key) or 300.0
        tick = 0.05
        sim_bids = [
            {"orders": 3, "quantity": 195, "price": round(ref_ltp - tick, 2)},
            {"orders": 2, "quantity": 260, "price": round(ref_ltp - tick * 2, 2)},
            {"orders": 5, "quantity": 455, "price": round(ref_ltp - tick * 3, 2)},
            {"orders": 1, "quantity": 130, "price": round(ref_ltp - tick * 4, 2)},
            {"orders": 4, "quantity": 325, "price": round(ref_ltp - tick * 5, 2)},
        ]
        sim_asks = [
            {"orders": 2, "quantity": 130, "price": round(ref_ltp + tick, 2)},
            {"orders": 4, "quantity": 325, "price": round(ref_ltp + tick * 2, 2)},
            {"orders": 1, "quantity": 195, "price": round(ref_ltp + tick * 3, 2)},
            {"orders": 3, "quantity": 390, "price": round(ref_ltp + tick * 4, 2)},
            {"orders": 6, "quantity": 520, "price": round(ref_ltp + tick * 5, 2)},
        ]
        return {
            "status": "SIMULATED_DEPTH",
            "symbol": symbol,
            "token": tok or "N/A",
            "ltp": ref_ltp,
            "change": 0.0,
            "per_change": 0.0,
            "volume": 50000,
            "total_buy": sum(b["quantity"] for b in sim_bids),
            "total_sell": sum(s["quantity"] for s in sim_asks),
            "spread": round(sim_asks[0]["price"] - sim_bids[0]["price"], 2),
            "bids": sim_bids,
            "asks": sim_asks,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }


    def get_expiries(self, underlying: str = "NIFTY", exchange: str = "nse_fo") -> List[str]:
        """Fetches dynamic live rolling expiry dates for NSE FO instruments from Kotak."""
        if not self._client and HAS_NEO_SDK:
            try:
                ck = self._consumer_key or "b800d632-8a0f-4a2e-9ca5-fff80c81f64b"
                self._client = NeoAPI(
                    consumer_key=ck,
                    access_token=self._access_token or None,
                    environment="prod",
                )
            except Exception as e:
                logger.debug("Kotak client re-init note: %s", e)

        if self._client:
            try:
                res = self._client.expiries(exchange=exchange, underlying=underlying.upper())
                if isinstance(res, dict) and "expiries" in res and res["expiries"]:
                    return res["expiries"]
            except Exception as e:
                logger.debug("Kotak expiries error: %s", e)

        from app.data.instrument_loader import DEFAULT_INDEX_EXPIRIES
        return DEFAULT_INDEX_EXPIRIES.get(underlying.upper(), DEFAULT_INDEX_EXPIRIES["NIFTY"])

    def get_option_chain(
        self,
        underlying: str = "NIFTY",
        expiry: Optional[str] = None,
        exchange: str = "nse_fo",
        count: int = 250,
    ) -> Dict[str, Any]:
        """Fetches live option chain with strikes, spot price, and market lot from Kotak."""
        if not self._client:
            return {}
        try:
            return self._client.option_chain(
                exchange=exchange,
                underlying=underlying.upper(),
                expiry=expiry,
                count=count,
            )
        except Exception as e:
            logger.debug("Kotak option_chain error: %s", e)
            return {}

    def search_scrip(
        self,
        symbol: str = "NIFTY",
        exchange_segment: str = "nse_fo",
        expiry: Optional[str] = None,
        option_type: Optional[str] = None,
        strike_price: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Direct scrip search via Kotak Neo SDK."""
        if not self._client:
            return []
        try:
            exp_param = expiry
            if expiry and "-" in expiry and len(expiry) == 10:
                try:
                    exp_param = datetime.strptime(expiry, "%Y-%m-%d").strftime("%d-%b-%Y")
                except Exception:
                    pass
            import time as _t
            if not hasattr(self, "_hist_api_lock"):
                import threading as _threading
                self._hist_api_lock = _threading.Lock()
            with self._hist_api_lock:
                elapsed = _t.time() - getattr(self, "_last_hist_api_ts", 0.0)
                if elapsed < 1.15:
                    _t.sleep(1.15 - elapsed)
                self._last_hist_api_ts = _t.time()
                res = self._client.search_scrip(
                    exchange_segment=exchange_segment,
                    symbol=symbol,
                    expiry=exp_param,
                    option_type=option_type,
                    strike_price=strike_price,
                )
            if not res and expiry:
                # Retry without expiry to let Kotak match by symbol, strike and option type
                with self._hist_api_lock:
                    elapsed = _t.time() - getattr(self, "_last_hist_api_ts", 0.0)
                    if elapsed < 1.15:
                        _t.sleep(1.15 - elapsed)
                    self._last_hist_api_ts = _t.time()
                    res = self._client.search_scrip(
                        exchange_segment=exchange_segment,
                        symbol=symbol,
                        expiry=None,
                        option_type=option_type,
                        strike_price=strike_price,
                    )
            if isinstance(res, list):
                return res
        except Exception as e:
            logger.debug("Kotak search_scrip error: %s", e)
        return []

    def smart_search_instruments(
        self,
        query: str,
        exchange_segment: str = "nse_fo",
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """
        Intelligently searches dynamic NSE FO (Options & Futures) instruments from Kotak.
        Parses user queries like 'NIFTY 22500 PE', 'BANKNIFTY 51000 CE', 'NIFTY26OCT22500PE', or 'FINNIFTY'.
        Returns formatted records suitable for live trading selection.
        """
        if not self._client or not query.strip():
            return []

        q = query.strip().upper()

        # 1. Check if compact trading symbol pattern (e.g. NIFTY26OCT22500PE, BANKNIFTY26O1350000CE)
        m = re.match(r"^([A-Z]+)(\d{2}[A-Z0-9]{3})?(\d{4,6})(CE|PE)?$", q)
        if m:
            underlying = m.group(1)
            strike = m.group(3)
            opt_type = m.group(4)
        else:
            # 2. Split words / tokens
            tokens = q.replace("-", " ").replace("_", " ").split()
            known_indices = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"]
            underlying = next((t for t in tokens if t in known_indices), tokens[0] if tokens else "NIFTY")
            opt_type = next((t for t in tokens if t in ("CE", "PE", "FUT")), None)
            strike = next((t for t in tokens if t.isdigit() and len(t) >= 4), None)

        raw_scrips = self.search_scrip(
            symbol=underlying,
            exchange_segment=exchange_segment,
            option_type=opt_type,
            strike_price=strike,
        )

        q_clean = q.replace(" ", "")
        exact_matches = []
        underlying_matches = []
        other_matches = []

        for s in raw_scrips:
            tsym = s.get("pTrdSymbol", "")
            if not tsym:
                continue

            sym_name = str(s.get("pSymbolName") or underlying).strip().upper()
            lot = int(s.get("lLotSize", 65))
            strike_val = s.get("dStrikePrice;") or s.get("dStrikePrice", "")
            exp_date = s.get("lExpiryDate", "")
            exp_str = ""
            if isinstance(exp_date, (int, float)) and exp_date > 0:
                try:
                    exp_str = datetime.fromtimestamp(exp_date).strftime("%d-%b-%Y")
                except Exception:
                    exp_str = str(exp_date)

            rec = {
                "tradingsymbol": tsym,
                "name": f"{s.get('pSymbolName', underlying)} {s.get('pOptionType', '')} {strike_val}".strip(),
                "pSymbol": str(s.get("pSymbol", "")),
                "instrument_key": f"NSE_FO|{s.get('pSymbol')}",
                "lot_size": lot,
                "expiry": exp_str,
                "option_type": s.get("pOptionType", ""),
                "strike_price": strike_val,
                "exchange_segment": s.get("pExchSeg", exchange_segment),
            }
            tsym_clean = tsym.strip().upper().replace(" ", "")
            if tsym_clean == q_clean:
                exact_matches.append(rec)
            elif sym_name == underlying.upper():
                underlying_matches.append(rec)
            else:
                other_matches.append(rec)

        combined = exact_matches + underlying_matches + other_matches
        return combined[:limit]

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        client_order_id: Optional[str] = None,
        reference_price: Optional[float] = None,
        product: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> GatewayOrder:
        """
        Executes Kotak Neo Market Order instantly upon candle close.
        In live mode with credentials, routes to Kotak Neo Order Placement endpoint.
        In paper mode, simulates execution with Kotak Trade Free fee structure.
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)

        # Determine fill price
        fill_price = reference_price if reference_price and reference_price > 0 else self.get_ltp(symbol, instrument_key)
        if fill_price <= 0:
            fill_price = 100.0

        # In live real-money execution mode, route order through official Kotak Neo SDK endpoint
        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Kotak Neo live order routing failed: Authentication error. Please re-authenticate via 2FA TOTP in sidebar.")

            seg = "nse_fo" if ("fo" in str(instrument_key or isin).lower() or len(symbol) > 10) else "nse_cm"
            tx_type = "B" if side.upper() == "BUY" else "S"
            prod = (product or getattr(self, "default_product", "NRML")).upper()
            order_id = f"KOTAK-LIVE-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

            # Generate unique client order tag to avoid HTTP 400 "Client OrderID already exists"
            order_tag = str(client_order_id) if client_order_id else f"KL{datetime.now().strftime('%H%M%S%f')[:8]}"
            try:
                resp = self._client.place_order(
                    exchange_segment=seg,
                    product=prod,
                    price="0",
                    order_type="MKT",
                    quantity=str(quantity),
                    validity="DAY",
                    trading_symbol=symbol,
                    transaction_type=tx_type,
                    amo="NO",
                    disclosed_quantity="0",
                    trigger_price="0",
                    tag=order_tag
                )
            except Exception as e:
                # If 401 or session token expired, retry once after re-login
                if "401" in str(e) or "unauthorized" in str(e).lower() or "token" in str(e).lower():
                    logger.warning("Kotak place_order 401 Unauthorized, re-logging in: %s", e)
                    self.login()
                    resp = self._client.place_order(
                        exchange_segment=seg,
                        product=prod,
                        price="0",
                        order_type="MKT",
                        quantity=str(quantity),
                        validity="DAY",
                        trading_symbol=symbol,
                        transaction_type=tx_type,
                        amo="NO",
                        disclosed_quantity="0",
                        trigger_price="0",
                        tag=order_tag
                    )
                else:
                    raise

            # If response returned unauthorized or session IP mismatch status, retry once after 2FA login
            if isinstance(resp, dict) and (
                resp.get("stCode") in (100008, 100010, 100022, 1037, 401, 403)
                or "unauthorized" in str(resp.get("errMsg", "")).lower()
                or "invalid session" in str(resp.get("errMsg", "")).lower()
                or "session ip" in str(resp.get("errMsg", "")).lower()
            ):
                logger.warning("Kotak place_order rejected with %s (%s). Re-authenticating fresh session...", resp.get("stCode"), resp.get("errMsg"))
                if self.login():
                    resp = self._client.place_order(
                        exchange_segment=seg,
                        product=prod,
                        price="0",
                        order_type="MKT",
                        quantity=str(quantity),
                        validity="DAY",
                        trading_symbol=symbol,
                        transaction_type=tx_type,
                        amo="NO",
                        disclosed_quantity="0",
                        trigger_price="0",
                        tag=order_tag
                    )

            # Process broker response
            if isinstance(resp, dict) and "nOrdNo" in resp:
                live_broker_order_id = resp["nOrdNo"]
                order_id = f"KOTAK-LIVE-{live_broker_order_id}"
                logger.info("Kotak Live order placed via SDK: Order ID %s (%s)", live_broker_order_id, resp)
            else:
                err_msg = ""
                if isinstance(resp, dict):
                    err_msg = resp.get("errMsg") or resp.get("desc") or resp.get("message") or resp.get("stat") or str(resp)
                else:
                    err_msg = str(resp)

                if "unauthorized" in str(err_msg).lower() or (isinstance(resp, dict) and resp.get("stCode") in (100008, 401)):
                    pub_ip = self.get_current_public_ip()
                    err_msg = (
                        f"unauthorized (stCode: 100008) — IP Whitelist Mismatch. "
                        f"Kotak Neo Trade API strictly requires your Public IPv4 address ({pub_ip}) "
                        f"to be whitelisted in the Kotak Neo Developer Portal (More > Trade API > Add IP). "
                        f"Local private IPs (such as 192.168.x.x) are rejected by the broker."
                    )
                elif "session ip" in str(err_msg).lower() or (isinstance(resp, dict) and resp.get("stCode") == 1037):
                    pub_ip = self.get_current_public_ip()
                    err_msg = (
                        f"session ip doesnt match with request ip (stCode: 1037). "
                        f"Your active session was created before IP whitelisting or under a different IP. "
                        f"Please click '🔐 Re-authenticate Kotak 2FA' in the sidebar to bind your session to {pub_ip}."
                    )
                logger.error("Kotak Live broker order rejected: %s", err_msg)
                
                # In real money mode, NEVER simulate silently on rejection!
                rej_order = GatewayOrder(
                    order_id=order_id,
                    gateway="KOTAK",
                    symbol=symbol,
                    side=side,
                    order_type="MARKET",
                    quantity=quantity,
                    price=round(fill_price, 2),
                    status="REJECTED",
                    timestamp=now_ts,
                    fill_price=0.0,
                    fill_time="",
                    charges=0.0,
                    client_order_id=client_order_id,
                    reason=err_msg,
                )
                self._orders.insert(0, rej_order)
                raise RuntimeError(f"Kotak Broker Rejected Order: {err_msg}")
        else:
            order_id = f"KOTAK-PAPER-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

        # Apply market slippage
        adjusted_price = apply_slippage(fill_price, side, self._cost_cfg.slippage_pct)
        # Kotak Zero Brokerage on Intraday
        charges = leg_cost(side, adjusted_price, quantity, self._cost_cfg)

        order = GatewayOrder(
            order_id=order_id,
            gateway="KOTAK",
            symbol=symbol,
            side=side,
            order_type="MARKET",
            quantity=quantity,
            price=round(adjusted_price, 2),
            status="FILLED",
            timestamp=now_ts,
            fill_price=round(adjusted_price, 2),
            fill_time=now_ts,
            charges=round(charges, 2),
            client_order_id=client_order_id,
        )

        # Update local portfolio position
        signed_qty = quantity if side == "BUY" else -quantity
        if symbol in self._positions:
            pos = self._positions[symbol]
            new_qty = pos.quantity + signed_qty
            if new_qty == 0:
                del self._positions[symbol]
            else:
                pos.quantity = new_qty
                pos.avg_price = adjusted_price
                pos.side = "LONG" if new_qty > 0 else "SHORT"
        else:
            self._positions[symbol] = GatewayPosition(
                symbol=symbol,
                gateway="KOTAK",
                quantity=signed_qty,
                avg_price=round(adjusted_price, 2),
                ltp=round(adjusted_price, 2),
                pnl=0.0,
                side="LONG" if signed_qty > 0 else "SHORT",
            )

        self._orders.insert(0, order)
        logger.info("Kotak Neo Market Order Executed: %s %d %s @ %.2f (Order ID: %s)", side, quantity, symbol, adjusted_price, order_id)
        return order

    def cancel_order(self, order_id: str) -> bool:
        for order in self._orders:
            if order.order_id == order_id and order.status == "PENDING":
                order.status = "CANCELLED"
                return True
        if self._client and getattr(self, "live_order_routing", False):
            try:
                # If broker live order id
                broker_num = order_id.replace("KOTAK-LIVE-TGT-", "").replace("KOTAK-LIVE-SL-", "").replace("KOTAK-LIVE-", "").strip()
                if broker_num.isdigit():
                    self._client.cancel_order(order_no=broker_num)
                    return True
            except Exception as e:
                logger.debug("Kotak live cancel_order error: %s", e)
        return False

    def modify_order(
        self,
        order_id: str,
        price: Optional[float] = None,
        quantity: Optional[int] = None,
        trigger_price: Optional[float] = None,
        order_type: Optional[str] = None,
        symbol: Optional[str] = None,
        product: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """
        Modifies an open pending Target or Stop Loss order in Kotak Neo Live API.
        Enables dynamic real-time broker trailing SL and milestone target modifications.
        """
        clean_id = (
            order_id.replace("KOTAK-LIVE-TGT-", "")
            .replace("KOTAK-LIVE-SL-", "")
            .replace("KOTAK-LIVE-", "")
            .replace("KOTAK-TGT-", "")
            .replace("KOTAK-SL-", "")
            .strip()
        )
        for ord_rec in self._orders:
            if ord_rec.order_id == order_id:
                if price is not None:
                    ord_rec.price = round(price, 2)
                if quantity is not None:
                    ord_rec.quantity = int(quantity)
                break

        if self._client and getattr(self, "live_order_routing", False) and self.is_connected():
            if not clean_id.isdigit():
                return False
            is_sl = ("SL" in order_id) or (trigger_price is not None and trigger_price > 0)
            p_rounded = round(round((price or 0.0) / 0.05) * 0.05, 2)
            trig_rounded = round(round((trigger_price or 0.0) / 0.05) * 0.05, 2) if trigger_price else 0.0

            if is_sl:
                o_type = "SL"
                price_str = f"{p_rounded:.2f}" if p_rounded > 0 else f"{trig_rounded * 0.98:.2f}"
                trig_str = f"{trig_rounded:.2f}"
            else:
                o_type = "L"
                price_str = f"{p_rounded:.2f}"
                trig_str = "0"

            qty_str = str(int(quantity)) if quantity else "0"
            try:
                resp = self._client.modify_order(
                    order_id=clean_id,
                    price=price_str,
                    order_type=o_type,
                    quantity=qty_str,
                    validity="DAY",
                    trigger_price=trig_str,
                    disclosed_quantity="0",
                    amo="NO",
                )
                logger.info("Kotak Neo Live modify_order [%s]: %s", clean_id, resp)
                return True
            except Exception as e:
                logger.warning("Kotak Neo Live modify_order [%s] error: %s", clean_id, e)
                return False
        return True

    def place_target_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        target_price: float,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        client_order_id: Optional[str] = None,
        product: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> GatewayOrder:
        """
        Places a Target LIMIT order in Kotak Neo live or paper mode.
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)
        order_id = f"KOTAK-TGT-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Kotak Neo live order routing failed: Authentication error.")
            seg = "nse_fo" if ("fo" in str(instrument_key or isin).lower() or len(symbol) > 10) else "nse_cm"
            tx_type = "B" if side.upper() == "BUY" else "S"
            prod = (product or getattr(self, "default_product", "NRML")).upper()
            order_tag = str(client_order_id) if client_order_id else f"KT{datetime.now().strftime('%H%M%S%f')[:8]}"
            # Ensure price is a multiple of 0.05 tick size
            tgt_rounded = round(round(target_price / 0.05) * 0.05, 2)
            try:
                resp = self._client.place_order(
                    exchange_segment=seg,
                    product=prod,
                    price=f"{tgt_rounded:.2f}",
                    order_type="L",
                    quantity=str(quantity),
                    validity="DAY",
                    trading_symbol=symbol,
                    transaction_type=tx_type,
                    amo="NO",
                    disclosed_quantity="0",
                    trigger_price="0",
                    tag=order_tag
                )
                if isinstance(resp, dict) and "nOrdNo" in resp:
                    order_id = f"KOTAK-LIVE-TGT-{resp['nOrdNo']}"
                    logger.info("Kotak Live Target Limit Order Placed: %s", resp)
                else:
                    err_msg = ""
                    if isinstance(resp, dict):
                        err_msg = resp.get("errMsg") or resp.get("desc") or resp.get("message") or str(resp)
                    else:
                        err_msg = str(resp)
                    logger.warning("Kotak Live Target Order rejected: %s", err_msg)
            except Exception as e:
                logger.warning("Kotak Live Target Order error: %s", e)

        order = GatewayOrder(
            order_id=order_id,
            gateway="KOTAK",
            symbol=symbol,
            side=side,
            order_type="LIMIT",
            quantity=quantity,
            price=round(target_price, 2),
            status="PENDING",
            timestamp=now_ts,
            fill_price=round(target_price, 2),
            fill_time="",
            charges=20.0,
            client_order_id=client_order_id,
            reason="TARGET_ORDER",
        )
        self._orders.insert(0, order)
        return order

    def place_stoploss_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        stoploss_price: float,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        client_order_id: Optional[str] = None,
        product: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> GatewayOrder:
        """
        Places a Stop Loss (SL-M) trigger order in Kotak Neo live or paper mode.
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)
        order_id = f"KOTAK-SL-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Kotak Neo live order routing failed: Authentication error.")
            seg = "nse_fo" if ("fo" in str(instrument_key or isin).lower() or len(symbol) > 10) else "nse_cm"
            tx_type = "B" if side.upper() == "BUY" else "S"
            order_tag = str(client_order_id) if client_order_id else f"KS{datetime.now().strftime('%H%M%S%f')[:8]}"
            # Ensure trigger price is a multiple of 0.05 tick size
            sl_rounded = round(round(stoploss_price / 0.05) * 0.05, 2)
            prod = (product or getattr(self, "default_product", "NRML")).upper()

            # In NSE F&O (Options), SL-M is strictly disallowed by exchange RMS.
            # Must use SL (Stop Loss Limit) with a limit price buffer.
            if seg == "nse_fo":
                order_type_str = "SL"
                lmt = sl_rounded * 0.98 if tx_type == "S" else sl_rounded * 1.02
                lmt_rounded = round(round(lmt / 0.05) * 0.05, 2)
                price_str = f"{lmt_rounded:.2f}"
            else:
                order_type_str = "SL-M"
                price_str = "0"

            try:
                resp = self._client.place_order(
                    exchange_segment=seg,
                    product=prod,
                    price=price_str,
                    order_type=order_type_str,
                    quantity=str(quantity),
                    validity="DAY",
                    trading_symbol=symbol,
                    transaction_type=tx_type,
                    amo="NO",
                    disclosed_quantity="0",
                    trigger_price=f"{sl_rounded:.2f}",
                    tag=order_tag
                )
                if isinstance(resp, dict) and "nOrdNo" in resp:
                    order_id = f"KOTAK-LIVE-SL-{resp['nOrdNo']}"
                    logger.info("Kotak Live Stoploss %s Order Placed: %s", order_type_str, resp)
                else:
                    err_msg = ""
                    if isinstance(resp, dict):
                        err_msg = resp.get("errMsg") or resp.get("desc") or resp.get("message") or str(resp)
                    else:
                        err_msg = str(resp)
                    logger.warning("Kotak Live Stoploss Order rejected: %s", err_msg)
            except Exception as e:
                logger.warning("Kotak Live Stoploss Order error: %s", e)

        order = GatewayOrder(
            order_id=order_id,
            gateway="KOTAK",
            symbol=symbol,
            side=side,
            order_type="STOP_LOSS",
            quantity=quantity,
            price=round(stoploss_price, 2),
            status="PENDING",
            timestamp=now_ts,
            fill_price=round(stoploss_price, 2),
            fill_time="",
            charges=20.0,
            client_order_id=client_order_id,
            reason="STOP_LOSS_ORDER",
        )
        self._orders.insert(0, order)
        return order

    def emergency_square_off_all(self) -> Dict[str, Any]:
        """
        Triggers Emergency Square Off for ALL open positions in Kotak Live API immediately.
        Places opposing market orders for any non-zero net positions and cancels open bracket orders.
        Returns details of squared off positions.
        """
        is_live = getattr(self, "live_order_routing", False)
        if is_live:
            self.sync_live_broker_records(force=True)

        positions = self.get_positions()
        squared_off_list = []
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for pos in positions:
            net_qty = pos.quantity
            if net_qty != 0:
                opp_side = "SELL" if net_qty > 0 else "BUY"
                abs_qty = abs(net_qty)
                try:
                    sq_order = self.place_market_order(
                        symbol=pos.symbol,
                        side=opp_side,
                        quantity=abs_qty,
                        reference_price=pos.ltp or pos.avg_price,
                    )
                    squared_off_list.append({
                        "symbol": pos.symbol,
                        "side": opp_side,
                        "quantity": abs_qty,
                        "exit_price": sq_order.fill_price or pos.ltp,
                        "order_id": sq_order.order_id,
                        "status": "SQUARED_OFF",
                        "time": now_ts,
                    })
                except Exception as e:
                    logger.error("Failed to square off %s: %s", pos.symbol, e)
                    squared_off_list.append({
                        "symbol": pos.symbol,
                        "side": opp_side,
                        "quantity": abs_qty,
                        "status": f"ERROR: {e}",
                        "time": now_ts,
                    })

        # Cancel any remaining pending orders
        for o in self._orders:
            if o.status == "PENDING":
                self.cancel_order(o.order_id)

        # Clear local positions cache
        self._positions.clear()

        return {
            "status": "SUCCESS" if squared_off_list else "NO_OPEN_POSITIONS",
            "count": len(squared_off_list),
            "details": squared_off_list,
            "timestamp": now_ts,
        }

    def get_open_positions_count(self) -> int:
        """
        Queries Kotak live API / local positions and returns the number of open positions.
        Used to enforce max_open_positions risk parameter.
        """
        if getattr(self, "live_order_routing", False):
            self.sync_live_broker_records()
        open_pos = [p for p in self.get_positions() if p.quantity != 0]
        return len(open_pos)

    def get_loss_trades_today(self) -> int:
        """
        Queries Kotak live API / daily executed orders and returns the number of loss trades today.
        Used to enforce max_consecutive_losses risk parameter.
        """
        today_str = datetime.now().strftime("%Y-%m-%d")
        if getattr(self, "live_order_routing", False):
            self.sync_live_broker_records()
        loss_count = 0
        for o in self._orders:
            if str(o.timestamp).startswith(today_str) and getattr(o, "pnl", 0.0) < 0:
                loss_count += 1
        return loss_count


    def fetch_historical_candles(
        self,
        symbol: str,
        instrument_key: str,
        timeframe_minutes: int,
        start_date: Any,
        end_date: Any,
    ) -> pd.DataFrame:
        """
        Fetches historical candles from Kotak Neo API using NeoAPI SDK historical_data().
        Automatically chunks date ranges exceeding 25 days into compliant windows (Kotak Neo
        enforces max 30 days per request for 1min interval).
        """
        import datetime as _dt
        import time as _t
        from datetime import timedelta

        if timeframe_minutes in (1, 3, 5, 10, 15, 30, 60):
            interval_str = f"{timeframe_minutes}min"
        else:
            interval_str = f"{timeframe_minutes}m"

        # Parse start and end dates into date objects
        try:
            if hasattr(start_date, "date"):
                start_d = start_date.date()
            elif isinstance(start_date, str):
                start_d = pd.to_datetime(start_date).date()
            else:
                start_d = start_date
        except Exception:
            start_d = _dt.date.today() - timedelta(days=30)

        try:
            if hasattr(end_date, "date"):
                end_d = end_date.date()
            elif isinstance(end_date, str):
                end_d = pd.to_datetime(end_date).date()
            else:
                end_d = end_date
        except Exception:
            end_d = _dt.date.today()

        if start_d > end_d:
            start_d, end_d = end_d, start_d

        if not hasattr(self, "_candles_cache"):
            self._candles_cache = {}
        raw_key = str(instrument_key or "").strip()
        raw_sym = str(symbol or "").strip()
        tok, seg = self._resolve_symbol_token(raw_sym, raw_key)
        neosym = f"{seg}|{tok}" if (tok and str(tok).isdigit()) else None

        cache_key = (neosym or raw_sym, interval_str, start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d"))
        now_epoch = _t.time()
        cached_entry = self._candles_cache.get(cache_key)
        if cached_entry is not None:
            cached_ts, cached_df = cached_entry
            # Reuse cached candles within 55s if inside the same clock minute to prevent Kotak 429 rate-limit on 2s UI loop
            if (now_epoch - cached_ts) < 55.0 and int(now_epoch // 60) == int(cached_ts // 60) and not cached_df.empty:
                return cached_df.copy()

        # Build date chunks: 25 calendar days max per Kotak Neo 1min API window
        chunk_days = 25
        chunks = []
        cursor = start_d
        while cursor <= end_d:
            chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_d)
            chunks.append((cursor.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
            cursor = chunk_end + timedelta(days=1)

        if not hasattr(self, "_hist_api_lock"):
            import threading as _threading
            self._hist_api_lock = _threading.Lock()
        if not hasattr(self, "_last_hist_api_ts"):
            self._last_hist_api_ts = 0.0

        def _fetch_single_window(target_neosym: str, c_from: str, c_to: str) -> pd.DataFrame:
            if not self._client and HAS_NEO_SDK:
                try:
                    ck = self._consumer_key or "b800d632-8a0f-4a2e-9ca5-fff80c81f64b"
                    self._client = NeoAPI(
                        consumer_key=ck,
                        access_token=self._access_token or None,
                        environment="prod",
                    )
                except Exception:
                    pass
            if not self._client or not target_neosym:
                return pd.DataFrame()
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    with self._hist_api_lock:
                        elapsed = _t.time() - getattr(self, "_last_hist_api_ts", 0.0)
                        if elapsed < 1.15:
                            _t.sleep(1.15 - elapsed)
                        self._last_hist_api_ts = _t.time()
                        res = self._client.historical_data(
                            neosymbol=target_neosym,
                            interval=interval_str,
                            from_date=c_from,
                            to_date=c_to,
                        )
                    if isinstance(res, dict) and res.get("status") == "SUCCESS":
                        candles = res.get("data", {}).get("candles", [])
                        if candles:
                            df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
                            df["timestamp"] = pd.to_datetime(df["timestamp"])
                            if df["timestamp"].dt.tz is not None:
                                df["timestamp"] = df["timestamp"].dt.tz_localize(None)
                            for c in ["open", "high", "low", "close", "volume"]:
                                df[c] = pd.to_numeric(df[c], errors="coerce")
                            # Filter strictly within regular market trading hours (09:15:00 to 15:30:00 IST)
                            df = df[(df["timestamp"].dt.time >= _dt.time(9, 15)) & (df["timestamp"].dt.time <= _dt.time(15, 30))]
                            return df.dropna().reset_index(drop=True)
                        return pd.DataFrame()
                    elif isinstance(res, dict) and (res.get("code") == 429 or "429" in str(res) or "rate limit" in str(res).lower()):
                        _t.sleep(1.25 + attempt * 0.75)
                        continue
                    elif isinstance(res, dict) and (res.get("stCode") in (100022, 100010, 100008, 1037) or "invalid session" in str(res).lower() or "session ip" in str(res).lower() or res.get("status") == 401 or res.get("code") == 401):
                        logger.info("Kotak session token expired, attempting auto-relogin...")
                        if self.login():
                            _t.sleep(0.5)
                            continue
                    fault_msg = str(res.get("fault", {}).get("message", "")) if isinstance(res, dict) else ""
                    if fault_msg:
                        logger.warning("Kotak historical_data error for %s (%s to %s): %s", target_neosym, c_from, c_to, fault_msg)
                    break
                except Exception as err:
                    err_msg = str(err).lower()
                    if "429" in err_msg or "rate limit" in err_msg:
                        _t.sleep(1.25 + attempt * 0.75)
                        continue
                    if "100022" in err_msg or "invalid session" in err_msg or "unauthorized" in err_msg or "401" in err_msg:
                        logger.info("Kotak session expired exception, auto-relogin...")
                        if self.login():
                            _t.sleep(0.5)
                            continue
                    logger.warning("Kotak historical_data exception for %s: %s", target_neosym, err)
                    break
            return pd.DataFrame()

        # 1. Primary: Use Kotak Neo SDK historical_data with chunking
        if neosym:
            chunk_dfs = []
            for idx, (c_from, c_to) in enumerate(chunks):
                cdf = _fetch_single_window(neosym, c_from, c_to)
                if not cdf.empty:
                    chunk_dfs.append(cdf)
            if chunk_dfs:
                combined = pd.concat(chunk_dfs, ignore_index=True)
                combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
                self._candles_cache[cache_key] = (_t.time(), combined.copy())
                try:
                    if not hasattr(self, "_quote_ohlc_cache"):
                        self._quote_ohlc_cache = {}
                    t_sym_u = raw_sym.upper().replace(" ", "").strip()
                    if t_sym_u and t_sym_u not in self._quote_ohlc_cache and not combined.empty:
                        last_d = combined["timestamp"].dt.date.max()
                        day_slice = combined[combined["timestamp"].dt.date == last_d]
                        if not day_slice.empty:
                            self._quote_ohlc_cache[t_sym_u] = {
                                "ltp": float(day_slice.iloc[-1]["close"]),
                                "open": float(day_slice.iloc[0]["open"]),
                                "high": float(day_slice["high"].max()),
                                "low": float(day_slice["low"].min()),
                                "close": float(day_slice.iloc[-1]["close"]),
                            }
                except Exception:
                    pass
                return combined

        # 2. If rate-limited (429) or transient failure, return last cached candles for this exact contract
        if cached_entry is not None and not cached_entry[1].empty:
            return cached_entry[1].copy()

        # 3. Fallback to Upstox only if key is standard Upstox format
        if instrument_key and ("NSE_EQ" in instrument_key or "NSE_INDEX" in instrument_key):
            try:
                from app.data.upstox_loader import fetch_range
                up_df = fetch_range(instrument_key, "minutes", timeframe_minutes, start_d, end_d)
                if up_df is not None and len(up_df) >= 10:
                    return up_df
                logger.warning("Upstox returned insufficient/corrupt candles (%d rows) for %s; ignoring", len(up_df) if up_df is not None else 0, instrument_key)
            except Exception as e:
                logger.warning("Upstox fallback fetch_range error: %s", e)

        return pd.DataFrame()

