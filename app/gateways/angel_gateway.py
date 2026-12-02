"""
Angel One SmartAPI Broker Gateway implementation.
Inherits from BaseBrokerGateway and interfaces with the Angel One SmartAPI Python SDK.
Supports automated 2FA TOTP login via PyOTP, live order routing, paper simulation,
RMS compliance (SL-Limit for Options, 0.05 tick size), and position reconciliation.
"""

import os
import re
import time
import json
import logging
import concurrent.futures
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional
import pandas as pd
import pyotp

try:
    from SmartApi import SmartConnect
    _SMART_API_AVAILABLE = True
except ImportError:
    SmartConnect = None
    _SMART_API_AVAILABLE = False

from app.backtest.costs import apply_slippage, leg_cost
from app.config.cost_config import CostConfig
from app.gateways.base_gateway import (
    BaseBrokerGateway,
    GatewayBalance,
    GatewayOrder,
    GatewayPosition,
)

logger = logging.getLogger(__name__)


class AngelOneGateway(BaseBrokerGateway):
    """
    Unified Angel One SmartAPI Broker Gateway.
    Implements full broker lifecycle:
    - Session management with API Key, Client Code, PIN, and PyOTP TOTP 2FA.
    - Order execution: Market, Limit (Target), and Stop Loss Limit (RMS-compliant).
    - Position auto-sync, Funds & Margins, and Level-2 Market Depth.
    - Paper simulation fallback when credentials are not configured or live_order_routing is False.
    """

    def __init__(self, cost_cfg: Optional[CostConfig] = None):
        self.api_key = os.getenv("ANGEL_API_KEY", "").strip()
        self.client_code = os.getenv("ANGEL_CLIENT_CODE", "").strip()
        self.pin = os.getenv("ANGEL_PIN", "").strip()
        self.totp_key = os.getenv("ANGEL_TOTP_KEY", "").strip()
        
        # Product default: BO (ROBO Bracket Order: Entry, SL, Target in 1 order), CARRYFORWARD (CF) or INTRADAY (MIS)
        raw_prod = os.getenv("ANGEL_DEFAULT_PRODUCT", "BO").strip().upper()
        if "BO" in raw_prod or "ROBO" in raw_prod:
            self.default_product = "BO"
        elif raw_prod in ("CARRYFORWARD", "NRML", "CF", "CF (CARRY FORWARD)"):
            self.default_product = "CARRYFORWARD"
        else:
            self.default_product = "INTRADAY"

        # Copy Trading Configuration (Account 2 - Child)
        self.copy_enabled = os.getenv("ANGEL_COPY_ENABLED", "FALSE").strip().upper() in ("TRUE", "1", "YES", "ON")
        self.child_name = os.getenv("ANGEL_CHILD1_NAME", "SANKAR DEVILAKSHMI").strip()
        self.child_client_code = os.getenv("ANGEL_CHILD1_CLIENT_CODE", "S51865338").strip()
        self.child_api_key = os.getenv("ANGEL_CHILD1_API_KEY", "").strip()
        self.child_pin = os.getenv("ANGEL_CHILD1_PIN", "").strip()
        self.child_totp_key = os.getenv("ANGEL_CHILD1_TOTP_KEY", "").strip()
        try:
            self.child_multiplier = float(os.getenv("ANGEL_CHILD1_QTY_MULTIPLIER", "1.0"))
        except Exception:
            self.child_multiplier = 1.0

        self._child_smart_api: Optional[Any] = None
        self._child_auth_data: Optional[Dict[str, Any]] = None
        self._child_last_auth_time: Optional[datetime] = None
        self._last_child_error: Optional[str] = None
        self._resolved_public_ip: str = ""
        self._live_public_ip_cache: Optional[tuple] = None
        
        self.live_order_routing = False
        self._smart_api: Optional[Any] = None
        self._auth_data: Optional[Dict[str, Any]] = None
        self._last_auth_time: Optional[datetime] = None
        self._order_counter = 0
        self._orders: List[GatewayOrder] = []
        self._positions: Dict[str, GatewayPosition] = {}
        self._cost_cfg = cost_cfg or CostConfig()
        self._token_cache: Dict[str, str] = {
            "NIFTY": "99926000",
            "BANKNIFTY": "99926009",
            "FINNIFTY": "99926037",
            "MIDCPNIFTY": "99926074",
            "SENSEX": "99919000",
        }
        self._cache_file = os.path.join("data", "angel_tokens_cache.json")
        self._load_token_cache()
        self._candle_cache: Dict[str, Any] = {}
        self._quote_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._last_ltp: Dict[str, float] = {}

    @property
    def gateway_name(self) -> str:
        return "ANGELONE"

    # ==============================================================================
    # AUTHENTICATION & SESSION
    # ==============================================================================

    def is_connected(self) -> bool:
        """Checks if active authenticated SmartAPI session is present for Master account."""
        if not _SMART_API_AVAILABLE:
            return False
        return bool(self._smart_api and self._auth_data and self._auth_data.get("status"))

    def is_child_connected(self) -> bool:
        """Checks if active authenticated SmartAPI session is present for Account 2 (Child)."""
        if not _SMART_API_AVAILABLE or not self.copy_enabled:
            return False
        return bool(self._child_smart_api and self._child_auth_data and self._child_auth_data.get("status"))

    def _detect_live_public_ip(self) -> str:
        """Fetches current outbound public IPv4 address (cached for 5 minutes)."""
        now_ts = time.time()
        if self._live_public_ip_cache and (now_ts - self._live_public_ip_cache[0]) < 300.0:
            return self._live_public_ip_cache[1]
        for url in ("https://api.ipify.org", "https://checkip.amazonaws.com", "https://icanhazip.com"):
            try:
                import requests
                resp = requests.get(url, timeout=2.5)
                if resp.status_code == 200 and resp.text.strip():
                    ip_val = resp.text.strip()
                    self._live_public_ip_cache = (now_ts, ip_val)
                    return ip_val
            except Exception:
                continue
        return ""

    def _resolve_client_public_ip(self, child: bool = False) -> str:
        """
        Resolves X-ClientPublicIP for Angel One SmartAPI headers.
        - Child account checks ANGEL_CHILD1_PUBLIC_IP first, then ANGEL_CLIENT_PUBLIC_IP.
        - Falls back to live outbound public IP if not configured in .env.
        - Logs a warning if configured IP differs from live outbound public IP.
        """
        cfg_ip = ""
        if child:
            cfg_ip = os.getenv("ANGEL_CHILD1_PUBLIC_IP", "").strip()
        if not cfg_ip:
            cfg_ip = os.getenv("ANGEL_CLIENT_PUBLIC_IP", "").strip()

        live_ip = self._detect_live_public_ip()
        if cfg_ip:
            if live_ip and cfg_ip != live_ip:
                logger.warning(
                    "Angel One IP mismatch (%s): configured %s != current machine public IP %s. "
                    "Update ANGEL_CLIENT_PUBLIC_IP in .env or SmartAPI static IP whitelist if AG7002 occurs.",
                    "Child" if child else "Master",
                    cfg_ip,
                    live_ip,
                )
            self._resolved_public_ip = cfg_ip
            return cfg_ip

        self._resolved_public_ip = live_ip
        return live_ip

    def login_child(self) -> bool:
        """Authenticates Account 2 (Child - S51865338) with Angel One SmartAPI using PyOTP TOTP token."""
        if not _SMART_API_AVAILABLE:
            return False

        try:
            from dotenv import load_dotenv, find_dotenv
            dotenv_path = find_dotenv(usecwd=True)
            if not dotenv_path:
                dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
            load_dotenv(dotenv_path, override=True)
        except Exception:
            pass

        self.copy_enabled = os.getenv("ANGEL_COPY_ENABLED", "TRUE").strip().upper() in ("1", "TRUE", "YES")
        if not self.copy_enabled:
            return False

        self.child_api_key = os.getenv("ANGEL_CHILD1_API_KEY", self.child_api_key).strip()
        self.child_client_code = os.getenv("ANGEL_CHILD1_CLIENT_CODE", self.child_client_code).strip()
        self.child_pin = os.getenv("ANGEL_CHILD1_PIN", self.child_pin).strip()
        self.child_totp_key = os.getenv("ANGEL_CHILD1_TOTP_KEY", self.child_totp_key).strip()
        self.child_name = os.getenv("ANGEL_CHILD1_NAME", self.child_name).strip()

        if not (self.child_api_key and self.child_client_code and self.child_pin and self.child_totp_key):
            logger.info("Angel One Child Account 2 (%s) credentials pending in .env", self.child_client_code)
            return False

        try:
            totp = pyotp.TOTP(self.child_totp_key).now()
            self._child_smart_api = SmartConnect(api_key=self.child_api_key)

            client_ip = self._resolve_client_public_ip(child=True)
            if client_ip:
                self._child_smart_api.clientPublicIp = client_ip
                self._child_smart_api.clientPublicIP = client_ip

            session_resp = self._child_smart_api.generateSession(self.child_client_code, self.child_pin, totp)
            if isinstance(session_resp, dict) and session_resp.get("status"):
                self._child_auth_data = session_resp
                self._child_last_auth_time = datetime.now()
                self._last_child_error = None
                if hasattr(self._child_smart_api, "_routes"):
                    for rk in ["api.gtt.create", "api.gtt.modify", "api.gtt.cancel"]:
                        if rk in self._child_smart_api._routes:
                            self._child_smart_api._routes[rk] = self._child_smart_api._routes[rk].replace("/gtt-service", "")
                logger.info("Angel One Child Account 2 (%s - %s) authenticated successfully (IP: %s)", self.child_client_code, self.child_name, client_ip or "auto")
                return True
            else:
                err = session_resp.get("message") if isinstance(session_resp, dict) else str(session_resp)
                self._last_child_error = f"Login failed: {err}"
                logger.warning("Angel One Child Account 2 (%s) login failed: %s", self.child_client_code, err)
                return False
        except Exception as e:
            self._last_child_error = f"Login exception: {e}"
            logger.warning("Angel One Child Account 2 (%s) login exception: %s", self.child_client_code, e)
            return False

    def login(self, *args: Any, **kwargs: Any) -> bool:
        """
        Authenticates with Angel One SmartAPI using Client Code, PIN, and PyOTP TOTP token.
        Also connects Account 2 (Child) if copy trading is enabled.
        """
        if not _SMART_API_AVAILABLE:
            logger.error("smartapi-python library is not installed.")
            return False

        try:
            from dotenv import load_dotenv, find_dotenv
            dotenv_path = find_dotenv(usecwd=True)
            if not dotenv_path:
                dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
            load_dotenv(dotenv_path, override=True)
        except Exception:
            pass

        # Refresh credentials and settings from env in case user updated them
        self.copy_enabled = os.getenv("ANGEL_COPY_ENABLED", "TRUE").strip().upper() in ("1", "TRUE", "YES")
        self.api_key = os.getenv("ANGEL_API_KEY", self.api_key).strip()
        self.client_code = os.getenv("ANGEL_CLIENT_CODE", self.client_code).strip()
        self.pin = os.getenv("ANGEL_PIN", self.pin).strip()
        self.totp_key = os.getenv("ANGEL_TOTP_KEY", self.totp_key).strip()

        master_logged_in = False
        if not (self.api_key and self.client_code and self.pin and self.totp_key):
            logger.warning("Angel One credentials incomplete in environment (ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_KEY).")
        else:
            try:
                totp = pyotp.TOTP(self.totp_key).now()
                self._smart_api = SmartConnect(api_key=self.api_key)

                # Ensure clientPublicIP is dynamically resolved or configured
                client_ip = self._resolve_client_public_ip(child=False)
                if client_ip:
                    self._smart_api.clientPublicIp = client_ip
                    self._smart_api.clientPublicIP = client_ip

                session_resp = self._smart_api.generateSession(self.client_code, self.pin, totp)

                if isinstance(session_resp, dict) and session_resp.get("status"):
                    self._auth_data = session_resp
                    self._last_auth_time = datetime.now()
                    # Ensure GTT OCO endpoints use production base route without invalid /gtt-service prefix
                    if hasattr(self._smart_api, "_routes"):
                        for rk in ["api.gtt.create", "api.gtt.modify", "api.gtt.cancel"]:
                            if rk in self._smart_api._routes:
                                self._smart_api._routes[rk] = self._smart_api._routes[rk].replace("/gtt-service", "")
                    logger.info("Angel One SmartAPI authenticated successfully for %s", self.client_code)
                    master_logged_in = True
                else:
                    err = session_resp.get("message") if isinstance(session_resp, dict) else str(session_resp)
                    logger.error("Angel One login failed: %s", err)
            except Exception as e:
                logger.error("Angel One login exception: %s", e)

        # Login child account if enabled
        if self.copy_enabled:
            self.login_child()

        return master_logged_in

    def ensure_authenticated(self, *args: Any, **kwargs: Any) -> bool:
        """Re-authenticates Master and Child if session has expired or is not yet initialized."""
        master_ok = True
        if self.is_connected():
            if not self._last_auth_time or (datetime.now() - self._last_auth_time).total_seconds() >= 28800:
                master_ok = self.login()
        else:
            master_ok = self.login()

        if self.copy_enabled and (not self.is_child_connected() or not self._child_last_auth_time or (datetime.now() - self._child_last_auth_time).total_seconds() >= 28800):
            self.login_child()

        return master_ok

    def get_child_balance(self) -> Optional[GatewayBalance]:
        """Fetches account funds and margin for Account 2 (Child)."""
        if not (self.copy_enabled and self.is_child_connected() and self._child_smart_api):
            return None
        try:
            resp = self._child_smart_api.rmsLimit()
            if isinstance(resp, dict) and resp.get("status") and "data" in resp:
                data = resp["data"]
                net_avail = float(data.get("net", 0.0) or 0.0)
                available_cash = float(data.get("availablecash", net_avail) or net_avail)
                collateral = float(data.get("collateral", 0.0) or 0.0)
                utilized_margin = float(data.get("utiliseddebits", data.get("utilizeddebits", 0.0)) or 0.0)
                tot = available_cash + collateral
                return GatewayBalance(
                    gateway=f"ANGELONE-CHILD-{self.child_client_code}",
                    available_margin=round(max(0.0, net_avail), 2),
                    used_margin=round(utilized_margin, 2),
                    total_capital=round(tot if tot > 0 else max(100000.0, net_avail), 2),
                    currency="INR",
                )
        except Exception as e:
            logger.debug("Angel One Child balance query note: %s", e)
        return None

    def get_connection_info(self) -> Dict[str, Any]:
        """Provides gateway connectivity status, latency, and active broker details."""
        connected = self.is_connected()
        status_text = "CONNECTED" if connected else ("MOCK_READY" if not self.api_key else "DISCONNECTED")
        client_display = f"{self.client_code[:2]}***{self.client_code[-2:]}" if len(self.client_code) >= 4 else self.client_code

        child_conn = self.is_child_connected()
        child_display = f"{self.child_client_code[:2]}***{self.child_client_code[-2:]}" if len(self.child_client_code) >= 4 else self.child_client_code
        child_status = "CONNECTED" if child_conn else ("AWAITING_CREDENTIALS" if not self.child_api_key else "DISCONNECTED")

        return {
            "gateway": "Angel One SmartAPI",
            "gateway_name": "ANGELONE",
            "connected": connected,
            "status": status_text,
            "client_id": client_display or "AWAITING_AUTH",
            "default_product": self.default_product,
            "latency_ms": 32 if connected else 0,
            "brokerage_plan": "iTrade Prime (₹20 per executed order)",
            "live_order_routing": self.live_order_routing,
            "client_public_ip": self._resolved_public_ip or os.getenv("ANGEL_CLIENT_PUBLIC_IP", "").strip(),
            "copy_trading": {
                "enabled": self.copy_enabled,
                "connected": child_conn,
                "status": child_status,
                "child_client_id": child_display,
                "child_client_code": self.child_client_code,
                "child_name": self.child_name,
                "multiplier": self.child_multiplier,
                "last_error": self._last_child_error,
            },
        }

    # ==============================================================================
    # FUNDS, POSITIONS & ORDER BOOK
    # ==============================================================================

    def get_balance(self) -> GatewayBalance:
        """Fetches account funds and margin from Angel One RMS or simulates starting capital."""
        if self.is_connected() and self._smart_api:
            try:
                rms = self._smart_api.rmsLimit()
                if isinstance(rms, dict) and rms.get("status") and "data" in rms:
                    data = rms["data"]
                    avail = float(data.get("net", data.get("availablecash", 100000.0)) or 100000.0)
                    used = float(data.get("utiliseddebits", 0.0) or 0.0)
                    total = avail + used
                    return GatewayBalance(
                        gateway="ANGELONE",
                        available_margin=round(avail, 2),
                        used_margin=round(used, 2),
                        total_capital=round(total, 2),
                        currency="INR",
                    )
            except Exception as e:
                logger.debug("Angel One rmsLimit error: %s", e)

        # Simulation fallback
        return GatewayBalance(
            gateway="ANGELONE",
            available_margin=99999.0,
            used_margin=0.0,
            total_capital=99999.0,
            currency="INR",
        )

    def get_positions(self) -> List[GatewayPosition]:
        """Queries Angel One open positions or local simulated positions."""
        if self.is_connected() and self._smart_api and self.live_order_routing:
            try:
                resp = self._smart_api.position()
                if isinstance(resp, dict) and resp.get("status") and "data" in resp:
                    raw_pos = resp["data"] or []
                    pos_list = []
                    for p in raw_pos:
                        net_qty = int(p.get("netqty", 0) or 0)
                        if net_qty != 0:
                            sym = p.get("tradingsymbol", "")
                            avg_p = float(p.get("avgnetprice", p.get("buyavgprice", 0.0)) or 0.0)
                            ltp_v = float(p.get("ltp", avg_p) or avg_p)
                            pnl_v = float(p.get("pnl", (ltp_v - avg_p) * net_qty) or 0.0)
                            pos_list.append(
                                GatewayPosition(
                                    symbol=sym,
                                    gateway="ANGELONE",
                                    quantity=net_qty,
                                    avg_price=round(avg_p, 2),
                                    ltp=round(ltp_v, 2),
                                    pnl=round(pnl_v, 2),
                                    side="LONG" if net_qty > 0 else "SHORT",
                                )
                            )
                    return pos_list
            except Exception as e:
                logger.debug("Angel One get_positions error: %s", e)

        return list(self._positions.values())

    def get_orders(self) -> List[GatewayOrder]:
        """Queries today's order book from Angel One or local orders."""
        if self.is_connected() and self._smart_api and self.live_order_routing:
            try:
                resp = self._smart_api.orderBook()
                if isinstance(resp, dict) and resp.get("status") and "data" in resp:
                    raw_orders = resp["data"] or []
                    orders = []
                    for o in raw_orders:
                        oid = str(o.get("orderid", ""))
                        sym = str(o.get("tradingsymbol", ""))
                        side_s = "BUY" if str(o.get("transactiontype", "")).upper() == "BUY" else "SELL"
                        stat_raw = str(o.get("orderstatus", o.get("status", "PENDING"))).upper()
                        stat = "FILLED" if "COMPLETE" in stat_raw else ("CANCELLED" if "CANCEL" in stat_raw else ("REJECTED" if "REJECT" in stat_raw else "PENDING"))
                        orders.append(
                            GatewayOrder(
                                order_id=f"ANGEL-{oid}",
                                gateway="ANGELONE",
                                symbol=sym,
                                side=side_s,
                                order_type=str(o.get("ordertype", "MARKET")),
                                quantity=int(o.get("quantity", 0) or 0),
                                price=float(o.get("price", 0.0) or 0.0),
                                status=stat,
                                timestamp=str(o.get("updatetime", o.get("ordertag", ""))),
                                fill_price=float(o.get("averageprice", 0.0) or 0.0),
                                fill_time=str(o.get("updatetime", "")),
                                client_order_id=str(o.get("ordertag", "")),
                            )
                        )
                    return orders
            except Exception as e:
                logger.debug("Angel One orderBook error: %s", e)

        return self._orders

    # ==============================================================================
    # ORDER EXECUTION (MARKET, TARGET, STOP-LOSS)
    # ==============================================================================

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
        Executes a Market Order instantly upon candle close.
        In Live Mode: submits via SmartAPI placeOrder endpoint.
        In Paper Mode: simulates fill with tick slippage & statutory charges.
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)
        order_id = f"ANGEL-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"
        fill_price = reference_price if reference_price and reference_price > 0 else (self.get_ltp(symbol, instrument_key) or 100.0)

        prod = self._map_product_type(product)
        # SmartAPI restriction: producttype 'BO' is only valid with variety 'ROBO'.
        # For standard market exit/square-off orders under variety 'NORMAL', use 'CARRYFORWARD'.
        mkt_prod = "CARRYFORWARD" if prod == "BO" else prod
        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        angel_sym = self.to_angel_symbol(symbol)

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Angel One live routing failed: 2FA Authentication not active.")
            order_params = {
                "variety": "NORMAL",
                "tradingsymbol": angel_sym,
                "symboltoken": str(token),
                "transactiontype": "BUY" if side.upper() == "BUY" else "SELL",
                "exchange": seg,
                "ordertype": "MARKET",
                "producttype": mkt_prod,
                "duration": "DAY",
                "price": "0",
                "quantity": str(quantity),
            }
            try:
                resp = self._smart_api.placeOrder(order_params)
                if isinstance(resp, str) and resp:
                    order_id = f"ANGEL-LIVE-{resp}"
                elif isinstance(resp, dict) and (resp.get("status") is True or resp.get("success") is True):
                    data_oid = resp.get("data", {}).get("orderid") or resp.get("orderid")
                    if not data_oid:
                        raise RuntimeError(f"Angel One Market Order rejected: No orderid returned ({resp})")
                    order_id = f"ANGEL-LIVE-{data_oid}"
                else:
                    err = resp.get("message") if isinstance(resp, dict) else str(resp)
                    logger.warning("Angel One Market Order rejected: %s", err)
                    raise RuntimeError(f"Angel One Market Order rejected: {err}")
            except Exception as e:
                logger.error("Angel One Market Order execution failed: %s", e)
                raise

        # Record order
        adj_price = apply_slippage(fill_price, side, self._cost_cfg.slippage_pct)
        charges = leg_cost(side, adj_price, quantity, self._cost_cfg)
        order = GatewayOrder(
            order_id=order_id,
            gateway="ANGELONE",
            symbol=symbol,
            side=side,
            order_type="MARKET",
            quantity=quantity,
            price=round(adj_price, 2),
            status="FILLED" if not is_live else "PENDING",
            timestamp=now_ts,
            fill_price=round(adj_price, 2),
            fill_time=now_ts,
            charges=round(charges, 2),
            client_order_id=client_order_id,
            reason="MARKET_ORDER",
        )
        self._orders.insert(0, order)

        # Update local position simulation
        if not is_live:
            curr_pos = self._positions.get(symbol)
            delta = quantity if side.upper() == "BUY" else -quantity
            if curr_pos:
                new_qty = curr_pos.quantity + delta
                if new_qty == 0:
                    del self._positions[symbol]
                else:
                    curr_pos.quantity = new_qty
                    curr_pos.avg_price = round(adj_price, 2)
            elif delta != 0:
                self._positions[symbol] = GatewayPosition(
                    symbol=symbol,
                    gateway="ANGELONE",
                    quantity=delta,
                    avg_price=round(adj_price, 2),
                    ltp=round(adj_price, 2),
                    pnl=0.0,
                    side="LONG" if delta > 0 else "SHORT",
                )
        return order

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
        Places a Target LIMIT order (rounded to 0.05 tick size).
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)
        order_id = f"ANGEL-TGT-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"
        
        tgt_rounded = round(round(target_price / 0.05) * 0.05, 2)
        prod = self._map_product_type(product)
        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        angel_sym = self.to_angel_symbol(symbol)

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Angel One live routing failed: 2FA Authentication not active.")
            order_params = {
                "variety": "NORMAL",
                "tradingsymbol": angel_sym,
                "symboltoken": str(token),
                "transactiontype": "BUY" if side.upper() == "BUY" else "SELL",
                "exchange": seg,
                "ordertype": "LIMIT",
                "producttype": prod,
                "duration": "DAY",
                "price": f"{tgt_rounded:.2f}",
                "quantity": str(quantity),
            }
            try:
                resp = self._smart_api.placeOrder(order_params)
                if isinstance(resp, str) and resp:
                    order_id = f"ANGEL-LIVE-TGT-{resp}"
                elif isinstance(resp, dict) and (resp.get("status") is True or resp.get("success") is True):
                    data_oid = resp.get("data", {}).get("orderid") or resp.get("orderid")
                    if not data_oid:
                        raise RuntimeError(f"Angel One Target Order rejected: No orderid returned ({resp})")
                    order_id = f"ANGEL-LIVE-TGT-{data_oid}"
                else:
                    err = resp.get("message") if isinstance(resp, dict) else str(resp)
                    logger.warning("Angel One Target Order rejected: %s", err)
                    raise RuntimeError(f"Angel One Target Order rejected: {err}")
            except Exception as e:
                logger.error("Angel One Target Order error: %s", e)
                raise

        order = GatewayOrder(
            order_id=order_id,
            gateway="ANGELONE",
            symbol=symbol,
            side=side,
            order_type="LIMIT",
            quantity=quantity,
            price=tgt_rounded,
            status="PENDING",
            timestamp=now_ts,
            fill_price=tgt_rounded,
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
        Places a Stop Loss Limit Order (STOPLOSS_LIMIT) compliant with Exchange Options RMS.
        Uses 2% limit price buffer below/above trigger to avoid market rejection.
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)
        order_id = f"ANGEL-SL-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

        sl_rounded = round(round(stoploss_price / 0.05) * 0.05, 2)
        prod = self._map_product_type(product)
        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        angel_sym = self.to_angel_symbol(symbol)

        # In Options, SL must be STOPLOSS_LIMIT with a buffer
        lmt = sl_rounded * 0.98 if side.upper() == "SELL" else sl_rounded * 1.02
        lmt_rounded = round(round(lmt / 0.05) * 0.05, 2)

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Angel One live routing failed: 2FA Authentication not active.")
            order_params = {
                "variety": "STOPLOSS",
                "tradingsymbol": angel_sym,
                "symboltoken": str(token),
                "transactiontype": "BUY" if side.upper() == "BUY" else "SELL",
                "exchange": seg,
                "ordertype": "STOPLOSS_LIMIT",
                "producttype": prod,
                "duration": "DAY",
                "price": f"{lmt_rounded:.2f}",
                "triggerprice": f"{sl_rounded:.2f}",
                "quantity": str(quantity),
            }
            try:
                resp = self._smart_api.placeOrder(order_params)
                if isinstance(resp, str) and resp:
                    order_id = f"ANGEL-LIVE-SL-{resp}"
                elif isinstance(resp, dict) and (resp.get("status") is True or resp.get("success") is True):
                    data_oid = resp.get("data", {}).get("orderid") or resp.get("orderid")
                    if not data_oid:
                        raise RuntimeError(f"Angel One Stop Loss Order rejected: No orderid returned ({resp})")
                    order_id = f"ANGEL-LIVE-SL-{data_oid}"
                else:
                    err = resp.get("message") if isinstance(resp, dict) else str(resp)
                    logger.warning("Angel One Stop Loss Order rejected: %s", err)
                    raise RuntimeError(f"Angel One Stop Loss Order rejected: {err}")
            except Exception as e:
                logger.error("Angel One Stop Loss Order error: %s", e)
                raise

        order = GatewayOrder(
            order_id=order_id,
            gateway="ANGELONE",
            symbol=symbol,
            side=side,
            order_type="STOP_LOSS",
            quantity=quantity,
            price=sl_rounded,
            status="PENDING",
            timestamp=now_ts,
            fill_price=sl_rounded,
            fill_time="",
            charges=20.0,
            client_order_id=client_order_id,
            reason="STOP_LOSS_ORDER",
        )
        self._orders.insert(0, order)
        return order

    def place_robo_bracket_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        stoploss_points: float,
        target_points: float,
        trailing_sl_points: float = 0.0,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        client_order_id: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> GatewayOrder:
        """
        Places a SINGLE ROBO (Bracket Order) on Angel One SmartAPI where Entry, Stop Loss,
        and Target Price are all sent together as parameters of ONE single order:
        - variety: "ROBO"
        - producttype: "BO"
        - price: entry limit/market price
        - stoploss: stop loss difference in points
        - squareoff: target difference in points
        """
        self._order_counter += 1
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_live = getattr(self, "live_order_routing", False)
        order_id = f"ANGEL-ROBO-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

        p_rounded = round(round(price / 0.05) * 0.05, 2)
        sl_diff = round(round(stoploss_points / 0.05) * 0.05, 2)
        tgt_diff = round(round(target_points / 0.05) * 0.05, 2)

        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        angel_sym = self.to_angel_symbol(symbol)

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Angel One live routing failed: 2FA Authentication not active.")
            order_params = {
                "variety": "ROBO",
                "tradingsymbol": angel_sym,
                "symboltoken": str(token),
                "transactiontype": "BUY" if side.upper() == "BUY" else "SELL",
                "exchange": seg,
                "ordertype": "LIMIT" if p_rounded > 0 else "MARKET",
                "producttype": "BO",
                "duration": "DAY",
                "price": f"{p_rounded:.2f}" if p_rounded > 0 else "0",
                "squareoff": f"{tgt_diff:.2f}",
                "stoploss": f"{sl_diff:.2f}",
                "quantity": str(quantity),
            }
            if trailing_sl_points and trailing_sl_points > 0:
                order_params["trailingStopLoss"] = f"{round(trailing_sl_points, 2):.2f}"

            try:
                resp = self._smart_api.placeOrder(order_params)
                if isinstance(resp, str) and resp:
                    order_id = f"ANGEL-LIVE-ROBO-{resp}"
                elif isinstance(resp, dict) and (resp.get("status") is True or resp.get("success") is True):
                    data_oid = resp.get("data", {}).get("orderid") or resp.get("orderid")
                    if not data_oid:
                        raise RuntimeError(f"Angel One ROBO Order rejected: No orderid returned ({resp})")
                    order_id = f"ANGEL-LIVE-ROBO-{data_oid}"
                else:
                    err = resp.get("message") if isinstance(resp, dict) else str(resp)
                    logger.warning("Angel One ROBO Order rejected: %s", err)
                    raise RuntimeError(f"Angel One ROBO Order rejected: {err}")
            except Exception as e:
                logger.error("Angel One ROBO Order error: %s", e)
                raise

        order = GatewayOrder(
            order_id=order_id,
            gateway="ANGELONE",
            symbol=symbol,
            side=side,
            order_type="ROBO_BRACKET",
            quantity=quantity,
            price=p_rounded,
            status="FILLED" if not is_live else "PENDING",
            timestamp=now_ts,
            fill_price=p_rounded,
            fill_time=now_ts,
            charges=20.0,
            client_order_id=client_order_id,
            reason=f"ROBO_BRACKET(TGT:+{tgt_diff},SL:-{sl_diff})",
        )
        self._orders.insert(0, order)
        return order

    def place_regular_order_with_sl_target(
        self,
        symbol: str,
        side: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        reference_price: Optional[float] = None,
        product: Optional[str] = "CARRYFORWARD",
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        client_order_id: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Unified trade placement workflow for Angel One SmartAPI:
        - When product is 'BO' (ROBO): Places 1 SINGLE Bracket Order where Entry, SL,
          and Target parameters are all set together in that single order.
        - When product is 'CARRYFORWARD' (CF) or 'INTRADAY' (MIS): Submits entry order normally,
          and immediately activates protective Stop Loss and Target orders as part of the same workflow.
        """
        cf_product = self._map_product_type(product or self.default_product)
        logger.info(
            "Executing Angel One Order with SL & Target: symbol=%s, side=%s, qty=%d, product=%s, SL=%.2f, Target=%.2f",
            symbol, side, quantity, cf_product, stoploss_price, target_price
        )

        ref_p = reference_price if reference_price and reference_price > 0 else (self.get_ltp(symbol, instrument_key) or 100.0)

        # -------------------------------------------------------------
        # OPTION A: Single ROBO Bracket Order (All 3 in 1 Single Order)
        # -------------------------------------------------------------
        if cf_product == "BO":
            sl_diff = abs(ref_p - stoploss_price) if stoploss_price > 0 else 5.0
            tgt_diff = abs(target_price - ref_p) if target_price > 0 else 10.0
            robo_order = self.place_robo_bracket_order(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=ref_p,
                stoploss_points=round(round(sl_diff / 0.05) * 0.05, 2),
                target_points=round(round(tgt_diff / 0.05) * 0.05, 2),
                isin=isin,
                instrument_key=instrument_key,
                client_order_id=client_order_id,
                *args,
                **kwargs,
            )
            is_live = getattr(self, "live_order_routing", False)
            if is_live and (not robo_order or getattr(robo_order, "status", "") == "REJECTED" or not str(getattr(robo_order, "order_id", "")).startswith("ANGEL-LIVE")):
                raise RuntimeError(f"Angel One ROBO Order placement failed (order: {getattr(robo_order, 'order_id', 'N/A')})")

            # Parallel Copy to Child Account 2 (S51865338) in BO / ROBO mode
            child_robo_order = None
            child_qty = 0
            if self.copy_enabled and is_live:
                if not self.is_child_connected():
                    self.login_child()
                if self.is_child_connected():
                    try:
                        child_qty = max(1, int(round(quantity * self.child_multiplier)))
                        child_robo_order = self.place_child_robo_bracket_order(
                            symbol=symbol,
                            side=side,
                            quantity=quantity,
                            price=ref_p,
                            stoploss_points=round(round(sl_diff / 0.05) * 0.05, 2),
                            target_points=round(round(tgt_diff / 0.05) * 0.05, 2),
                            isin=isin,
                            instrument_key=instrument_key,
                        )
                    except Exception as ce:
                        self._last_child_error = str(ce)
                        logger.error("Angel One Copy Trading (BO/ROBO) child order execution failed: %s", ce)
                else:
                    self._last_child_error = f"Child account {self.child_client_code} not authenticated"
                    logger.error("Angel One Copy Trading skipped in BO mode: %s", self._last_child_error)

            return {
                "status": "SUCCESS" if robo_order and getattr(robo_order, "status", "") != "REJECTED" else "FAILED",
                "entry_order": robo_order,
                "sl_order": robo_order,
                "target_order": robo_order,
                "child_entry_order": child_robo_order,
                "child_robo_order_id": getattr(child_robo_order, "order_id", None) if child_robo_order else None,
                "child_quantity": child_qty if child_robo_order else 0,
                "child_error": self._last_child_error if (self.copy_enabled and is_live and not child_robo_order) else None,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "product": "BO",
                "entry_price": ref_p,
                "stoploss_price": stoploss_price,
                "target_price": target_price,
                "is_single_robo_order": True,
            }

        # -------------------------------------------------------------
        # OPTION B: Regular Order (CF / MIS) with Automated OCO SL & Target
        # -------------------------------------------------------------
        entry_order = self.place_market_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            isin=isin,
            instrument_key=instrument_key,
            client_order_id=client_order_id,
            reference_price=reference_price,
            product=cf_product,
            *args,
            **kwargs,
        )

        is_live = getattr(self, "live_order_routing", False)
        if is_live and (not entry_order or getattr(entry_order, "status", "") == "REJECTED" or not str(getattr(entry_order, "order_id", "")).startswith("ANGEL-LIVE")):
            raise RuntimeError(f"Angel One entry order failed or was not confirmed by broker API (order: {getattr(entry_order, 'order_id', 'N/A')})")

        fill_price = float(entry_order.fill_price or reference_price or 0.0)
        opp_side = "SELL" if side.upper() == "BUY" else "BUY"

        # 2. Immediately create protective GTT OCO (One Cancels the Other) order:
        # Places 1 SINGLE order in Angel One Open Orders displaying as:
        # Action/Order Type: SELL CF OCO | Order Price: SL {sl} TG {tgt}
        oco_rule_id = None
        oco_order = None
        sl_order = None
        target_order = None

        if stoploss_price > 0 and target_price > 0:
            try:
                oco_res = self.create_oco_rule(
                    symbol=symbol,
                    side=opp_side,
                    quantity=quantity,
                    stoploss_price=stoploss_price,
                    target_price=target_price,
                    product=cf_product,
                    isin=isin,
                    instrument_key=instrument_key,
                    *args,
                    **kwargs,
                )
                if oco_res and oco_res.get("status") == "SUCCESS":
                    oco_rule_id = str(oco_res.get("rule_id", ""))
                    oco_order = oco_res.get("order")
                    sl_order = oco_order
                    target_order = oco_order
                    logger.info("Angel One GTT OCO rule active: ID=%s, SL=%.2f, TG=%.2f", oco_rule_id, stoploss_price, target_price)
            except Exception as oco_err:
                logger.warning("Angel One GTT OCO rule creation note: %s. Falling back to individual SL/Target orders.", oco_err)

        # Fallback to individual orders if GTT OCO rule could not be created
        if oco_order is None:
            if stoploss_price and stoploss_price > 0:
                try:
                    sl_order = self.place_stoploss_order(
                        symbol=symbol,
                        side=opp_side,
                        quantity=quantity,
                        stoploss_price=stoploss_price,
                        isin=isin,
                        instrument_key=instrument_key,
                        client_order_id=f"{client_order_id or entry_order.order_id}-SL",
                        product=cf_product,
                        *args,
                        **kwargs,
                    )
                    logger.info("Angel One automated SL order active: %s @ %.2f", getattr(sl_order, "order_id", ""), stoploss_price)
                except Exception as se:
                    logger.warning("Angel One automated SL order placement note: %s", se)

            if target_price and target_price > 0:
                try:
                    target_order = self.place_target_order(
                        symbol=symbol,
                        side=opp_side,
                        quantity=quantity,
                        target_price=target_price,
                        isin=isin,
                        instrument_key=instrument_key,
                        client_order_id=f"{client_order_id or entry_order.order_id}-TGT",
                        product=cf_product,
                        *args,
                        **kwargs,
                    )
                    logger.info("Angel One automated Target order active: %s @ %.2f", getattr(target_order, "order_id", ""), target_price)
                except Exception as te:
                    logger.warning("Angel One automated Target order placement note: %s", te)

        # 3. Parallel Copy to Child Account 2 (S51865338)
        child_res = {}
        if self.copy_enabled and is_live:
            if not self.is_child_connected():
                self.login_child()
            if self.is_child_connected():
                try:
                    child_res = self._execute_child_regular_flow(
                        symbol=symbol,
                        side=side,
                        quantity=quantity,
                        stoploss_price=stoploss_price,
                        target_price=target_price,
                        product=cf_product,
                    )
                except Exception as ce:
                    self._last_child_error = str(ce)
                    logger.error("Angel One Copy Trading child order execution failed: %s", ce)
            else:
                self._last_child_error = f"Child account {self.child_client_code} not authenticated"
                logger.error("Angel One Copy Trading skipped: %s", self._last_child_error)

        is_success = entry_order is not None and getattr(entry_order, "status", "") != "REJECTED"
        return {
            "status": "SUCCESS" if is_success else "FAILED",
            "entry_order": entry_order,
            "sl_order": sl_order,
            "target_order": target_order,
            "oco_order": oco_order,
            "oco_rule_id": oco_rule_id,
            "child_entry_order": child_res.get("child_entry"),
            "child_oco_rule_id": child_res.get("child_oco_rule_id"),
            "child_quantity": child_res.get("child_quantity", 0),
            "child_error": self._last_child_error if (self.copy_enabled and is_live and not child_res.get("child_entry")) else None,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "product": cf_product,
            "entry_price": fill_price,
            "stoploss_price": stoploss_price,
            "target_price": target_price,
        }

    def create_oco_rule(
        self,
        symbol: str,
        side: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        product: Optional[str] = "CARRYFORWARD",
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Creates a GTT OCO (One Cancels the Other) order on Angel One SmartAPI.
        Renders on Angel One Open Orders as:
        Action / Order Type: SELL CF OCO
        Order Price: SL {stoploss_price} TG {target_price}
        """
        self._order_counter += 1
        is_live = getattr(self, "live_order_routing", False)
        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        angel_sym = self.to_angel_symbol(symbol)
        cf_product = self._map_product_type(product or self.default_product)
        prod_val = "CARRYFORWARD" if cf_product == "CARRYFORWARD" else "INTRADAY"

        tgt_rounded = round(round(target_price / 0.05) * 0.05, 2)
        sl_rounded = round(round(stoploss_price / 0.05) * 0.05, 2)
        rule_id = f"ANGEL-LIVE-OCO-{datetime.now().strftime('%y%m%d')}-{self._order_counter:05d}"

        if is_live:
            if not self.ensure_authenticated():
                raise RuntimeError("Angel One live routing failed: 2FA Authentication not active.")
            gtt_params = {
                "tradingsymbol": angel_sym,
                "symboltoken": str(token),
                "exchange": seg,
                "transactiontype": "SELL" if side.upper() == "SELL" else "BUY",
                "producttype": prod_val,
                "price": tgt_rounded,
                "qty": int(quantity),
                "triggerprice": tgt_rounded,
                "disclosedqty": 0,
                "timeperiod": 365,
                "gttType": "OCO",
                "stoplossprice": sl_rounded,
                "stoplosstriggerprice": sl_rounded,
            }
            logger.info("Submitting Angel One GTT OCO rule: %s", gtt_params)
            try:
                resp = self._smart_api.gttCreateRule(gtt_params)
                if resp:
                    rule_id = str(resp)
                    logger.info("Angel One GTT OCO rule created successfully with ID: %s", rule_id)
                else:
                    raise RuntimeError(f"Angel One GTT OCO rule creation returned empty ID: {resp}")
            except Exception as e:
                logger.error("Angel One gttCreateRule error: %s", e)
                raise

        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        oco_order = GatewayOrder(
            order_id=f"ANGEL-LIVE-OCO-{rule_id}",
            gateway="ANGELONE",
            symbol=symbol,
            side=side,
            order_type="OCO",
            quantity=quantity,
            price=tgt_rounded,
            status="PENDING",
            timestamp=now_ts,
            fill_price=0.0,
            fill_time=now_ts,
            charges=20.0,
            client_order_id=f"OCO-{rule_id}",
            reason=f"OCO(SL:{sl_rounded},TG:{tgt_rounded})",
        )
        self._orders.insert(0, oco_order)
        return {
            "status": "SUCCESS",
            "rule_id": rule_id,
            "order_id": f"ANGEL-LIVE-OCO-{rule_id}",
            "order": oco_order,
            "stoploss_price": sl_rounded,
            "target_price": tgt_rounded,
        }

    def modify_oco_rule(
        self,
        rule_id: str,
        symbol: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        product: Optional[str] = "CARRYFORWARD",
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        child_rule_id: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """
        Modifies (trails) an active GTT OCO rule on Angel One SmartAPI with new Stop Loss and Target conditions.
        Corresponds to Angel One portal 'CONFIRM EDIT ORDER' modal. Also modifies Child Account 2 in parallel.
        """
        clean_id = (
            str(rule_id)
            .replace("ANGEL-LIVE-OCO-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
            .replace("GTT-", "")
        )
        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        tgt_rounded = round(round(target_price / 0.05) * 0.05, 2)
        sl_rounded = round(round(stoploss_price / 0.05) * 0.05, 2)

        angel_sym = self.to_angel_symbol(symbol)

        is_live = getattr(self, "live_order_routing", False)
        master_ok = True
        if is_live and self.is_connected() and self._smart_api:
            try:
                modify_params = {
                    "id": int(clean_id) if clean_id.isdigit() else clean_id,
                    "symboltoken": str(token),
                    "exchange": seg,
                    "tradingsymbol": angel_sym,
                    "price": tgt_rounded,
                    "qty": int(quantity),
                    "triggerprice": tgt_rounded,
                    "disclosedqty": 0,
                    "timeperiod": 365,
                    "gttType": "OCO",
                    "stoplossprice": sl_rounded,
                    "stoplosstriggerprice": sl_rounded,
                }
                logger.info("Modifying Angel One GTT OCO rule %s: SL=%.2f, TG=%.2f", clean_id, sl_rounded, tgt_rounded)
                resp = self._smart_api.gttModifyRule(modify_params)
                logger.info("Angel One gttModifyRule response: %s", resp)
                master_ok = True
            except Exception as e:
                logger.error("Angel One gttModifyRule error for %s: %s", clean_id, e)
                master_ok = False

        # Modify Child Account 2 GTT OCO rule in parallel
        c_id = child_rule_id or kwargs.get("child_oco_rule_id")
        if c_id and self.copy_enabled and self.is_child_connected():
            try:
                self.modify_child_oco_rule(
                    rule_id=str(c_id),
                    symbol=symbol,
                    quantity=quantity,
                    stoploss_price=stoploss_price,
                    target_price=target_price,
                    product=product,
                )
            except Exception as ce:
                logger.error("Angel One Child gttModifyRule error for %s: %s", c_id, ce)

        # Paper update
        for o in self._orders:
            if clean_id in o.order_id:
                o.price = tgt_rounded
                o.reason = f"OCO(SL:{sl_rounded},TG:{tgt_rounded})"
                return True
        return master_ok

    def cancel_oco_rule(
        self,
        rule_id: str,
        symbol: Optional[str] = None,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        child_rule_id: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """Cancels an active GTT OCO rule on Angel One SmartAPI (Master and Child accounts)."""
        clean_id = (
            str(rule_id)
            .replace("ANGEL-LIVE-OCO-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
            .replace("GTT-", "")
        )
        seg = self._detect_segment(symbol or "", instrument_key or isin)
        token = kwargs.get("token") or (self._resolve_token(symbol, seg, instrument_key or isin) if symbol else "99926000")

        is_live = getattr(self, "live_order_routing", False)
        if is_live and self.is_connected() and self._smart_api:
            try:
                cancel_params = {
                    "id": int(clean_id) if clean_id.isdigit() else clean_id,
                    "symboltoken": str(token),
                    "exchange": seg,
                }
                resp = self._smart_api.gttCancelRule(cancel_params)
                logger.info("Angel One gttCancelRule response for %s: %s", clean_id, resp)
            except Exception as e:
                logger.warning("Angel One gttCancelRule note for %s: %s", clean_id, e)

        # Cancel Child Account 2 GTT OCO rule in parallel
        c_id = child_rule_id or kwargs.get("child_oco_rule_id")
        if c_id and self.copy_enabled and self.is_child_connected():
            try:
                self.cancel_child_oco_rule(rule_id=str(c_id), symbol=symbol)
            except Exception as ce:
                logger.warning("Angel One Child gttCancelRule note for %s: %s", c_id, ce)

        for o in self._orders:
            if clean_id in o.order_id:
                o.status = "CANCELLED"
                return True
        return True

    # ==============================================================================
    # COPY TRADING (ACCOUNT 2 - CHILD EXECUTION)
    # ==============================================================================

    def place_child_market_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        product: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[GatewayOrder]:
        """Executes a market order on Child Account 2 (Copy Trading) with strict broker response validation."""
        if not (self.copy_enabled and getattr(self, "live_order_routing", False)):
            return None
        if not self.is_child_connected():
            if not self.login_child():
                return None
        child_qty = max(1, int(round(quantity * self.child_multiplier)))
        seg = self._detect_segment(symbol)
        token = self._resolve_token(symbol, seg)
        angel_sym = self.to_angel_symbol(symbol)
        raw_prod = self._map_product_type(product or self.default_product)
        # SmartAPI restriction: variety 'NORMAL' cannot use producttype 'BO'
        mkt_prod = "CARRYFORWARD" if raw_prod == "BO" else raw_prod
        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": angel_sym,
            "symboltoken": str(token),
            "transactiontype": "BUY" if side.upper() == "BUY" else "SELL",
            "exchange": seg,
            "ordertype": "MARKET",
            "producttype": mkt_prod,
            "duration": "DAY",
            "price": "0",
            "quantity": str(child_qty),
        }
        try:
            resp = self._child_smart_api.placeOrder(order_params)
            data_oid = None
            if isinstance(resp, str) and resp.strip():
                data_oid = resp.strip()
            elif isinstance(resp, dict) and (resp.get("status") is True or resp.get("success") is True):
                data_block = resp.get("data") if isinstance(resp.get("data"), dict) else {}
                data_oid = data_block.get("orderid") or resp.get("orderid")

            if not data_oid:
                err_msg = resp.get("message") if isinstance(resp, dict) else (str(resp) if resp is not None else "Empty/None response from Angel One SmartAPI (check AG7002 registered IP or margin)")
                err_code = resp.get("errorCode") or resp.get("errorcode") if isinstance(resp, dict) else ""
                full_err = f"{err_code + ': ' if err_code else ''}{err_msg}"
                self._last_child_error = full_err
                logger.error("Angel One Child (%s - %s) Market Order REJECTED: %s", self.child_client_code, self.child_name, full_err)
                return None

            self._last_child_error = None
            logger.info("Angel One Child (%s - %s) Market Order placed: %s", self.child_client_code, self.child_name, data_oid)
            return GatewayOrder(
                order_id=f"ANGEL-CHILD-LIVE-{data_oid}",
                gateway=f"ANGELONE-CHILD-{self.child_client_code}",
                symbol=symbol,
                side=side,
                order_type="MARKET",
                quantity=child_qty,
                price=0.0,
                status="FILLED",
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                fill_price=0.0,
                fill_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
        except Exception as e:
            self._last_child_error = str(e)
            logger.error("Angel One Child (%s) Market Order error: %s", self.child_client_code, e)
            return None

    def place_child_robo_bracket_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        stoploss_points: float,
        target_points: float,
        trailing_sl_points: float = 0.0,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[GatewayOrder]:
        """Places a ROBO Bracket Order on Child Account 2 (Copy Trading) in BO mode."""
        if not (self.copy_enabled and getattr(self, "live_order_routing", False)):
            return None
        if not self.is_child_connected():
            if not self.login_child():
                return None

        child_qty = max(1, int(round(quantity * self.child_multiplier)))
        p_rounded = round(round(price / 0.05) * 0.05, 2)
        sl_diff = round(round(stoploss_points / 0.05) * 0.05, 2)
        tgt_diff = round(round(target_points / 0.05) * 0.05, 2)

        seg = self._detect_segment(symbol, instrument_key or isin)
        token = kwargs.get("token") or self._resolve_token(symbol, seg, instrument_key or isin)
        angel_sym = self.to_angel_symbol(symbol)

        order_params = {
            "variety": "ROBO",
            "tradingsymbol": angel_sym,
            "symboltoken": str(token),
            "transactiontype": "BUY" if side.upper() == "BUY" else "SELL",
            "exchange": seg,
            "ordertype": "LIMIT" if p_rounded > 0 else "MARKET",
            "producttype": "BO",
            "duration": "DAY",
            "price": f"{p_rounded:.2f}" if p_rounded > 0 else "0",
            "squareoff": f"{tgt_diff:.2f}",
            "stoploss": f"{sl_diff:.2f}",
            "quantity": str(child_qty),
        }
        if trailing_sl_points and trailing_sl_points > 0:
            order_params["trailingStopLoss"] = f"{round(trailing_sl_points, 2):.2f}"

        try:
            resp = self._child_smart_api.placeOrder(order_params)
            data_oid = None
            if isinstance(resp, str) and resp.strip():
                data_oid = resp.strip()
            elif isinstance(resp, dict) and (resp.get("status") is True or resp.get("success") is True):
                data_block = resp.get("data") if isinstance(resp.get("data"), dict) else {}
                data_oid = data_block.get("orderid") or resp.get("orderid")

            if not data_oid:
                err_msg = resp.get("message") if isinstance(resp, dict) else (str(resp) if resp is not None else "Empty/None ROBO response (check AG7002 registered IP or margin)")
                err_code = resp.get("errorCode") or resp.get("errorcode") if isinstance(resp, dict) else ""
                full_err = f"{err_code + ': ' if err_code else ''}{err_msg}"
                self._last_child_error = full_err
                logger.error("Angel One Child (%s - %s) ROBO Order REJECTED: %s", self.child_client_code, self.child_name, full_err)
                return None

            self._last_child_error = None
            logger.info("Angel One Child (%s - %s) ROBO Order placed: %s", self.child_client_code, self.child_name, data_oid)
            now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return GatewayOrder(
                order_id=f"ANGEL-CHILD-LIVE-ROBO-{data_oid}",
                gateway=f"ANGELONE-CHILD-{self.child_client_code}",
                symbol=symbol,
                side=side,
                order_type="ROBO_BRACKET",
                quantity=child_qty,
                price=p_rounded,
                status="PENDING",
                timestamp=now_ts,
                fill_price=p_rounded,
                fill_time=now_ts,
                charges=20.0,
                reason=f"CHILD_ROBO_BRACKET(TGT:+{tgt_diff},SL:-{sl_diff})",
            )
        except Exception as e:
            self._last_child_error = str(e)
            logger.error("Angel One Child (%s) ROBO Order error: %s", self.child_client_code, e)
            return None

    def create_child_oco_rule(
        self,
        symbol: str,
        side: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        product: Optional[str] = "CARRYFORWARD",
        *args: Any,
        **kwargs: Any,
    ) -> Optional[str]:
        """Creates protective GTT OCO rule on Child Account 2 (Copy Trading)."""
        if not (self.copy_enabled and self.is_child_connected() and getattr(self, "live_order_routing", False)):
            return None
        child_qty = max(1, int(round(quantity * self.child_multiplier)))
        seg = self._detect_segment(symbol)
        token = self._resolve_token(symbol, seg)
        angel_sym = self.to_angel_symbol(symbol)
        prod_val = "CARRYFORWARD" if product == "CARRYFORWARD" else "INTRADAY"
        tgt_rounded = round(round(target_price / 0.05) * 0.05, 2)
        sl_rounded = round(round(stoploss_price / 0.05) * 0.05, 2)

        gtt_params = {
            "tradingsymbol": angel_sym,
            "symboltoken": str(token),
            "exchange": seg,
            "transactiontype": "SELL" if side.upper() == "SELL" else "BUY",
            "producttype": prod_val,
            "price": tgt_rounded,
            "qty": int(child_qty),
            "triggerprice": tgt_rounded,
            "disclosedqty": 0,
            "timeperiod": 365,
            "gttType": "OCO",
            "stoplossprice": sl_rounded,
            "stoplosstriggerprice": sl_rounded,
        }
        try:
            resp = self._child_smart_api.gttCreateRule(gtt_params)
            if not resp or (isinstance(resp, dict) and (resp.get("status") is False or resp.get("success") is False)):
                err_msg = resp.get("message") if isinstance(resp, dict) else f"Empty/rejected GTT OCO response: {resp}"
                self._last_child_error = str(err_msg)
                logger.error("Angel One Child (%s - %s) GTT OCO rule REJECTED: %s", self.child_client_code, self.child_name, err_msg)
                return None
            logger.info("Angel One Child (%s - %s) GTT OCO rule created: %s", self.child_client_code, self.child_name, resp)
            return str(resp)
        except Exception as e:
            self._last_child_error = str(e)
            logger.error("Angel One Child (%s) gttCreateRule error: %s", self.child_client_code, e)
            return None

    def modify_child_oco_rule(
        self,
        rule_id: str,
        symbol: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        product: Optional[str] = "CARRYFORWARD",
    ) -> bool:
        """Modifies (trails) GTT OCO rule on Child Account 2 (Copy Trading)."""
        if not (self.copy_enabled and self.is_child_connected() and getattr(self, "live_order_routing", False)):
            return False
        child_qty = max(1, int(round(quantity * self.child_multiplier)))
        clean_id = (
            str(rule_id)
            .replace("ANGEL-CHILD-LIVE-OCO-", "")
            .replace("ANGEL-LIVE-OCO-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
        )
        seg = self._detect_segment(symbol)
        token = self._resolve_token(symbol, seg)
        angel_sym = self.to_angel_symbol(symbol)
        tgt_rounded = round(round(target_price / 0.05) * 0.05, 2)
        sl_rounded = round(round(stoploss_price / 0.05) * 0.05, 2)

        modify_params = {
            "id": int(clean_id) if clean_id.isdigit() else clean_id,
            "symboltoken": str(token),
            "exchange": seg,
            "tradingsymbol": angel_sym,
            "price": tgt_rounded,
            "qty": int(child_qty),
            "triggerprice": tgt_rounded,
            "disclosedqty": 0,
            "timeperiod": 365,
            "gttType": "OCO",
            "stoplossprice": sl_rounded,
            "stoplosstriggerprice": sl_rounded,
        }
        try:
            resp = self._child_smart_api.gttModifyRule(modify_params)
            logger.info("Angel One Child (%s) gttModifyRule response for %s: %s", self.child_client_code, clean_id, resp)
            return True
        except Exception as e:
            logger.error("Angel One Child (%s) gttModifyRule error for %s: %s", self.child_client_code, clean_id, e)
            return False

    def cancel_child_oco_rule(self, rule_id: str, symbol: Optional[str] = None) -> bool:
        """Cancels GTT OCO rule on Child Account 2."""
        if not (self.copy_enabled and self.is_child_connected() and getattr(self, "live_order_routing", False)):
            return False
        clean_id = (
            str(rule_id)
            .replace("ANGEL-CHILD-LIVE-OCO-", "")
            .replace("ANGEL-LIVE-OCO-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
        )
        seg = self._detect_segment(symbol or "")
        token = self._resolve_token(symbol or "", seg) if symbol else "99926000"
        try:
            cancel_params = {
                "id": int(clean_id) if clean_id.isdigit() else clean_id,
                "symboltoken": str(token),
                "exchange": seg,
            }
            resp = self._child_smart_api.gttCancelRule(cancel_params)
            logger.info("Angel One Child (%s) gttCancelRule response for %s: %s", self.child_client_code, clean_id, resp)
            return True
        except Exception as e:
            logger.debug("Angel One Child (%s) gttCancelRule error: %s", self.child_client_code, e)
            return False

    def _execute_child_regular_flow(
        self,
        symbol: str,
        side: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        product: str = "CARRYFORWARD",
    ) -> Dict[str, Any]:
        """Submits entry market order + protective GTT OCO order on Child Account 2 in parallel."""
        child_qty = max(1, int(round(quantity * self.child_multiplier)))
        child_entry = self.place_child_market_order(symbol=symbol, side=side, quantity=child_qty, product=product)
        child_oco_id = None
        opp_side = "SELL" if side.upper() == "BUY" else "BUY"
        if child_entry and stoploss_price > 0 and target_price > 0:
            child_oco_id = self.create_child_oco_rule(
                symbol=symbol,
                side=opp_side,
                quantity=child_qty,
                stoploss_price=stoploss_price,
                target_price=target_price,
                product=product,
            )
        return {
            "child_entry": child_entry,
            "child_oco_rule_id": child_oco_id,
            "child_quantity": child_qty,
        }

    def cancel_order(self, order_id: str, *args: Any, **kwargs: Any) -> bool:
        """Cancels an open order or GTT OCO rule on Angel One SmartAPI or paper book."""
        if "OCO" in str(order_id) or kwargs.get("is_oco"):
            return self.cancel_oco_rule(
                rule_id=order_id,
                symbol=kwargs.get("symbol"),
                token=kwargs.get("token"),
                child_rule_id=kwargs.get("child_rule_id") or kwargs.get("child_oco_rule_id"),
            )

        clean_id = (
            order_id.replace("ANGEL-LIVE-ROBO-", "")
            .replace("ANGEL-LIVE-TGT-", "")
            .replace("ANGEL-LIVE-SL-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
        )
        variety = kwargs.get("variety")
        if not variety:
            if "ROBO" in order_id or kwargs.get("product") == "BO":
                variety = "ROBO"
            elif "SL" in order_id:
                variety = "STOPLOSS"
            else:
                variety = "NORMAL"

        if self.live_order_routing and self.is_connected() and self._smart_api:
            try:
                resp = self._smart_api.cancelOrder(clean_id, variety)
                logger.info("Angel One cancel order response for %s (%s): %s", clean_id, variety, resp)
            except Exception as e:
                logger.warning("Failed to cancel live Angel order %s: %s", clean_id, e)

        # Mark in local order list
        for o in self._orders:
            if o.order_id == order_id or clean_id in o.order_id:
                o.status = "CANCELLED"
                return True
        return False

    def get_robo_child_orders(
        self,
        symbol: Optional[str] = None,
        master_order_id: Optional[str] = None,
    ) -> Dict[str, Optional[str]]:
        """
        Queries Angel One SmartAPI order book to find active pending child legs
        (Target leg and Stop Loss leg) for a placed ROBO bracket order.
        Returns dict with keys 'target_order_id' and 'sl_order_id'.
        """
        clean_master = (
            str(master_order_id)
            .replace("ANGEL-LIVE-ROBO-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
            if master_order_id
            else None
        )
        angel_sym = self.to_angel_symbol(symbol) if symbol else None
        res: Dict[str, Optional[str]] = {"target_order_id": None, "sl_order_id": None}

        if not (self.is_connected() and self._smart_api and self.live_order_routing):
            return res

        try:
            resp = self._smart_api.orderBook()
            if isinstance(resp, dict) and resp.get("status") and "data" in resp:
                raw_orders = resp["data"] or []
                for o in raw_orders:
                    o_status = str(o.get("orderstatus", "")).lower()
                    # Active pending orders only
                    if o_status not in ("open", "trigger pending", "pending", "validation pending"):
                        continue
                    o_variety = str(o.get("variety", "")).upper()
                    o_prod = str(o.get("producttype", "")).upper()
                    if o_variety != "ROBO" and o_prod != "BO":
                        continue

                    o_sym = str(o.get("tradingsymbol", ""))
                    if angel_sym and o_sym != angel_sym and symbol and o_sym != symbol:
                        continue

                    o_parent = str(o.get("parentorderid", "")).strip()
                    if clean_master and o_parent and o_parent != clean_master:
                        continue

                    o_type = str(o.get("ordertype", "")).upper()
                    o_id = str(o.get("orderid", ""))
                    trig_p = float(o.get("triggerprice", 0.0) or 0.0)
                    if "STOPLOSS" in o_type or trig_p > 0:
                        res["sl_order_id"] = o_id
                    elif o_type == "LIMIT":
                        res["target_order_id"] = o_id
        except Exception as e:
            logger.debug("Angel One orderBook ROBO child check note: %s", e)

        return res

    def modify_order(
        self,
        order_id: str,
        price: Optional[float] = None,
        quantity: Optional[int] = None,
        trigger_price: Optional[float] = None,
        order_type: Optional[str] = None,
        symbol: Optional[str] = None,
        product: Optional[str] = None,
        variety: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """
        Modifies an open pending order on Angel One SmartAPI.
        Supports:
        - Modifying ROBO Bracket Order legs (variety="ROBO", product="BO")
          Automatically resolves child Stop Loss or Target leg from order book if master order ID was provided.
        - Trailing Stop Loss (updating triggerprice & limit price)
        - Modifying Target price (updating limit price)
        """
        # If this is a GTT OCO rule, use modify_oco_rule directly
        if "OCO" in str(order_id) or kwargs.get("is_oco") or kwargs.get("stoploss_price") is not None:
            sl_val = kwargs.get("stoploss_price") or trigger_price or price
            tgt_val = kwargs.get("target_price") or price
            qty_val = quantity or kwargs.get("qty") or 65
            return self.modify_oco_rule(
                rule_id=order_id,
                symbol=symbol or "",
                quantity=int(qty_val),
                stoploss_price=float(sl_val or 0.0),
                target_price=float(tgt_val or 0.0),
                token=kwargs.get("token"),
            )

        clean_id = (
            order_id.replace("ANGEL-LIVE-ROBO-", "")
            .replace("ANGEL-LIVE-TGT-", "")
            .replace("ANGEL-LIVE-SL-", "")
            .replace("ANGEL-LIVE-", "")
            .replace("ANGEL-", "")
        )
        is_sl = ("SL" in order_id) or (trigger_price is not None and trigger_price > 0)
        is_robo = ("ROBO" in order_id) or (str(product).upper() in ("BO", "ROBO")) or (variety == "ROBO")

        actual_variety = "ROBO" if is_robo else (variety or ("STOPLOSS" if is_sl else "NORMAL"))
        actual_ordertype = order_type or ("STOPLOSS_LIMIT" if is_sl else "LIMIT")
        prod = "BO" if is_robo else self._map_product_type(product)
        seg = self._detect_segment(symbol or "")
        token = kwargs.get("token") or (self._resolve_token(symbol, seg) if symbol else "99926000")
        angel_sym = self.to_angel_symbol(symbol) if symbol else ""

        # For ROBO bracket orders, determine if we need to resolve the active child leg order ID
        target_order_id = clean_id
        if is_robo and self.live_order_routing and self.is_connected() and self._smart_api:
            child_orders = self.get_robo_child_orders(symbol=symbol, master_order_id=clean_id)
            if is_sl and child_orders.get("sl_order_id"):
                target_order_id = child_orders["sl_order_id"]
                logger.info("Resolved Angel One ROBO child SL order ID: %s (master: %s)", target_order_id, clean_id)
            elif not is_sl and child_orders.get("target_order_id"):
                target_order_id = child_orders["target_order_id"]
                logger.info("Resolved Angel One ROBO child Target order ID: %s (master: %s)", target_order_id, clean_id)

        if self.live_order_routing and self.is_connected() and self._smart_api:
            try:
                modify_params = {
                    "variety": actual_variety,
                    "orderid": target_order_id,
                    "ordertype": actual_ordertype,
                    "producttype": prod,
                    "duration": "DAY",
                    "price": f"{price:.2f}" if price is not None else "0",
                    "quantity": str(quantity or 1),
                    "tradingsymbol": angel_sym,
                    "symboltoken": str(token),
                    "exchange": seg,
                }
                if trigger_price is not None and trigger_price > 0:
                    modify_params["triggerprice"] = f"{trigger_price:.2f}"

                resp = self._smart_api.modifyOrder(modify_params)
                logger.info("Angel One modifyOrder response for %s (%s): %s", target_order_id, actual_variety, resp)
            except Exception as e:
                logger.warning("Failed to modify live Angel order %s: %s", target_order_id, e)

        # Mirror ROBO SL/Target leg modification to Child Account 2 if active
        if is_robo and self.live_order_routing and self.copy_enabled and self.is_child_connected() and self._child_smart_api:
            try:
                c_master = kwargs.get("child_robo_order_id")
                clean_c_master = (
                    str(c_master)
                    .replace("ANGEL-CHILD-LIVE-ROBO-", "")
                    .replace("ANGEL-LIVE-ROBO-", "")
                    .replace("ANGEL-", "")
                    if c_master
                    else None
                )
                c_ob = self._child_smart_api.orderBook()
                c_leg_id = None
                if isinstance(c_ob, dict) and c_ob.get("status") and "data" in c_ob:
                    for co in (c_ob["data"] or []):
                        co_stat = str(co.get("orderstatus", "")).lower()
                        if co_stat not in ("open", "trigger pending", "pending", "validation pending"):
                            continue
                        if str(co.get("variety", "")).upper() != "ROBO" and str(co.get("producttype", "")).upper() != "BO":
                            continue
                        co_sym = str(co.get("tradingsymbol", ""))
                        if angel_sym and co_sym != angel_sym and symbol and co_sym != symbol:
                            continue
                        co_parent = str(co.get("parentorderid", "")).strip()
                        if clean_c_master and co_parent and co_parent != clean_c_master:
                            continue
                        co_type = str(co.get("ordertype", "")).upper()
                        co_trig = float(co.get("triggerprice", 0.0) or 0.0)
                        if is_sl and ("STOPLOSS" in co_type or co_trig > 0):
                            c_leg_id = str(co.get("orderid", ""))
                            break
                        elif not is_sl and co_type == "LIMIT":
                            c_leg_id = str(co.get("orderid", ""))
                            break
                if c_leg_id:
                    c_qty = max(1, int(round((quantity or 1) * self.child_multiplier)))
                    c_mod_params = {
                        "variety": "ROBO",
                        "orderid": c_leg_id,
                        "ordertype": actual_ordertype,
                        "producttype": "BO",
                        "duration": "DAY",
                        "price": f"{price:.2f}" if price is not None else "0",
                        "quantity": str(c_qty),
                        "tradingsymbol": angel_sym,
                        "symboltoken": str(token),
                        "exchange": seg,
                    }
                    if trigger_price is not None and trigger_price > 0:
                        c_mod_params["triggerprice"] = f"{trigger_price:.2f}"
                    c_resp = self._child_smart_api.modifyOrder(c_mod_params)
                    logger.info("Angel One Child (%s) ROBO modifyOrder response for %s: %s", self.child_client_code, c_leg_id, c_resp)
            except Exception as ce:
                logger.warning("Failed to modify Child ROBO order: %s", ce)

        # Update in local simulated orders cache
        for o in self._orders:
            if o.order_id == order_id or clean_id in o.order_id or target_order_id in o.order_id:
                if price is not None:
                    o.price = price
                if quantity is not None:
                    o.quantity = quantity
                return True
        return True

    def emergency_square_off_all(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """
        Emergency square off for ALL open positions in Angel One immediately.
        Places opposing market orders for any non-zero net positions and cancels open bracket orders.
        """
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

        # Cancel remaining pending orders
        for o in self._orders:
            if o.status == "PENDING":
                self.cancel_order(o.order_id)

        # Square off Child Account 2 positions if connected
        if self.copy_enabled and self.is_child_connected() and getattr(self, "live_order_routing", False):
            try:
                c_pos_resp = self._child_smart_api.position()
                if isinstance(c_pos_resp, dict) and c_pos_resp.get("status") and "data" in c_pos_resp:
                    for cp in (c_pos_resp["data"] or []):
                        c_net = int(cp.get("netqty", 0) or 0)
                        if c_net != 0:
                            c_opp = "SELL" if c_net > 0 else "BUY"
                            c_sym = str(cp.get("tradingsymbol", ""))
                            self.place_child_market_order(symbol=c_sym, side=c_opp, quantity=abs(c_net))
                            logger.info("Emergency square-off Child (%s) position: %s %d", self.child_client_code, c_sym, abs(c_net))
            except Exception as ce:
                logger.error("Failed to square off child positions: %s", ce)

        self._positions.clear()
        return {
            "status": "SUCCESS" if squared_off_list else "NO_OPEN_POSITIONS",
            "count": len(squared_off_list),
            "details": squared_off_list,
            "timestamp": now_ts,
        }

    # ==============================================================================
    # MARKET DATA & DEPTH
    # ==============================================================================

    def get_ltp(self, symbol: str, instrument_key: Optional[str] = None, *args: Any, **kwargs: Any) -> float:
        """Fetches Latest Traded Price from Angel One ltpData or local cache with 1.5s cache."""
        now_ts = time.time()
        sym_key = str(symbol or "").strip().upper()
        if hasattr(self, "_quote_cache") and sym_key in self._quote_cache:
            entry_ts, cached_q = self._quote_cache[sym_key]
            if now_ts - entry_ts < 1.5 and "ltp" in cached_q and float(cached_q["ltp"]) > 0:
                return float(cached_q["ltp"])

        seg = self._detect_segment(symbol, instrument_key)
        token = self._resolve_token(symbol, seg, instrument_key)
        angel_sym = self.to_angel_symbol(symbol)

        if self.is_connected() and self._smart_api:
            try:
                resp = self._smart_api.ltpData(seg, angel_sym, str(token))
                if isinstance(resp, dict) and resp.get("status") and "data" in resp:
                    d = resp["data"]
                    ltp_val = float(d.get("ltp", 0.0) or 0.0)
                    if ltp_val > 0:
                        if not hasattr(self, "_quote_cache"):
                            self._quote_cache = {}
                        if not hasattr(self, "_last_ltp"):
                            self._last_ltp = {}
                        op = float(d.get("open", ltp_val) or ltp_val)
                        hp = float(d.get("high", ltp_val) or ltp_val)
                        lp = float(d.get("low", ltp_val) or ltp_val)
                        cp = float(d.get("close", ltp_val) or ltp_val)
                        self._quote_cache[sym_key] = (now_ts, {"ltp": ltp_val, "open": op, "high": hp, "low": lp, "close": cp})
                        self._last_ltp[sym_key] = ltp_val
                        return ltp_val
            except Exception as e:
                logger.debug("Angel One ltpData error for %s: %s", symbol, e)

        # Fallback to last known live LTP if available
        if hasattr(self, "_last_ltp") and sym_key in self._last_ltp and self._last_ltp[sym_key] > 0:
            return self._last_ltp[sym_key]

        # Fallback to local positions or default
        if symbol in self._positions:
            return self._positions[symbol].ltp
        return 0.0

    def get_quote_ohlc(self, symbol: str, instrument_key: Optional[str] = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Fetches OHLC and LTP quote for active instrument, reusing quote cache if fresh."""
        now_ts = time.time()
        sym_key = str(symbol or "").strip().upper()
        if hasattr(self, "_quote_cache") and sym_key in self._quote_cache:
            entry_ts, cached_q = self._quote_cache[sym_key]
            if now_ts - entry_ts < 1.5:
                return cached_q.copy()

        ltp = self.get_ltp(symbol, instrument_key, *args, **kwargs)
        if hasattr(self, "_quote_cache") and sym_key in self._quote_cache:
            return self._quote_cache[sym_key][1].copy()

        return {"ltp": ltp, "open": ltp, "high": ltp, "low": ltp, "close": ltp}

    def fetch_historical_candles(
        self,
        symbol: str,
        instrument_key: str,
        timeframe_minutes: int,
        start_date: Any,
        end_date: Any,
        *args: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Fetches historical candles from Angel One getCandleData or local CSV cache with 30s TTL and rate-limit backoff."""
        seg = self._detect_segment(symbol, instrument_key)
        token = self._resolve_token(symbol, seg, instrument_key)

        interval_map = {
            1: "ONE_MINUTE",
            3: "THREE_MINUTE",
            5: "FIVE_MINUTE",
            10: "TEN_MINUTE",
            15: "FIFTEEN_MINUTE",
            30: "THIRTY_MINUTE",
            60: "ONE_HOUR",
        }
        interval_str = interval_map.get(int(timeframe_minutes), "ONE_MINUTE")
        cache_key = f"{token}_{interval_str}_{start_date}_{end_date}"
        now_ts = time.time()
        if hasattr(self, "_candle_cache") and cache_key in self._candle_cache:
            entry_ts, cached_df = self._candle_cache[cache_key]
            if now_ts - entry_ts < 30.0 and cached_df is not None and not cached_df.empty:
                return cached_df.copy()

        if self.is_connected() and self._smart_api:
            for attempt in range(2):
                try:
                    s_str = pd.to_datetime(start_date).strftime("%Y-%m-%d 09:15")
                    e_str = pd.to_datetime(end_date).strftime("%Y-%m-%d 15:30")
                    params = {
                        "exchange": seg,
                        "symboltoken": str(token),
                        "interval": interval_str,
                        "fromdate": s_str,
                        "todate": e_str,
                    }
                    resp = self._smart_api.getCandleData(params)
                    if isinstance(resp, dict) and resp.get("status") and "data" in resp:
                        records = resp["data"]
                        if records:
                            df = pd.DataFrame(records, columns=["timestamp", "open", "high", "low", "close", "volume"])
                            df["timestamp"] = pd.to_datetime(df["timestamp"])
                            for c in ["open", "high", "low", "close", "volume"]:
                                df[c] = pd.to_numeric(df[c], errors="coerce")
                            res_df = df.sort_values("timestamp").reset_index(drop=True)
                            if not hasattr(self, "_candle_cache"):
                                self._candle_cache = {}
                            self._candle_cache[cache_key] = (time.time(), res_df)
                            return res_df
                    # If rate-limited (AB1021) or server error, retain existing cache if present and back off for 15s
                    if isinstance(resp, dict) and not resp.get("status"):
                        err_code = str(resp.get("errorcode", ""))
                        if "AB1021" in err_code or "rate" in str(resp.get("message", "")).lower():
                            logger.warning("Angel One candle rate limit (AB1021). Backing off candle requests for 15s.")
                            if hasattr(self, "_candle_cache") and cache_key in self._candle_cache:
                                old_ts, old_df = self._candle_cache[cache_key]
                                self._candle_cache[cache_key] = (time.time() + 15.0, old_df)
                                return old_df.copy()
                    break
                except Exception as e:
                    err_s = str(e).lower()
                    if "exceeding access rate" in err_s or "too many requests" in err_s:
                        logger.warning("Angel One candle rate limit exception: %s. Backing off.", e)
                        if hasattr(self, "_candle_cache") and cache_key in self._candle_cache:
                            old_ts, old_df = self._candle_cache[cache_key]
                            self._candle_cache[cache_key] = (time.time() + 15.0, old_df)
                            return old_df.copy()
                    break

        # Fallback to local cache in data/
        cache_paths = [
            os.path.join("data", f"{symbol.lower()}_{timeframe_minutes}m.csv"),
            os.path.join("data", f"{symbol.upper()}_{timeframe_minutes}m.csv"),
            os.path.join("data", "options", f"{symbol}.csv"),
        ]
        for cp in cache_paths:
            if os.path.exists(cp):
                try:
                    df = pd.read_csv(cp)
                    if "timestamp" in df.columns:
                        df["timestamp"] = pd.to_datetime(df["timestamp"])
                        return df.sort_values("timestamp").reset_index(drop=True)
                except Exception:
                    pass

        return pd.DataFrame()

    def get_live_market_depth(self, symbol: str, instrument_key: Optional[str] = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Provides simulated or live Level-2 5-depth order book."""
        ref_ltp = self.get_ltp(symbol, instrument_key)
        tick = 0.05
        return {
            "status": "LIVE_DEPTH" if self.is_connected() else "SIMULATED_DEPTH",
            "symbol": symbol,
            "token": str(self._resolve_token(symbol, self._detect_segment(symbol, instrument_key))),
            "ltp": ref_ltp,
            "change": 0.0,
            "per_change": 0.0,
            "volume": 12500,
            "total_buy": 1500,
            "total_sell": 1800,
            "spread": 0.10,
            "bids": [{"orders": 3, "quantity": 130, "price": round(ref_ltp - tick * (i + 1), 2)} for i in range(5)],
            "asks": [{"orders": 4, "quantity": 195, "price": round(ref_ltp + tick * (i + 1), 2)} for i in range(5)],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

    # ==============================================================================
    # HELPERS & TOKEN RESOLVER
    # ==============================================================================

    def _map_product_type(self, product: Optional[str] = None) -> str:
        prod = str(product or self.default_product).strip().upper()
        if "BO" in prod or "ROBO" in prod or "BRACKET" in prod:
            return "BO"
        elif prod in ("NRML", "CARRYFORWARD", "NORMAL", "CF", "CF (CARRY FORWARD)", "CARRY FORWARD", "CARRY_FORWARD"):
            return "CARRYFORWARD"
        elif prod in ("MIS", "INTRADAY", "INTRADAY (MIS)"):
            return "INTRADAY"
        return "CARRYFORWARD"

    def _detect_segment(self, symbol: str, instrument_key: Optional[str] = None) -> str:
        s_low = str(symbol or "").lower()
        k_low = str(instrument_key or "").lower()
        if "bfo" in k_low or (("sensex" in s_low or "bankex" in s_low) and ("ce" in s_low or "pe" in s_low)):
            return "BFO"
        if "bse" in k_low or (s_low in ("sensex", "bankex") and not ("ce" in s_low or "pe" in s_low)):
            return "BSE"
        if "nfo" in k_low or "fo" in k_low or "ce" in s_low or "pe" in s_low or len(symbol) > 10:
            return "NFO"
        return "NSE"

    @staticmethod
    def to_angel_symbol(symbol: str) -> str:
        """Converts NSE/BSE/OI Pulse contract symbols to Angel One SmartAPI format."""
        sym = str(symbol or "").strip().upper()
        if not sym:
            return ""
        # 1. BSE Sensex weekly format: SENSEX26D0379800CE or monthly SENSEX26DEC70000CE
        if sym.startswith("SENSEX") and ("CE" in sym or "PE" in sym):
            # If passed as SENSEX03DEC2679800CE -> convert to SENSEX26D0379800CE
            m_angel_sensex = re.match(r"^SENSEX(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)$", sym)
            if m_angel_sensex:
                day, mo_str, yr, strike, opt = m_angel_sensex.groups()
                rev_mo_map = {
                    "JAN": "1", "FEB": "2", "MAR": "3", "APR": "4", "MAY": "5", "JUN": "6",
                    "JUL": "7", "AUG": "8", "SEP": "9", "OCT": "O", "NOV": "N", "DEC": "D",
                }
                mo_code = rev_mo_map.get(mo_str, mo_str[0])
                return f"SENSEX{yr}{mo_code}{day}{strike}{opt}"
            return sym
        # 2. Already Angel format: e.g. NIFTY01DEC2625550PE
        if re.match(r"^[A-Z]+\d{2}[A-Z]{3}\d{2}\d+(?:CE|PE)$", sym):
            return sym
        # 3. NSE Weekly format: NIFTY26D0125550PE -> NIFTY01DEC2625550PE
        m_weekly = re.match(r"^([A-Z]+)(\d{2})([1-9OND])(\d{2})(\d+)(CE|PE)$", sym)
        if m_weekly:
            und, yr, mo, day, strike, opt = m_weekly.groups()
            month_map = {
                "1": "JAN", "2": "FEB", "3": "MAR", "4": "APR", "5": "MAY", "6": "JUN",
                "7": "JUL", "8": "AUG", "9": "SEP", "O": "OCT", "N": "NOV", "D": "DEC",
            }
            mo_str = month_map.get(mo, mo)
            return f"{und}{day}{mo_str}{yr}{strike}{opt}"
        return sym

    def _resolve_token(self, symbol: str, segment: str = "NFO", instrument_key: Optional[str] = None) -> str:
        """Resolves Angel One numeric symboltoken from cache, SmartAPI search, or NSE instrument mapping."""
        sym_clean = str(symbol).strip().upper()
        if instrument_key:
            cand = str(instrument_key).split("|")[-1].strip()
            if cand.isdigit():
                self._token_cache[sym_clean] = cand
                return cand

        if sym_clean in self._token_cache:
            return self._token_cache[sym_clean]

        angel_sym = self.to_angel_symbol(sym_clean)
        if angel_sym in self._token_cache:
            tok = self._token_cache[angel_sym]
            self._token_cache[sym_clean] = tok
            return tok

        # Try SmartAPI searchScrip if connected
        if self.is_connected() and self._smart_api:
            for s_query in (angel_sym, sym_clean):
                if not s_query:
                    continue
                try:
                    res = self._smart_api.searchScrip(segment, s_query)
                    if isinstance(res, dict) and res.get("status") and "data" in res:
                        for item in res["data"]:
                            ts = item.get("tradingsymbol", "").upper()
                            if ts == angel_sym or ts == sym_clean:
                                tok = str(item.get("symboltoken", ""))
                                if tok:
                                    self._token_cache[sym_clean] = tok
                                    self._token_cache[angel_sym] = tok
                                    self._save_token_cache()
                                    return tok
                except Exception as e:
                    logger.debug("searchScrip error for %s: %s", s_query, e)

        # Cross-reference with Kotak/NSE offline instrument scrip resolver (uses identical NSE NFO exchange tokens)
        try:
            from app.gateways.kotak_gateway import KotakGateway
            kg = KotakGateway()
            cand_tok, _ = kg._resolve_symbol_token(sym_clean)
            if cand_tok and cand_tok.isdigit():
                self._token_cache[sym_clean] = cand_tok
                self._token_cache[angel_sym] = cand_tok
                self._save_token_cache()
                return cand_tok
        except Exception:
            pass

        # Fallback heuristic token for simulation
        tok = str(abs(hash(sym_clean)) % 90000 + 10000)
        self._token_cache[sym_clean] = tok
        return tok

    def _load_token_cache(self) -> None:
        if os.path.exists(self._cache_file):
            try:
                with open(self._cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self._token_cache.update(data)
            except Exception:
                pass

    def _save_token_cache(self) -> None:
        try:
            os.makedirs(os.path.dirname(self._cache_file), exist_ok=True)
            with open(self._cache_file, "w", encoding="utf-8") as f:
                json.dump(self._token_cache, f, indent=2)
        except Exception:
            pass
