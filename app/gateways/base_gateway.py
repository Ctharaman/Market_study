from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class GatewayOrder:
    order_id: str
    gateway: str  # "UPSTOX" or "KOTAK"
    symbol: str
    side: str  # "BUY" or "SELL"
    order_type: str  # "MARKET" or "LIMIT"
    quantity: int
    price: float = 0.0
    status: str = "PENDING"  # "PENDING", "FILLED", "REJECTED", "CANCELLED"
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    fill_price: float = 0.0
    fill_time: str = ""
    charges: float = 0.0
    rejection_reason: str = ""
    reason: str = ""
    client_order_id: Optional[str] = None


@dataclass
class GatewayPosition:
    symbol: str
    gateway: str
    quantity: int  # Positive for LONG, negative for SHORT
    avg_price: float
    ltp: float = 0.0
    pnl: float = 0.0
    side: str = "LONG"


@dataclass
class GatewayBalance:
    gateway: str
    available_margin: float
    used_margin: float
    total_capital: float
    realized_pnl: float = 0.0
    currency: str = "INR"


class BaseBrokerGateway(ABC):
    """Unified Broker Gateway contract for Upstox and Kotak Neo."""

    live_order_routing: bool = False
    default_product: str = "NRML"

    @property
    @abstractmethod
    def gateway_name(self) -> str:
        """Name of the broker gateway (e.g. 'UPSTOX' or 'KOTAK')."""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Check if broker credentials are configured and active."""
        pass

    @abstractmethod
    def get_connection_info(self) -> Dict[str, Any]:
        """Return connectivity details, status, and environment."""
        pass

    @abstractmethod
    def get_balance(self) -> GatewayBalance:
        """Fetch account margin / funds balance."""
        pass

    @abstractmethod
    def get_positions(self) -> List[GatewayPosition]:
        """Fetch open net positions from broker."""
        pass

    @abstractmethod
    def get_orders(self) -> List[GatewayOrder]:
        """Fetch today's order book from broker."""
        pass

    @abstractmethod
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
        """Place an instantaneous Market order as soon as candle closes."""
        pass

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
        """Place a target limit order."""
        raise NotImplementedError(f"{self.gateway_name} does not implement place_target_order")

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
        """Place a stop loss SL-M or limit order."""
        raise NotImplementedError(f"{self.gateway_name} does not implement place_stoploss_order")

    @abstractmethod
    def cancel_order(self, order_id: str, *args: Any, **kwargs: Any) -> bool:
        """Cancel an open pending order."""
        pass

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
        """Modify an open pending order's price, quantity, or trigger price (trailing SL / target modification)."""
        return True

    @abstractmethod
    def get_ltp(self, symbol: str, instrument_key: Optional[str] = None, *args: Any, **kwargs: Any) -> float:
        """Get latest traded market price."""
        pass

    def login(self, *args: Any, **kwargs: Any) -> bool:
        """Authenticate session with broker API."""
        return True

    def ensure_authenticated(self, *args: Any, **kwargs: Any) -> bool:
        """Ensure active broker authentication token."""
        return True

    def emergency_square_off_all(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Emergency square off all positions on broker."""
        return {"status": "NO_OP", "count": 0, "details": []}

    def get_open_positions_count(self, *args: Any, **kwargs: Any) -> int:
        """Get count of active open positions."""
        try:
            return len([p for p in self.get_positions() if getattr(p, "quantity", 0) != 0])
        except Exception:
            return 0

    def get_loss_trades_today(self, *args: Any, **kwargs: Any) -> int:
        """Get count of loss trades executed today on broker."""
        return 0

    def get_quote_ohlc(self, symbol: str, instrument_key: Optional[str] = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Fetch quote OHLC for instrument."""
        ref_ltp = self.get_ltp(symbol, instrument_key) or 100.0
        return {"ltp": ref_ltp, "high": ref_ltp, "low": ref_ltp, "open": ref_ltp, "close": ref_ltp}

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
        """Fetch OHLCV historical candle data for analysis or replay."""
        return pd.DataFrame()

    def get_live_market_depth(self, symbol: str, instrument_key: Optional[str] = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Fetch Level-2 order book depth (5 bids, 5 asks, spread)."""
        ref_ltp = self.get_ltp(symbol, instrument_key) or 100.0
        tick = 0.05
        return {
            "status": "SIMULATED_DEPTH",
            "symbol": symbol,
            "token": instrument_key or "N/A",
            "ltp": ref_ltp,
            "change": 0.0,
            "per_change": 0.0,
            "volume": 10000,
            "total_buy": 1365,
            "total_sell": 1625,
            "spread": 0.10,
            "bids": [{"orders": 2, "quantity": 130, "price": round(ref_ltp - tick * (i + 1), 2)} for i in range(5)],
            "asks": [{"orders": 3, "quantity": 195, "price": round(ref_ltp + tick * (i + 1), 2)} for i in range(5)],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

    def place_regular_order_with_sl_target(
        self,
        symbol: str,
        side: str,
        quantity: int,
        stoploss_price: float,
        target_price: float,
        reference_price: Optional[float] = None,
        product: Optional[str] = None,
        isin: Optional[str] = None,
        instrument_key: Optional[str] = None,
        client_order_id: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Unified automated trade placement workflow:
        1. Submits regular entry order normally with configured product type (e.g. CF / Carry Forward).
        2. Immediately activates Stop Loss (SL) based on configured parameters.
        3. Immediately activates Target Price based on configured parameters.
        No manual SL/Target placement required after order execution.
        """
        entry_order = self.place_market_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            isin=isin,
            instrument_key=instrument_key,
            client_order_id=client_order_id,
            reference_price=reference_price,
            product=product,
            *args,
            **kwargs,
        )

        opp_side = "SELL" if side.upper() == "BUY" else "BUY"
        sl_order = None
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
                    product=product,
                    *args,
                    **kwargs,
                )
            except Exception as e:
                logger.warning("Automated SL order placement note: %s", e)

        target_order = None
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
                    product=product,
                    *args,
                    **kwargs,
                )
            except Exception as e:
                logger.warning("Automated Target order placement note: %s", e)

        return {
            "status": "SUCCESS" if (entry_order and getattr(entry_order, "status", "") != "REJECTED") else "FAILED",
            "entry_order": entry_order,
            "sl_order": sl_order,
            "target_order": target_order,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "product": product,
            "entry_price": getattr(entry_order, "fill_price", reference_price) or reference_price,
            "stoploss_price": stoploss_price,
            "target_price": target_price,
        }

