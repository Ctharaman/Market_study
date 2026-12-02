import pytest
import datetime as dt
import pandas as pd
from unittest.mock import MagicMock
from app.gateways.gateway_factory import get_gateway, list_supported_gateways
from app.gateways.upstox_gateway import UpstoxGateway
from app.gateways.kotak_gateway import KotakGateway


def test_gateway_factory():
    assert "UPSTOX" in list_supported_gateways()
    assert "KOTAK" in list_supported_gateways()

    gw_upstox = get_gateway("UPSTOX")
    assert isinstance(gw_upstox, UpstoxGateway)
    assert gw_upstox.gateway_name == "UPSTOX"

    gw_kotak = get_gateway("KOTAK")
    assert isinstance(gw_kotak, KotakGateway)
    assert gw_kotak.gateway_name == "KOTAK"


def test_upstox_gateway_operations():
    gw = UpstoxGateway()
    info = gw.get_connection_info()
    assert "gateway" in info
    assert info["gateway"] == "Upstox Pro v2"

    balance = gw.get_balance()
    assert balance.gateway == "UPSTOX"
    assert balance.total_capital >= 100000.0

    # Place Market Order
    order = gw.place_market_order(
        symbol="NIFTY26OCT22500PE",
        side="BUY",
        quantity=65,
        reference_price=185.0,
    )
    assert order.status == "FILLED"
    assert order.gateway == "UPSTOX"
    assert order.quantity == 65
    assert order.fill_price > 0
    assert order.charges > 0

    positions = gw.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "NIFTY26OCT22500PE"
    assert positions[0].quantity == 65


def test_kotak_gateway_operations():
    gw = KotakGateway()
    info = gw.get_connection_info()
    assert "gateway" in info
    assert info["gateway"] == "Kotak Neo API"
    assert "Trade Free" in info["brokerage_plan"]

    balance = gw.get_balance()
    assert balance.gateway == "KOTAK"

    # Place Market Order
    order = gw.place_market_order(
        symbol="NIFTY26OCT22500PE",
        side="SELL",
        quantity=65,
        reference_price=185.0,
    )
    assert order.status == "FILLED"
    assert order.gateway == "KOTAK"
    assert order.quantity == 65
    assert "KOTAK-PAPER" in order.order_id or "KOTAK-NEO" in order.order_id

    positions = gw.get_positions()
    assert len(positions) == 1
    assert positions[0].quantity == -65


def test_kotak_dynamic_instruments():
    gw = KotakGateway()
    # Test smart search with parsed query
    results = gw.smart_search_instruments("NIFTY 22500 PE")
    assert isinstance(results, list)
    if results:
        r = results[0]
        assert "tradingsymbol" in r
        assert "lot_size" in r
        assert "instrument_key" in r
        assert r["lot_size"] > 0
        assert "22500" in r["tradingsymbol"] or "PE" in r["tradingsymbol"]

    # Test expiries
    expiries = gw.get_expiries("NIFTY")
    assert isinstance(expiries, list)
    if expiries:
        assert len(expiries) > 0
        assert "-" in expiries[0]  # e.g. YYYY-MM-DD format


def test_kotak_fetch_historical_candles_chunking():
    import datetime as dt
    from unittest.mock import MagicMock

    gw = KotakGateway()
    mock_client = MagicMock()

    # Mock historical_data response for two chunks
    def mock_hist(neosymbol, interval, from_date, to_date):
        return {
            "status": "SUCCESS",
            "data": {
                "candles": [
                    [f"{from_date}T09:16:00+05:30", 100.0, 105.0, 99.0, 104.0, 5000],
                    [f"{to_date}T15:30:00+05:30", 104.0, 106.0, 103.0, 105.5, 4500],
                ]
            },
        }

    mock_client.historical_data.side_effect = mock_hist
    gw._client = mock_client

    # Request 37-day range (which triggers >= 2 chunks of <= 25 days)
    df = gw.fetch_historical_candles(
        symbol="NIFTY26OCT22500PE",
        instrument_key="nse_fo|51331",
        timeframe_minutes=1,
        start_date=dt.date(2026, 9, 1),
        end_date=dt.date(2026, 10, 7),
    )

    assert not df.empty
    assert mock_client.historical_data.call_count >= 2
    # Verify chunks stay within 25 days
    for call in mock_client.historical_data.call_args_list:
        c_kwargs = call.kwargs
        c_from = dt.date.fromisoformat(c_kwargs["from_date"])
        c_to = dt.date.fromisoformat(c_kwargs["to_date"])
        assert (c_to - c_from).days <= 25


def test_kotak_prevents_invalid_neosymbol_call():
    """Verifies that non-numeric tokens like 'NIFTY' are NEVER sent to Kotak API."""
    gw = KotakGateway()
    mock_client = MagicMock()
    gw._client = mock_client

    # 1. get_live_market_depth with non-numeric unresolvable token
    depth = gw.get_live_market_depth(symbol="UNKNOWN_XYZ", instrument_key="NSE_FO|UNKNOWN_XYZ")
    assert depth is not None
    # quotes MUST NOT have been called for unresolvable non-numeric token
    assert mock_client.quotes.call_count == 0

    # 1b. get_live_market_depth with "NIFTY" (resolves to numeric token 26000, never raw "NIFTY")
    depth_nifty = gw.get_live_market_depth(symbol="NIFTY", instrument_key="NSE_FO|NIFTY")
    assert depth_nifty is not None
    for call in mock_client.quotes.call_args_list:
        assert "NIFTY" not in str(call)

    # 2. fetch_historical_candles with non-numeric token
    df = gw.fetch_historical_candles(
        symbol="NIFTY",
        instrument_key="NSE_FO|NIFTY",
        timeframe_minutes=5,
        start_date=dt.date(2026, 10, 26),
        end_date=dt.date(2026, 10, 26),
    )
    # historical_data MUST NOT have been called with "nse_fo|NIFTY"
    for call in mock_client.historical_data.call_args_list:
        assert "nse_fo|NIFTY" not in str(call)


def test_kotak_bracket_order_product_routing():
    gw = KotakGateway()
    mock_client = MagicMock()
    mock_client.place_order.return_value = {"nOrdNo": "2611250001"}
    gw._client = mock_client
    gw.live_order_routing = True
    gw.ensure_authenticated = MagicMock(return_value=True)

    # 1. Market order with NRML
    gw.place_market_order("NIFTY26D0126250CE", "BUY", 65, reference_price=138.0, product="NRML")
    args, kwargs = mock_client.place_order.call_args
    assert kwargs["product"] == "NRML"
    assert kwargs["transaction_type"] == "B"

    # 2. Stoploss order with NRML
    gw.place_stoploss_order("NIFTY26D0126250CE", "SELL", 65, stoploss_price=128.75, product="NRML")
    args, kwargs = mock_client.place_order.call_args
    assert kwargs["product"] == "NRML"
    assert kwargs["order_type"] == "SL"
    assert kwargs["transaction_type"] == "S"
    assert float(kwargs["trigger_price"]) == 128.75

    # 3. Target order with NRML
    gw.place_target_order("NIFTY26D0126250CE", "SELL", 65, target_price=179.80, product="NRML")
    args, kwargs = mock_client.place_order.call_args
    assert kwargs["product"] == "NRML"
    assert kwargs["order_type"] == "L"
    assert kwargs["transaction_type"] == "S"
    assert float(kwargs["price"]) == 179.80


def test_angel_gateway_factory_and_operations():
    from app.gateways.angel_gateway import AngelOneGateway
    assert "ANGELONE" in list_supported_gateways()

    gw = get_gateway("ANGELONE")
    assert isinstance(gw, AngelOneGateway)
    assert gw.gateway_name == "ANGELONE"

    # Connection info
    info = gw.get_connection_info()
    assert info["gateway"] == "Angel One SmartAPI"
    assert info["gateway_name"] == "ANGELONE"

    # Balance
    bal = gw.get_balance()
    assert bal.gateway == "ANGELONE"
    assert bal.total_capital >= 50000.0

    # Paper mode orders
    mkt = gw.place_market_order("NIFTY26NOV25200CE", "BUY", 65, reference_price=120.0)
    assert mkt.gateway == "ANGELONE"
    assert mkt.status == "FILLED"
    assert mkt.fill_price > 0

    pos = gw.get_positions()
    assert len(pos) == 1
    assert pos[0].symbol == "NIFTY26NOV25200CE"
    assert pos[0].quantity == 65

    # Target & Stop Loss orders in simulation
    tgt = gw.place_target_order("NIFTY26NOV25200CE", "SELL", 65, target_price=150.0)
    assert tgt.status == "PENDING"
    assert tgt.price == 150.0

    sl = gw.place_stoploss_order("NIFTY26NOV25200CE", "SELL", 65, stoploss_price=105.0)
    assert sl.status == "PENDING"
    assert sl.price == 105.0


def test_angel_gateway_live_order_routing():
    from app.gateways.angel_gateway import AngelOneGateway
    gw = AngelOneGateway()
    mock_api = MagicMock()
    mock_api.placeOrder.return_value = {"status": True, "data": {"orderid": "26112500099"}}
    mock_api.cancelOrder.return_value = {"status": True, "message": "SUCCESS"}
    gw._smart_api = mock_api
    gw.live_order_routing = True
    gw.ensure_authenticated = MagicMock(return_value=True)

    # 1. Market order maps to CARRYFORWARD for options
    ord1 = gw.place_market_order("NIFTY26NOV25200CE", "BUY", 65, reference_price=120.0, product="NRML")
    assert ord1.order_id == "ANGEL-LIVE-26112500099"
    args, kwargs = mock_api.placeOrder.call_args
    params = args[0]
    assert params["variety"] == "NORMAL"
    assert params["ordertype"] == "MARKET"
    assert params["producttype"] == "CARRYFORWARD"
    assert params["exchange"] == "NFO"

    # 2. Stop loss order maps to STOPLOSS variety and STOPLOSS_LIMIT ordertype
    ord2 = gw.place_stoploss_order("NIFTY26NOV25200CE", "SELL", 65, stoploss_price=100.0, product="NRML")
    args, kwargs = mock_api.placeOrder.call_args
    params = args[0]
    assert params["variety"] == "STOPLOSS"
    assert params["ordertype"] == "STOPLOSS_LIMIT"
    assert float(params["triggerprice"]) == 100.0
    assert float(params["price"]) == 98.0  # 2% buffer

    # 3. Target order maps to NORMAL variety and LIMIT ordertype
    ord3 = gw.place_target_order("NIFTY26NOV25200CE", "SELL", 65, target_price=140.0, product="NRML")
    args, kwargs = mock_api.placeOrder.call_args
    params = args[0]
    assert params["variety"] == "NORMAL"
    assert params["ordertype"] == "LIMIT"
    assert float(params["price"]) == 140.0


def test_angel_regular_order_with_sl_target_workflow():
    from app.gateways.angel_gateway import AngelOneGateway
    gw = AngelOneGateway()
    gw.copy_enabled = False
    mock_api = MagicMock()
    # Force fallback to individual SL/Target orders for this 3-order workflow test
    mock_api.gttCreateRule.return_value = None
    # Mock orderid returning sequentially
    mock_api.placeOrder.side_effect = [
        {"status": True, "data": {"orderid": "261125_ENTRY_01"}},
        {"status": True, "data": {"orderid": "261125_SL_01"}},
        {"status": True, "data": {"orderid": "261125_TGT_01"}},
    ]
    gw._smart_api = mock_api
    gw.live_order_routing = True
    gw.ensure_authenticated = MagicMock(return_value=True)

    # Place regular order with CF (Carry Forward)
    res = gw.place_regular_order_with_sl_target(
        symbol="NIFTY26NOV25200CE",
        side="BUY",
        quantity=65,
        stoploss_price=100.0,
        target_price=140.0,
        reference_price=120.0,
        product="CF",
    )

    assert res["status"] == "SUCCESS"
    assert res["product"] == "CARRYFORWARD"
    assert abs(res["entry_price"] - 120.0) < 0.2
    assert res["stoploss_price"] == 100.0
    assert res["target_price"] == 140.0

    # Ensure all 3 orders placed in single workflow
    assert mock_api.placeOrder.call_count == 3
    calls = mock_api.placeOrder.call_args_list

    # 1. Entry regular order
    entry_params = calls[0][0][0]
    assert entry_params["variety"] == "NORMAL"
    assert entry_params["ordertype"] == "MARKET"
    assert entry_params["producttype"] == "CARRYFORWARD"
    assert entry_params["transactiontype"] == "BUY"

    # 2. Stop Loss order immediately activated
    sl_params = calls[1][0][0]
    assert sl_params["variety"] == "STOPLOSS"
    assert sl_params["ordertype"] == "STOPLOSS_LIMIT"
    assert sl_params["producttype"] == "CARRYFORWARD"
    assert sl_params["transactiontype"] == "SELL"
    assert float(sl_params["triggerprice"]) == 100.0
    assert float(sl_params["price"]) == 98.0  # 2% protective buffer

    # 3. Target order immediately activated
    tgt_params = calls[2][0][0]
    assert tgt_params["variety"] == "NORMAL"
    assert tgt_params["ordertype"] == "LIMIT"
    assert tgt_params["producttype"] == "CARRYFORWARD"
    assert tgt_params["transactiontype"] == "SELL"
    assert float(tgt_params["price"]) == 140.0


def test_angel_modify_order_trailing_sl_and_target():
    from app.gateways.angel_gateway import AngelOneGateway
    gw = AngelOneGateway()
    mock_api = MagicMock()
    mock_api.modifyOrder.return_value = {"status": True, "data": {"orderid": "261125_MOD_01"}}
    gw._smart_api = mock_api
    gw.live_order_routing = True
    gw.is_connected = MagicMock(return_value=True)
    gw.ensure_authenticated = MagicMock(return_value=True)

    # 1. Modify Trailing SL order
    res_sl = gw.modify_order(
        order_id="ANGEL-LIVE-SL-261125001",
        price=112.70,
        trigger_price=115.00,
        symbol="NIFTY26NOV25200CE",
        quantity=65,
        product="CF",
    )
    assert res_sl is True
    args, _ = mock_api.modifyOrder.call_args
    params_sl = args[0]
    assert params_sl["variety"] == "STOPLOSS"
    assert params_sl["ordertype"] == "STOPLOSS_LIMIT"
    assert params_sl["producttype"] == "CARRYFORWARD"
    assert float(params_sl["triggerprice"]) == 115.00
    assert float(params_sl["price"]) == 112.70

    # 2. Modify Target Price order
    res_tgt = gw.modify_order(
        order_id="ANGEL-LIVE-TGT-261125002",
        price=165.00,
        symbol="NIFTY26NOV25200CE",
        quantity=65,
        product="CF",
    )
    assert res_tgt is True
    args, _ = mock_api.modifyOrder.call_args
    params_tgt = args[0]
    assert params_tgt["variety"] == "NORMAL"
    assert params_tgt["ordertype"] == "LIMIT"
    assert params_tgt["producttype"] == "CARRYFORWARD"
    assert float(params_tgt["price"]) == 165.00


def test_angel_single_robo_bracket_order():
    from app.gateways.angel_gateway import AngelOneGateway
    gw = AngelOneGateway()
    gw.copy_enabled = False
    mock_api = MagicMock()
    mock_api.placeOrder.return_value = {"status": True, "data": {"orderid": "261125_ROBO_SINGLE_01"}}
    gw._smart_api = mock_api
    gw.live_order_routing = True
    gw.is_connected = MagicMock(return_value=True)
    gw.ensure_authenticated = MagicMock(return_value=True)

    # Place Single ROBO Bracket Order (All 3 in 1 order)
    res = gw.place_regular_order_with_sl_target(
        symbol="NIFTY26NOV25200CE",
        side="BUY",
        quantity=65,
        stoploss_price=105.0,
        target_price=145.0,
        reference_price=120.0,
        product="BO",
    )

    assert res["status"] == "SUCCESS"
    assert res["is_single_robo_order"] is True
    assert res["product"] == "BO"
    assert res["entry_price"] == 120.0
    assert mock_api.placeOrder.call_count == 1

    args, _ = mock_api.placeOrder.call_args
    params = args[0]
    assert params["variety"] == "ROBO"
    assert params["producttype"] == "BO"
    assert params["ordertype"] == "LIMIT"
    assert float(params["price"]) == 120.0
    assert float(params["stoploss"]) == 15.0  # 120 - 105
    assert float(params["squareoff"]) == 25.0 # 145 - 120
    assert int(params["quantity"]) == 65


def test_angel_robo_order_modification():
    from app.gateways.angel_gateway import AngelOneGateway
    gw = AngelOneGateway()
    gw.copy_enabled = False
    mock_api = MagicMock()
    mock_api.modifyOrder.return_value = {"status": True, "message": "SUCCESS"}
    mock_api.orderBook.return_value = {
        "status": True,
        "data": [
            {
                "orderid": "CHILD_SL_001",
                "parentorderid": "MASTER_ROBO_01",
                "variety": "ROBO",
                "producttype": "BO",
                "ordertype": "STOPLOSS_LIMIT",
                "orderstatus": "trigger pending",
                "tradingsymbol": "NIFTY26NOV25200CE",
                "triggerprice": 105.0,
            },
            {
                "orderid": "CHILD_TGT_002",
                "parentorderid": "MASTER_ROBO_01",
                "variety": "ROBO",
                "producttype": "BO",
                "ordertype": "LIMIT",
                "orderstatus": "open",
                "tradingsymbol": "NIFTY26NOV25200CE",
                "price": 145.0,
            },
        ],
    }
    gw._smart_api = mock_api
    gw.live_order_routing = True
    gw.is_connected = MagicMock(return_value=True)

    # 1. Modify Trailing Stop Loss leg
    res_sl = gw.modify_order(
        order_id="ANGEL-LIVE-ROBO-MASTER_ROBO_01",
        price=112.70,
        trigger_price=115.0,
        symbol="NIFTY26NOV25200CE",
        product="BO",
    )
    assert res_sl is True
    assert mock_api.modifyOrder.call_count == 1
    args_sl, _ = mock_api.modifyOrder.call_args
    params_sl = args_sl[0]
    assert params_sl["variety"] == "ROBO"
    assert params_sl["orderid"] == "CHILD_SL_001"
    assert params_sl["ordertype"] == "STOPLOSS_LIMIT"
    assert params_sl["producttype"] == "BO"
    assert float(params_sl["triggerprice"]) == 115.0
    assert float(params_sl["price"]) == 112.70

    # 2. Modify Milestone Target leg
    res_tgt = gw.modify_order(
        order_id="ANGEL-LIVE-ROBO-MASTER_ROBO_01",
        price=160.0,
        symbol="NIFTY26NOV25200CE",
        product="BO",
    )
    assert res_tgt is True
    assert mock_api.modifyOrder.call_count == 2
    args_tgt, _ = mock_api.modifyOrder.call_args
    params_tgt = args_tgt[0]
    assert params_tgt["variety"] == "ROBO"
    assert params_tgt["orderid"] == "CHILD_TGT_002"
    assert params_tgt["ordertype"] == "LIMIT"
    assert params_tgt["producttype"] == "BO"
    assert float(params_tgt["price"]) == 160.0


def test_angel_child_copy_trading_rejects_ag7002_and_copies_bo():
    from app.gateways.angel_gateway import AngelOneGateway
    gw = AngelOneGateway()
    gw.copy_enabled = True
    gw.live_order_routing = True
    gw.is_connected = MagicMock(return_value=True)
    gw.ensure_authenticated = MagicMock(return_value=True)
    gw.is_child_connected = MagicMock(return_value=True)

    master_api = MagicMock()
    master_api.placeOrder.return_value = {"status": True, "data": {"orderid": "M_ROBO_01"}}
    child_api = MagicMock()
    gw._smart_api = master_api
    gw._child_smart_api = child_api

    # 1. Child AG7002 rejection must return None, store _last_child_error, and NOT create OCO
    child_api.placeOrder.return_value = {
        "success": False,
        "message": "49.206.98.86 is not a registered IP, please check your registered IP.",
        "errorCode": "AG7002",
        "data": "",
    }
    child_ord = gw.place_child_market_order("NIFTY01DEC2626000PE", "BUY", 65, product="BO")
    assert child_ord is None
    assert "AG7002" in (gw._last_child_error or "")
    # Verify BO mapped to CARRYFORWARD for NORMAL market order
    c_params = child_api.placeOrder.call_args[0][0]
    assert c_params["producttype"] == "CARRYFORWARD"

    # 2. BO (ROBO) mode must mirror to Child Account 2 when child accepts order
    child_api.placeOrder.return_value = {"status": True, "data": {"orderid": "C_ROBO_01"}}
    res_bo = gw.place_regular_order_with_sl_target(
        symbol="NIFTY01DEC2626000PE",
        side="BUY",
        quantity=65,
        stoploss_price=95.0,
        target_price=130.0,
        reference_price=100.0,
        product="BO",
    )
    assert res_bo["status"] == "SUCCESS"
    assert res_bo["child_robo_order_id"] == "ANGEL-CHILD-LIVE-ROBO-C_ROBO_01"
    assert res_bo["child_quantity"] == 65
    assert res_bo["child_error"] is None
    bo_child_params = child_api.placeOrder.call_args[0][0]
    assert bo_child_params["variety"] == "ROBO"
    assert bo_child_params["producttype"] == "BO"






