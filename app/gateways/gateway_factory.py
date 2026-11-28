from typing import Any, Dict, Optional, Union
from app.gateways.base_gateway import BaseBrokerGateway
from app.gateways.upstox_gateway import UpstoxGateway
from app.gateways.kotak_gateway import KotakGateway
from app.gateways.angel_gateway import AngelOneGateway

_GATEWAY_INSTANCES: Dict[str, Any] = {}


def get_gateway(gateway_name: str = "UPSTOX") -> Any:
    """Factory to retrieve or instantiate Upstox, Kotak Neo, or Angel One gateway."""
    normalized = gateway_name.strip().upper()
    if "ANGEL" in normalized:
        key = "ANGELONE"
        if key not in _GATEWAY_INSTANCES:
            _GATEWAY_INSTANCES[key] = AngelOneGateway()
        return _GATEWAY_INSTANCES[key]
    elif "KOTAK" in normalized:
        key = "KOTAK"
        if key not in _GATEWAY_INSTANCES:
            _GATEWAY_INSTANCES[key] = KotakGateway()
        return _GATEWAY_INSTANCES[key]
    else:
        key = "UPSTOX"
        if key not in _GATEWAY_INSTANCES:
            _GATEWAY_INSTANCES[key] = UpstoxGateway()
        return _GATEWAY_INSTANCES[key]


def list_supported_gateways():
    return ["UPSTOX", "KOTAK", "ANGELONE"]
