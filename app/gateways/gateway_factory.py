from typing import Any, Dict, List
from app.gateways.base_gateway import BaseBrokerGateway
from app.gateways.upstox_gateway import UpstoxGateway
from app.gateways.kotak_gateway import KotakGateway
from app.gateways.angel_gateway import AngelOneGateway

_GATEWAY_INSTANCES: Dict[str, Any] = {}

LIVE_BROKER_ACCOUNTS: List[Dict[str, str]] = [
    {
        "key": "ANGELONE_SEETHA",
        "label": "🔴 ANGELONE - Seetha",
        "display_name": "ANGELONE - Seetha",
        "broker": "ANGELONE",
        "account_name": "Seetha",
    },
    {
        "key": "ANGELONE_DEVILAKSHMI",
        "label": "🟠 ANGELONE - DEVILAKSHMI",
        "display_name": "ANGELONE - DEVILAKSHMI",
        "broker": "ANGELONE",
        "account_name": "DEVILAKSHMI",
    },
    {
        "key": "KOTAK_SEETHA",
        "label": "🔵 KOTAK - SEETHA",
        "display_name": "KOTAK - SEETHA",
        "broker": "KOTAK",
        "account_name": "SEETHA",
    },
]


def resolve_live_broker_account(choice: str) -> Dict[str, str]:
    """Maps any broker label, key, or legacy name to one of the 3 live broker accounts."""
    norm = str(choice or "").strip().upper()
    if any(tok in norm for tok in ("DEVILAKSHMI", "S51865338", "CHILD", "SECONDARY")):
        return LIVE_BROKER_ACCOUNTS[1]
    if "KOTAK" in norm:
        return LIVE_BROKER_ACCOUNTS[2]
    return LIVE_BROKER_ACCOUNTS[0]


def get_gateway(gateway_name: str = "UPSTOX") -> Any:
    """Factory to retrieve or instantiate Upstox, Kotak Neo, or Angel One (per-account) gateway."""
    normalized = str(gateway_name or "UPSTOX").strip().upper()
    if "ANGEL" in normalized or "DEVILAKSHMI" in normalized or "S51865338" in normalized:
        if any(tok in normalized for tok in ("DEVILAKSHMI", "S51865338", "CHILD", "SECONDARY")):
            key = "ANGELONE_DEVILAKSHMI"
            if key not in _GATEWAY_INSTANCES:
                _GATEWAY_INSTANCES[key] = AngelOneGateway(account_profile="DEVILAKSHMI")
            return _GATEWAY_INSTANCES[key]
        key = "ANGELONE"
        if key not in _GATEWAY_INSTANCES:
            _GATEWAY_INSTANCES[key] = AngelOneGateway(account_profile="SEETHA")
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
    return ["UPSTOX", "KOTAK", "ANGELONE", "ANGELONE_SEETHA", "ANGELONE_DEVILAKSHMI", "KOTAK_SEETHA"]
