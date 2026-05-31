"""
dYdX wallet credential loader.

Reads DYDX_MNEMONIC and related env vars. Never logs or surfaces the raw
mnemonic — it controls a live Cosmos wallet with no withdrawal whitelist.
"""

import logging
import os

logger = logging.getLogger(__name__)


class DydxCredentials:
    """Immutable container for dYdX wallet credentials."""

    __slots__ = ("mnemonic", "address", "subaccount_number", "use_testnet")

    def __init__(
        self,
        mnemonic: str,
        address: str,
        subaccount_number: int = 0,
        use_testnet: bool = True,
    ) -> None:
        self.mnemonic = mnemonic
        self.address = address
        self.subaccount_number = subaccount_number
        self.use_testnet = use_testnet

    def __repr__(self) -> str:
        return (
            f"DydxCredentials(address={self.address!r}, "
            f"subaccount={self.subaccount_number}, "
            f"testnet={self.use_testnet}, mnemonic=<redacted>)"
        )

    def is_valid(self) -> bool:
        """True if both mnemonic and address are non-empty."""
        return bool(self.mnemonic and self.address)


def load_credentials() -> DydxCredentials:
    """
    Load dYdX credentials from environment variables.

    Required env vars:
        DYDX_MNEMONIC            24-word BIP-39 mnemonic for the dYdX wallet
        DYDX_ADDRESS             Bech32 dYdX address (dydx1...)

    Optional env vars:
        DYDX_SUBACCOUNT_NUMBER   Integer subaccount index (default: 0)
        DYDX_USE_TESTNET         "true"/"false" (default: "true")
    """
    mnemonic = os.environ.get("DYDX_MNEMONIC", "").strip()
    address = os.environ.get("DYDX_ADDRESS", "").strip()
    subaccount_number = int(os.environ.get("DYDX_SUBACCOUNT_NUMBER", "0"))
    use_testnet = os.environ.get("DYDX_USE_TESTNET", "true").lower() in (
        "1",
        "true",
        "yes",
    )

    creds = DydxCredentials(
        mnemonic=mnemonic,
        address=address,
        subaccount_number=subaccount_number,
        use_testnet=use_testnet,
    )

    if not creds.is_valid():
        logger.warning(
            "dYdX credentials incomplete (DYDX_MNEMONIC and/or DYDX_ADDRESS not set). "
            "Trading will be disabled until credentials are provided."
        )

    return creds
