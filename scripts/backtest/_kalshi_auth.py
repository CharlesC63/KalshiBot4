"""RSA-PSS request signer for the Kalshi trade API.

This module is intentionally private to ``scripts/backtest/`` so the backtest
tooling (Task D historical backfill, and the Task E orderbook backfill once
that lands) can sign requests without touching the live-trading Kalshi client
under ``src/kalshibot4/shared/ingestion/``.

Kalshi retired password-based authentication. Every authenticated request
must carry three headers computed from a per-account RSA private key:

* ``KALSHI-ACCESS-KEY`` — the UUID access-key id
* ``KALSHI-ACCESS-SIGNATURE`` — base64(RSA-PSS-SHA256(timestamp_ms + method + path))
* ``KALSHI-ACCESS-TIMESTAMP`` — unix epoch milliseconds (string)

The signed ``path`` **must include** the ``/trade-api/v2`` prefix — e.g.
``/trade-api/v2/markets`` — and **must not** include the query string.

Reference implementation (proven end-to-end against ``/portfolio/balance``):
``/tmp/kalshi_verify.py`` in the development sandbox.
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Protocol, cast

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey

__all__ = [
    "KalshiAuthError",
    "KalshiSigner",
    "build_headers",
    "load_private_key",
    "signer_from_env",
]


class KalshiAuthError(RuntimeError):
    """Raised when Kalshi credentials are missing or the key fails to load."""


class _Clock(Protocol):
    def __call__(self) -> float: ...  # pragma: no cover - trivial


def load_private_key(pem_path: str | os.PathLike[str]) -> RSAPrivateKey:
    """Load a PKCS1/PKCS8 PEM-encoded RSA private key.

    Raises
    ------
    KalshiAuthError
        If the file is missing, unreadable, or not an RSA key.
    """
    path = Path(pem_path)
    if not path.exists():
        raise KalshiAuthError(f"Private key not found at {path}")
    try:
        data = path.read_bytes()
        key = serialization.load_pem_private_key(data, password=None)
    except Exception as exc:  # pragma: no cover - delegated to cryptography
        raise KalshiAuthError(f"Failed to load private key: {exc}") from exc
    if not isinstance(key, RSAPrivateKey):
        raise KalshiAuthError(
            "Kalshi requires an RSA private key; got "
            f"{type(key).__name__} at {path}"
        )
    return key


def build_headers(
    method: str,
    path: str,
    *,
    private_key: RSAPrivateKey,
    key_id: str,
    timestamp_ms: int | None = None,
) -> dict[str, str]:
    """Return the three signed headers (plus ``accept``) for a Kalshi request.

    Parameters
    ----------
    method:
        HTTP verb — ``GET``, ``POST``, etc. Uppercased automatically.
    path:
        Request path **including** the ``/trade-api/v2`` prefix. Do NOT include
        query-string parameters — Kalshi signs the path only.
    private_key:
        RSA private key loaded via :func:`load_private_key`.
    key_id:
        The access-key UUID issued by Kalshi.
    timestamp_ms:
        Optional unix-epoch milliseconds override (for deterministic tests).
    """
    ts = str(timestamp_ms if timestamp_ms is not None else int(time.time() * 1000))
    msg = (ts + method.upper() + path).encode()
    sig = private_key.sign(
        msg,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
        "KALSHI-ACCESS-TIMESTAMP": ts,
        "accept": "application/json",
    }


class KalshiSigner:
    """Lightweight callable wrapper that pre-binds the key + key id.

    Example
    -------
    >>> signer = KalshiSigner(private_key, key_id="abc-…")
    >>> headers = signer("GET", "/trade-api/v2/markets")
    """

    def __init__(
        self,
        private_key: RSAPrivateKey,
        *,
        key_id: str,
        clock: _Clock | None = None,
    ) -> None:
        if not key_id:
            raise KalshiAuthError("Empty key_id passed to KalshiSigner")
        self._key = private_key
        self._key_id = key_id
        self._clock = clock or time.time

    @property
    def key_id(self) -> str:
        return self._key_id

    def __call__(self, method: str, path: str) -> dict[str, str]:
        ts_ms = int(self._clock() * 1000)
        return build_headers(
            method,
            path,
            private_key=self._key,
            key_id=self._key_id,
            timestamp_ms=ts_ms,
        )


def signer_from_env(
    *,
    env: dict[str, str] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> KalshiSigner:
    """Build a :class:`KalshiSigner` from the canonical env vars.

    Reads ``KALSHI_API_KEY_ID`` and ``KALSHI_PRIVATE_KEY_PATH`` from ``env``
    (defaulting to :data:`os.environ`). Relative ``KALSHI_PRIVATE_KEY_PATH``
    values are resolved against ``repo_root`` when provided.

    Raises
    ------
    KalshiAuthError
        If either variable is missing or the key fails to load.
    """
    src = cast(dict[str, str], env if env is not None else os.environ)
    key_id = src.get("KALSHI_API_KEY_ID", "").strip()
    pem_rel = src.get("KALSHI_PRIVATE_KEY_PATH", "").strip()
    if not key_id or not pem_rel:
        raise KalshiAuthError(
            "KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH must both be set "
            "for live mode (see .env.local)."
        )
    pem_path = Path(pem_rel)
    if not pem_path.is_absolute() and repo_root is not None:
        pem_path = Path(repo_root) / pem_path
    key = load_private_key(pem_path)
    return KalshiSigner(key, key_id=key_id)
