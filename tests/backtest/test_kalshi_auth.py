"""Tests for ``scripts.backtest._kalshi_auth``.

All assertions use a freshly-generated RSA-2048 keypair so the real
production private key is never loaded by the test suite.
"""

from __future__ import annotations

import base64
import pathlib
import sys

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest._kalshi_auth import (  # noqa: E402
    KalshiAuthError,
    KalshiSigner,
    build_headers,
    load_private_key,
    signer_from_env,
)


@pytest.fixture(scope="module")
def test_keypair(tmp_path_factory):
    """Generate a throwaway RSA-2048 keypair and persist the private half."""
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path_factory.mktemp("keys") / "test.pem"
    path.write_bytes(
        private.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return private, path


def _verify_headers(
    headers: dict[str, str],
    public_key,
    method: str,
    path: str,
) -> None:
    """Reconstruct the signed payload and verify it with the public key."""
    msg = (headers["KALSHI-ACCESS-TIMESTAMP"] + method.upper() + path).encode()
    sig = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    public_key.verify(
        sig,
        msg,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )


class TestBuildHeaders:
    def test_three_required_headers_present(self, test_keypair):
        private, _ = test_keypair
        headers = build_headers(
            "GET",
            "/trade-api/v2/markets",
            private_key=private,
            key_id="test-key-id",
            timestamp_ms=1_700_000_000_000,
        )
        assert headers["KALSHI-ACCESS-KEY"] == "test-key-id"
        assert headers["KALSHI-ACCESS-TIMESTAMP"] == "1700000000000"
        assert headers["KALSHI-ACCESS-SIGNATURE"]
        assert headers["accept"] == "application/json"

    def test_signature_verifies_against_matching_public_key(self, test_keypair):
        private, _ = test_keypair
        path = "/trade-api/v2/markets"
        headers = build_headers("GET", path, private_key=private, key_id="k")
        _verify_headers(headers, private.public_key(), "GET", path)

    def test_signature_rejects_wrong_path(self, test_keypair):
        private, _ = test_keypair
        headers = build_headers(
            "GET", "/trade-api/v2/markets", private_key=private, key_id="k"
        )
        with pytest.raises(InvalidSignature):
            _verify_headers(headers, private.public_key(), "GET", "/trade-api/v2/events")

    def test_method_uppercased(self, test_keypair):
        private, _ = test_keypair
        # PSS salts every signature, so compare by verification equivalence
        # rather than byte-equality — both signatures should verify against
        # the same (ts, method, path) payload with method uppercased.
        lower = build_headers(
            "get", "/trade-api/v2/markets", private_key=private, key_id="k",
            timestamp_ms=1,
        )
        upper = build_headers(
            "GET", "/trade-api/v2/markets", private_key=private, key_id="k",
            timestamp_ms=1,
        )
        # Both payloads are signed as "1" + "GET" + "/trade-api/v2/markets".
        for headers in (lower, upper):
            _verify_headers(headers, private.public_key(), "GET", "/trade-api/v2/markets")


class TestKalshiSigner:
    def test_fixed_clock_controls_timestamp(self, test_keypair):
        private, _ = test_keypair
        ticks = iter([1.0, 1.0])
        signer = KalshiSigner(private, key_id="abc", clock=lambda: next(ticks))
        h1 = signer("GET", "/trade-api/v2/markets")
        h2 = signer("GET", "/trade-api/v2/markets")
        # Timestamps are deterministic; PSS signatures are salted so they
        # differ by design — verify both cryptographically instead.
        assert h1["KALSHI-ACCESS-TIMESTAMP"] == h2["KALSHI-ACCESS-TIMESTAMP"] == "1000"
        _verify_headers(h1, private.public_key(), "GET", "/trade-api/v2/markets")
        _verify_headers(h2, private.public_key(), "GET", "/trade-api/v2/markets")

    def test_empty_key_id_rejected(self, test_keypair):
        private, _ = test_keypair
        with pytest.raises(KalshiAuthError):
            KalshiSigner(private, key_id="")

    def test_signer_headers_verify(self, test_keypair):
        private, _ = test_keypair
        signer = KalshiSigner(private, key_id="abc")
        path = "/trade-api/v2/exchange/status"
        headers = signer("POST", path)
        _verify_headers(headers, private.public_key(), "POST", path)


class TestLoadPrivateKey:
    def test_roundtrip(self, test_keypair):
        _, path = test_keypair
        loaded = load_private_key(path)
        assert isinstance(loaded, rsa.RSAPrivateKey)

    def test_missing_file(self, tmp_path):
        with pytest.raises(KalshiAuthError):
            load_private_key(tmp_path / "does_not_exist.pem")


class TestSignerFromEnv:
    def test_builds_signer(self, test_keypair, tmp_path):
        _, key_path = test_keypair
        env = {
            "KALSHI_API_KEY_ID": "uuid-1234",
            "KALSHI_PRIVATE_KEY_PATH": str(key_path),
        }
        signer = signer_from_env(env=env)
        assert signer.key_id == "uuid-1234"

    def test_missing_vars_raise(self):
        with pytest.raises(KalshiAuthError):
            signer_from_env(env={})

    def test_relative_path_resolves_against_repo_root(self, test_keypair, tmp_path):
        _, key_path = test_keypair
        # Move the key into a fake repo layout and pass a relative path.
        fake_repo = tmp_path / "repo"
        secrets = fake_repo / "secrets"
        secrets.mkdir(parents=True)
        (secrets / "k.pem").write_bytes(key_path.read_bytes())
        env = {
            "KALSHI_API_KEY_ID": "uuid",
            "KALSHI_PRIVATE_KEY_PATH": "secrets/k.pem",
        }
        signer = signer_from_env(env=env, repo_root=fake_repo)
        headers = signer("GET", "/trade-api/v2/markets")
        assert headers["KALSHI-ACCESS-KEY"] == "uuid"
