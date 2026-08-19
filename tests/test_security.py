from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from silki_ai.security import AccessTokenVerifier, TokenValidationError


def _pem_pair(algorithm: str) -> tuple[str, str]:
    if algorithm.startswith("RS"):
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    else:
        private_key = ec.generate_private_key(ec.SECP256R1())

    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    public_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )
    return private_pem, public_pem


def _claims(**overrides: object) -> dict[str, object]:
    now = datetime.now(UTC)
    claims: dict[str, object] = {
        "sub": "user-1",
        "storeId": "store-1",
        "aud": "ai-ws",
        "exp": now + timedelta(minutes=2),
        "iat": now,
        "jti": "one-time-id",
    }
    claims.update(overrides)
    return claims


@pytest.mark.parametrize("algorithm", ["RS256", "ES256"])
def test_verifies_valid_rs_and_es_tokens(algorithm: str) -> None:
    private_key, public_key = _pem_pair(algorithm)
    token = jwt.encode(_claims(), private_key, algorithm=algorithm)
    verifier = AccessTokenVerifier(
        public_key,
        audience="ai-ws",
        algorithms=[algorithm],
    )

    claims = verifier.verify(token)

    assert claims.sub == "user-1"
    assert claims.store_id == "store-1"
    assert claims.jti == "one-time-id"


def test_rejects_wrong_audience_and_expired_token() -> None:
    private_key, public_key = _pem_pair("RS256")
    verifier = AccessTokenVerifier(public_key, algorithms=["RS256"])

    wrong_audience = jwt.encode(_claims(aud="some-other-service"), private_key, algorithm="RS256")
    expired = jwt.encode(
        _claims(exp=datetime.now(UTC) - timedelta(seconds=1)),
        private_key,
        algorithm="RS256",
    )

    with pytest.raises(TokenValidationError):
        verifier.verify(wrong_audience)
    with pytest.raises(TokenValidationError):
        verifier.verify(expired)


def test_rejects_missing_required_claim() -> None:
    private_key, public_key = _pem_pair("RS256")
    claims = _claims()
    del claims["storeId"]
    token = jwt.encode(claims, private_key, algorithm="RS256")

    with pytest.raises(TokenValidationError):
        AccessTokenVerifier(public_key, algorithms=["RS256"]).verify(token)


def test_rejects_algorithm_confusion_and_symmetric_configuration() -> None:
    _, public_key = _pem_pair("RS256")
    symmetric_token = jwt.encode(
        _claims(), "browser-visible-secret-must-never-be-used", algorithm="HS256"
    )

    verifier = AccessTokenVerifier(public_key, algorithms=["RS256"])
    with pytest.raises(TokenValidationError):
        verifier.verify(symmetric_token)

    with pytest.raises(ValueError, match=r"RS\*/ES\*"):
        AccessTokenVerifier(public_key, algorithms=["HS256"])


def test_rejects_token_signed_by_a_different_key() -> None:
    attacker_private_key, _ = _pem_pair("RS256")
    _, trusted_public_key = _pem_pair("RS256")
    token = jwt.encode(_claims(), attacker_private_key, algorithm="RS256")

    with pytest.raises(TokenValidationError):
        AccessTokenVerifier(trusted_public_key, algorithms=["RS256"]).verify(token)
