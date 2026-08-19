"""Verification of short-lived Spring-issued AI access tokens."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import jwt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from silki_ai.config import ASYMMETRIC_JWT_ALGORITHMS


class TokenClaims(BaseModel):
    """Claims required to open an AI WebSocket session."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    sub: str = Field(min_length=1, max_length=256)
    store_id: str = Field(alias="storeId", min_length=1, max_length=128)
    aud: str | list[str]
    exp: datetime
    jti: str = Field(min_length=1, max_length=256)
    iss: str | None = None
    iat: datetime | None = None
    nbf: datetime | None = None


class TokenValidationError(ValueError):
    """Raised when a client token cannot be trusted."""

    def __init__(self, code: str = "authentication_failed") -> None:
        self.code = code
        super().__init__(code)


class AccessTokenVerifier:
    """Validate asymmetric JWT access tokens issued by Spring.

    Algorithm choice is configured out-of-band and also checked against the token
    header. This prevents algorithm confusion and explicitly excludes symmetric
    secrets from the browser-facing authentication flow.
    """

    def __init__(
        self,
        public_key: str,
        *,
        audience: str = "ai-ws",
        algorithms: Sequence[str] = ("RS256", "ES256"),
        issuer: str | None = None,
        leeway_seconds: int = 0,
    ) -> None:
        if not public_key.strip():
            raise ValueError("a JWT public key is required")
        normalized = tuple(dict.fromkeys(value.upper() for value in algorithms))
        if not normalized or set(normalized) - ASYMMETRIC_JWT_ALGORITHMS:
            raise ValueError("only configured RS*/ES* JWT algorithms are allowed")
        if not audience:
            raise ValueError("a JWT audience is required")
        if leeway_seconds < 0:
            raise ValueError("JWT leeway cannot be negative")

        self._public_key = public_key
        self._audience = audience
        self._algorithms = normalized
        self._issuer = issuer
        self._leeway_seconds = leeway_seconds

    def verify(self, token: str) -> TokenClaims:
        if not token or not token.strip():
            raise TokenValidationError()

        try:
            header = jwt.get_unverified_header(token)
            algorithm = header.get("alg")
            if algorithm not in self._algorithms:
                raise TokenValidationError()

            decode_options: dict[str, object] = {
                "algorithms": list(self._algorithms),
                "audience": self._audience,
                "leeway": self._leeway_seconds,
                "options": {
                    "require": ["sub", "storeId", "aud", "exp", "jti"],
                    "verify_signature": True,
                    "verify_aud": True,
                    "verify_exp": True,
                },
            }
            if self._issuer is not None:
                decode_options["issuer"] = self._issuer

            payload = jwt.decode(token, self._public_key, **decode_options)
            claims = TokenClaims.model_validate(payload)
        except TokenValidationError:
            raise
        except (jwt.PyJWTError, ValidationError, TypeError, ValueError) as exc:
            raise TokenValidationError() from exc

        if self._audience not in ([claims.aud] if isinstance(claims.aud, str) else claims.aud):
            # Kept as an explicit invariant even though PyJWT already verifies it.
            raise TokenValidationError()
        return claims
