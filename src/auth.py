from __future__ import annotations

import os
from typing import Any

import jwt
from fastapi import Header, HTTPException


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def verify_jwt(
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict[str, Any]:
    if not authorization:
        raise _unauthorized("Missing Authorization header")
    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise _unauthorized("Malformed Bearer authorization")
    secret = os.environ.get("JWT_SECRET_KEY")
    if not secret:
        raise RuntimeError("JWT_SECRET_KEY is not configured")
    try:
        payload = jwt.decode(token.strip(), secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError as error:
        raise _unauthorized("Token has expired") from error
    except jwt.InvalidTokenError as error:
        raise _unauthorized("Invalid token") from error
    return payload


def require_prediction_role(payload: dict[str, Any]) -> dict[str, Any]:
    role = payload.get("role")
    if role not in {"viewer", "admin"}:
        raise HTTPException(status_code=403, detail="Role is not permitted")
    return payload
