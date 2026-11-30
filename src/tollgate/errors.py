"""Errors in the OpenAI error format, so existing SDKs raise the right exception types."""

from __future__ import annotations

from fastapi.responses import JSONResponse


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        type_: str,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.headers = headers or {}

    def response(self, request_id: str) -> JSONResponse:
        body = {"error": {"message": self.message, "type": self.type, "code": self.code, "param": None}}
        return JSONResponse(body, status_code=self.status, headers={**self.headers, "x-request-id": request_id})


def bad_request(message: str, code: str = "invalid_request") -> GatewayError:
    return GatewayError(400, message, type_="invalid_request_error", code=code)


def unauthorized(message: str = "Invalid or missing API key.") -> GatewayError:
    return GatewayError(401, message, type_="authentication_error", code="invalid_api_key")


def forbidden(message: str) -> GatewayError:
    return GatewayError(403, message, type_="permission_error", code="route_not_allowed")


def not_found(message: str) -> GatewayError:
    return GatewayError(404, message, type_="invalid_request_error", code="model_not_found")


def rate_limited(message: str, code: str, retry_after_s: float) -> GatewayError:
    seconds = str(max(1, round(retry_after_s)))
    return GatewayError(429, message, type_="rate_limit_error", code=code, headers={"retry-after": seconds})


def upstream_unavailable(message: str) -> GatewayError:
    return GatewayError(503, message, type_="api_error", code="upstream_unavailable")
