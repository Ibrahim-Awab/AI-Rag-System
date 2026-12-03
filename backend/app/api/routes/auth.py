"""
Demo login endpoints.

- POST /api/auth/login   password -> session cookie
- GET  /api/auth/check   204 if logged in (or login disabled), else 401.
  Caddy calls this before serving any page (`forward_auth` in the Caddyfile),
  and the login page calls it to skip itself when already logged in.

The API routes themselves are protected by the middleware in main.py.
"""

from fastapi import APIRouter, Request, Response

from app.api.dependencies import SettingsDep
from app.core.exceptions import InvalidPasswordError, UnauthorizedError
from app.models.schemas import ErrorResponse, LoginRequest
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", status_code=204, responses={401: {"model": ErrorResponse}})
def login(body: LoginRequest, settings: SettingsDep) -> Response:
    if settings.auth_enabled and not auth_service.password_matches(body.password, settings):
        raise InvalidPasswordError()
    response = Response(status_code=204)
    if settings.auth_enabled:
        response.set_cookie(
            auth_service.COOKIE_NAME,
            auth_service.create_session_token(settings),
            max_age=settings.session_days * 86400,
            httponly=True,  # page JavaScript can't read it, so injected scripts can't steal it
            secure=settings.app_env == "production",  # HTTPS only in production (local dev is http)
            samesite="lax",  # not sent on cross-site POSTs: blocks CSRF
            path="/",
        )
    return response


@router.get("/check", status_code=204, responses={401: {"model": ErrorResponse}})
def check(request: Request, settings: SettingsDep) -> Response:
    if not auth_service.is_valid_session(request.cookies.get(auth_service.COOKIE_NAME), settings):
        raise UnauthorizedError()
    return Response(status_code=204)
