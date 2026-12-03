"""Body-size enforcement on the OAuth routes FastMCP replaces."""

from unittest.mock import AsyncMock

import httpx2
import pytest
from key_value.aio.stores.memory import MemoryStore
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE
from starlette.applications import Starlette
from starlette.types import Message, Scope

from fastmcp.server.auth.oauth_proxy import OAuthProxy
from fastmcp.server.auth.providers.jwt import StaticTokenVerifier


@pytest.fixture(params=[False, True], ids=["no-cimd", "cimd"])
def auth_app(request, monkeypatch) -> Starlette:
    async def no_network(*args, **kwargs):
        raise AssertionError("An oversized or invalid request reached the upstream")

    monkeypatch.setattr(httpx2.AsyncClient, "send", AsyncMock(side_effect=no_network))
    proxy = OAuthProxy(
        upstream_authorization_endpoint="https://auth.example.com/authorize",
        upstream_token_endpoint="https://auth.example.com/token",
        upstream_revocation_endpoint="https://auth.example.com/revoke",
        upstream_client_id="test-client",
        token_verifier=StaticTokenVerifier(tokens={}),
        base_url="https://api.example.com",
        jwt_signing_key="test-secret",
        client_storage=MemoryStore(),
        enable_cimd=request.param,
    )
    return Starlette(routes=proxy.get_routes())


async def post_body(
    app: Starlette,
    path: str,
    body: bytes,
    *,
    content_length: bool,
    method: str = "POST",
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, int, dict[bytes, bytes]]:
    headers = [
        (b"host", b"api.example.com"),
        (b"origin", b"https://client.example.com"),
    ]
    headers.append(
        (
            b"content-type",
            b"application/json"
            if path == "/register"
            else b"application/x-www-form-urlencoded",
        )
    )
    if content_length:
        headers.append((b"content-length", str(len(body)).encode()))
    headers.extend(extra_headers or [])
    consumed = 0
    messages: list[Message] = []

    async def receive() -> Message:
        nonlocal consumed
        chunk = body[consumed : consumed + 65536]
        consumed += len(chunk)
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": consumed < len(body),
        }

    async def send(message: Message) -> None:
        messages.append(message)

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("api.example.com", 443),
    }
    await app(scope, receive, send)
    response = next(m for m in messages if m["type"] == "http.response.start")
    return response["status"], consumed, dict(response["headers"])


def oversized_body(path: str) -> bytes:
    if path == "/register":
        return b'{"padding":"' + b"x" * (DEFAULT_MAX_REQUEST_BODY_SIZE + 131072) + b'"}'
    return b"&".join(
        b"field" + str(i).encode() + b"=" + b"x" * (512 * 1024) for i in range(9)
    )


@pytest.mark.parametrize(
    "path", ["/authorize", "/token", "/register", "/consent", "/revoke"]
)
@pytest.mark.parametrize("content_length", [False, True], ids=["streamed", "declared"])
async def test_auth_routes_reject_oversized_bodies(auth_app, path, content_length):
    body = oversized_body(path)
    status, consumed, headers = await post_body(
        auth_app, path, body, content_length=content_length
    )
    assert status == 413
    assert consumed == 0 if content_length else consumed < len(body)
    if path in ("/token", "/register", "/revoke"):
        assert headers[b"access-control-allow-origin"] == b"*"
    else:
        assert b"access-control-allow-origin" not in headers


@pytest.mark.parametrize(
    "path", ["/authorize", "/token", "/register", "/consent", "/revoke"]
)
async def test_small_auth_bodies_keep_validation(auth_app, path):
    body = b"{}" if path == "/register" else b"field=value"
    status, consumed, _ = await post_body(auth_app, path, body, content_length=False)
    assert status in (400, 401)
    assert consumed == len(body)


@pytest.mark.parametrize("delta", [-1, 0, 1])
async def test_registration_body_limit_boundary(auth_app, delta):
    size = DEFAULT_MAX_REQUEST_BODY_SIZE + delta
    body = b'{"padding":"' + b"x" * (size - len(b'{"padding":""}')) + b'"}'
    assert len(body) == size
    status, consumed, _ = await post_body(
        auth_app, "/register", body, content_length=False
    )
    assert status == (413 if delta > 0 else 400)
    assert consumed == len(body)


@pytest.mark.parametrize("path", ["/token", "/register", "/revoke"])
async def test_auth_preflight_does_not_read_body(auth_app, path):
    status, consumed, headers = await post_body(
        auth_app,
        path,
        oversized_body(path),
        content_length=True,
        method="OPTIONS",
        extra_headers=[
            (b"access-control-request-method", b"POST"),
            (b"access-control-request-headers", b"mcp-protocol-version"),
        ],
    )
    assert status == 200
    assert consumed == 0
    assert headers[b"access-control-allow-origin"] == b"*"
    assert b"mcp-protocol-version" in headers[b"access-control-allow-headers"].lower()
