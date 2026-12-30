"""The HTTP client of the EchoTree server (``echowait.client``) over an in-memory transport.

Run: ``python tests/test_policy_client.py`` or ``pytest tests/test_policy_client.py``.
"""
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echowait import ChatReply, PolicyClient  # noqa: E402
from echowait.client import CANCEL_PATH, CHAT_PATH, FORGET_PATH  # noqa: E402


def recording(response):
    """A transport that answers every request with ``response(request)`` and keeps the requests."""
    seen = []

    def handler(request):
        seen.append(request)
        return response(request)
    return httpx.MockTransport(handler), seen


def test_the_paths_are_the_servers():
    assert (CHAT_PATH, CANCEL_PATH) == ("/v1/chat/completions", "/v1/echotree/cancel")
    assert FORGET_PATH == "/v1/echotree/forget"


def test_chat_posts_the_body_and_returns_status_and_reply():
    answer = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
    transport, seen = recording(lambda request: httpx.Response(200, json=answer, headers={"x-request-id": "r1"}))
    with PolicyClient("http://127.0.0.1:8000/", api_key="secret", transport=transport) as client:
        status, reply = client.chat({"model": "m", "messages": []}, {"X-EchoTree-Episode": "e1"})
    assert status == 200 and reply == answer and isinstance(reply, ChatReply)
    assert reply.http.status_code == 200 and reply.http.headers["x-request-id"] == "r1"
    (request,) = seen
    assert (request.method, str(request.url)) == ("POST", "http://127.0.0.1:8000/v1/chat/completions")
    assert json.loads(request.content) == {"model": "m", "messages": []}
    assert request.headers["authorization"] == "Bearer secret" and request.headers["x-echotree-episode"] == "e1"


def test_without_a_key_no_authorization_is_sent():
    transport, seen = recording(lambda request: httpx.Response(200, json={}))
    with PolicyClient("http://server:9000", transport=transport) as client:
        client.chat({"model": "m"})
        client.cancel("t1")
    assert all("authorization" not in request.headers for request in seen)


def test_cancel_posts_the_token():
    transport, seen = recording(lambda request: httpx.Response(200, json={"cancelled": "abc"}))
    with PolicyClient("http://127.0.0.1:8000", api_key="k", transport=transport) as client:
        assert client.cancel("abc") is None
    (request,) = seen
    assert (request.method, str(request.url)) == ("POST", "http://127.0.0.1:8000/v1/echotree/cancel")
    assert json.loads(request.content) == {"speculative": "abc"} and request.headers["authorization"] == "Bearer k"
    refused, _ = recording(lambda request: httpx.Response(404, json={"error": "no such trial"}))
    with PolicyClient("http://127.0.0.1:8000", transport=refused) as client:
        try:
            client.cancel("abc")
        except httpx.HTTPStatusError as error:
            assert error.response.status_code == 404
        else:
            raise AssertionError("a refused cancellation went unnoticed")


def test_forget_posts_the_episode():
    transport, seen = recording(lambda request: httpx.Response(200, json={"forgotten": "run-7"}))
    with PolicyClient("http://127.0.0.1:8000", api_key="k", transport=transport) as client:
        assert client.forget("run-7") is None
    (request,) = seen
    assert (request.method, str(request.url)) == ("POST", "http://127.0.0.1:8000/v1/echotree/forget")
    assert json.loads(request.content) == {"episode": "run-7"} and request.headers["authorization"] == "Bearer k"


def test_a_failed_status_is_returned_not_raised():
    transport, _ = recording(lambda request: httpx.Response(503, json={"error": {"message": "busy"}}))
    with PolicyClient("http://127.0.0.1:8000", transport=transport) as client:
        status, reply = client.chat({"model": "m"})
    assert status == 503 and reply == {"error": {"message": "busy"}} and reply.http.status_code == 503


def test_a_body_that_is_no_json_object_parses_as_empty():
    for content in (b"<html>bad gateway</html>", b"[1, 2]", b""):
        transport, _ = recording(lambda request: httpx.Response(502, content=content))
        with PolicyClient("http://127.0.0.1:8000", transport=transport) as client:
            status, reply = client.chat({"model": "m"})
        assert status == 502 and reply == {} and reply.http.content == content


def test_the_address_is_a_base_url_or_a_unix_socket():
    try:
        PolicyClient()
    except ValueError as error:
        assert "base_url" in str(error)
    else:
        raise AssertionError("a client without an address was accepted")
    client = PolicyClient(uds="/run/echotree.sock")         # nothing connects before the first request
    assert client.base_url == "http://localhost" and isinstance(client.transport, httpx.HTTPTransport)
    client.close()
    client = PolicyClient("http://127.0.0.1:8000/")
    assert client.base_url == "http://127.0.0.1:8000" and client.api_key is None
    client.close()


def test_close_closes_the_connection_pool():
    transport, _ = recording(lambda request: httpx.Response(200, json={}))
    with PolicyClient("http://127.0.0.1:8000", transport=transport) as client:
        assert not client._http.is_closed
    assert client._http.is_closed


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
