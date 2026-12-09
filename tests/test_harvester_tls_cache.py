"""Unit tests for AstroSnail verified TLS, SQLite WAL 304 cache, per-host locks, and atomic writes.

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import http.server
from pathlib import Path
import socketserver
import ssl
import threading
import time
import urllib.error

import pytest

from astrosnail.expedition import ResilientSurveyClient, SqliteHttpCache


class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_mock_survey_server():
    state = {
        "etag_hits": 0,
        "etag_304": 0,
        "lm_hits": 0,
        "lm_304": 0,
        "retry_attempts": 0,
        "not_found_attempts": 0,
        "in_flight": 0,
        "max_concurrent": 0,
        "lock": threading.Lock(),
    }
    etag_val = '"kepler-q17-v1"'
    lm_val = "Thu, 02 Jan 2025 12:00:00 GMT"

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def _send(self, code: int, body: bytes, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            with state["lock"]:
                state["in_flight"] += 1
                state["max_concurrent"] = max(state["max_concurrent"], state["in_flight"])
            try:
                if self.path == "/etag":
                    if self.headers.get("If-None-Match") == etag_val:
                        with state["lock"]:
                            state["etag_304"] += 1
                        self._send(304, b"", {"ETag": etag_val})
                        return
                    with state["lock"]:
                        state["etag_hits"] += 1
                    self._send(200, b'{"target":"KIC_10666592"}', {"ETag": etag_val})
                    return

                if self.path == "/lastmod":
                    if self.headers.get("If-Modified-Since") == lm_val:
                        with state["lock"]:
                            state["lm_304"] += 1
                        self._send(304, b"", {"Last-Modified": lm_val})
                        return
                    with state["lock"]:
                        state["lm_hits"] += 1
                    self._send(200, b'{"survey":"TESS"}', {"Last-Modified": lm_val})
                    return

                if self.path == "/transient":
                    with state["lock"]:
                        state["retry_attempts"] += 1
                        n = state["retry_attempts"]
                    if n == 1:
                        self._send(429, b"rate limited")
                    elif n == 2:
                        self._send(503, b"service unavailable")
                    else:
                        self._send(200, b'{"ok":true}')
                    return

                if self.path == "/missing":
                    with state["lock"]:
                        state["not_found_attempts"] += 1
                    self._send(404, b"not found")
                    return

                if self.path.startswith("/slow"):
                    time.sleep(0.05)
                    self._send(200, b'{"slow":true}')
                    return

                self._send(404, b"unknown")
            finally:
                with state["lock"]:
                    state["in_flight"] -= 1

    srv = _ThreadedServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    return srv, thread, f"http://127.0.0.1:{port}", state


def test_verified_tls_default_and_opt_in_insecure():
    default_client = ResilientSurveyClient()
    try:
        assert default_client.ssl_context.verify_mode == ssl.CERT_REQUIRED
        assert default_client.ssl_context.check_hostname is True
        assert default_client.allow_insecure_tls is False
    finally:
        default_client.close()

    insecure_client = ResilientSurveyClient(allow_insecure_tls=True)
    try:
        assert insecure_client.ssl_context.verify_mode == ssl.CERT_NONE
        assert insecure_client.allow_insecure_tls is True
    finally:
        insecure_client.close()


def test_wal_cache_304_etag_last_modified_backoff_and_host_lock(tmp_path: Path):
    srv, thread, base_url, state = _start_mock_survey_server()
    db_path = tmp_path / "harvester_cache.sqlite3"
    sleeps = []
    try:
        client = ResilientSurveyClient(
            cache_db_path=db_path,
            sleep_fn=lambda d: sleeps.append(d),
        )
        try:
            # 1. ETag conditional 304 revalidation
            b1 = client.fetch_bytes(f"{base_url}/etag")
            assert b1 == b'{"target":"KIC_10666592"}'
            assert state["etag_hits"] == 1
            assert state["etag_304"] == 0

            b2 = client.fetch_bytes(f"{base_url}/etag")
            assert b2 == b1
            assert state["etag_hits"] == 1
            assert state["etag_304"] == 1
            assert client.revalidated_304_count == 1

            # Verify SQLite WAL mode is enabled on disk
            cache = client._ensure_cache()
            assert cache is not None
            assert cache.journal_mode() == "wal"

            # 2. Last-Modified / If-Modified-Since 304 revalidation
            lm1 = client.fetch_bytes(f"{base_url}/lastmod")
            lm2 = client.fetch_bytes(f"{base_url}/lastmod")
            assert lm1 == lm2 == b'{"survey":"TESS"}'
            assert state["lm_hits"] == 1
            assert state["lm_304"] == 1

            # 3. 429 + 503 exponential backoff succeeds on 3rd attempt
            tr = client.fetch_bytes(f"{base_url}/transient", max_retries=3)
            assert tr == b'{"ok":true}'
            assert state["retry_attempts"] == 3
            assert len(sleeps) == 2

            # 4. 404 permanent error raises immediately without retries
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                client.fetch_bytes(f"{base_url}/missing", max_retries=3)
            assert exc_info.value.code == 404
            assert state["not_found_attempts"] == 1

            # 5. Per-host concurrency lock serializes parallel fetches to the same host
            state["max_concurrent"] = 0
            threads = [
                threading.Thread(
                    target=lambda i=i: client.fetch_bytes(f"{base_url}/slow?i={i}", bypass_cache=True)
                )
                for i in range(4)
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            assert state["max_concurrent"] == 1

            # 6. Atomic .tmp write via fetch_to_file
            dest = tmp_path / "downloaded" / "target.json"
            written = client.fetch_to_file(f"{base_url}/etag", dest)
            assert written == dest
            assert dest.read_bytes() == b1
            assert list(dest.parent.glob("*.tmp.*")) == []
        finally:
            client.close()

        # 7. Persistence across client restarts: new client hits 304 on first fetch!
        client2 = ResilientSurveyClient(cache_db_path=db_path)
        try:
            b3 = client2.fetch_bytes(f"{base_url}/etag")
            assert b3 == b'{"target":"KIC_10666592"}'
            assert state["etag_hits"] == 1
            assert state["etag_304"] == 3
        finally:
            client2.close()
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)
