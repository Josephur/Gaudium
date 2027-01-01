"""HTTP client for Gaudium's model, capability, and streamed chat endpoints."""

import json
from contextlib import contextmanager
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class TransportError(RuntimeError):
    """An HTTP request or its response failed."""


class _NoRedirect(HTTPRedirectHandler):
    # Keep the API key and proxy headers on the configured endpoint.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_MAX_EVENT_BYTES = 4 * 1024 * 1024


def _error_message(value):
    error = value.get('error') if isinstance(value, dict) else None
    if isinstance(error, dict):
        return error.get('message') or error.get('type') or 'server error'
    return error or 'server error'


@contextmanager
def _request_errors():
    try:
        yield
    except HTTPError as exc:
        with exc:
            detail = exc.reason
            try:
                detail = _error_message(json.loads(exc.read(65536)))
            except (ValueError, UnicodeError, OSError, HTTPException):
                pass
        raise TransportError(f'HTTP {exc.code}: {detail}') from exc
    except (URLError, OSError, HTTPException) as exc:
        raise TransportError(f'Connection failed: {exc}') from exc


def sse_data(response):
    """Yield complete non-empty data events from an HTTP event stream as bytes."""
    # Gaudium writes LF-delimited SSE. Accept CRLF and multiline data too.
    data = bytearray()
    while True:
        line = response.readline(_MAX_EVENT_BYTES + 1)
        if not line:
            return
        if len(line) > _MAX_EVENT_BYTES:
            raise TransportError('Event stream line exceeds 4 MiB')
        line = line.rstrip(b'\r\n')
        if line:
            field, _, value = line.partition(b':')
            if field == b'data':
                value = value.removeprefix(b' ')
                if len(data) + len(value) + 1 > _MAX_EVENT_BYTES:
                    raise TransportError('Event stream event exceeds 4 MiB')
                data.extend(value + b'\n')
            continue
        if not data:
            continue
        payload = bytes(data[:-1])
        data.clear()
        if payload:
            yield payload


def _chat_chunks(response):
    for payload in sse_data(response):
        if payload == b'[DONE]':
            return
        try:
            chunk = json.loads(payload)
        except (ValueError, UnicodeError) as exc:
            raise TransportError('Invalid JSON in chat stream') from exc
        if not isinstance(chunk, dict):
            raise TransportError('Expected an object in chat stream')
        if 'error' in chunk:
            raise TransportError(str(_error_message(chunk)))
        yield chunk
    raise TransportError('Chat stream ended before [DONE]')


class Client:
    def __init__(self, base_url, api_key=None, timeout=120.0):
        base = urlsplit(base_url)
        if (base.scheme not in ('http', 'https') or not base.hostname or base.username is not None
                or base.query or base.fragment):
            raise ValueError('Expected an http(s) server URL without credentials, query, or fragment')
        self.base_url = base_url.rstrip('/').removesuffix('/v1')
        self.api_key = api_key
        self.timeout = timeout
        self._opener = build_opener(_NoRedirect())

    def open(self, path, *, method='GET', data=None, headers=None):
        """Open a path on this endpoint. The caller owns the response and HTTP errors."""
        if not path.startswith('/') or path.startswith('//'):
            raise ValueError('Expected a server-relative path')
        request = Request(self.base_url + path, data=data, headers=headers or {}, method=method)
        if self.api_key:
            request.add_unredirected_header('Authorization', 'Bearer ' + self.api_key)
        return self._opener.open(request, timeout=self.timeout)

    def _get_json(self, path):
        with _request_errors(), self.open(path, headers={'Accept': 'application/json'}) as response:
            try:
                body = json.load(response)
            except (ValueError, UnicodeError) as exc:
                raise TransportError(f'Invalid JSON from {path}') from exc
        if not isinstance(body, dict):
            raise TransportError(f'Expected a JSON object from {path}')
        return body

    def models(self):
        records = self._get_json('/v1/models').get('data')
        if not isinstance(records, list) or not all(
            isinstance(row, dict) and isinstance(row.get('id'), str) for row in records
        ):
            raise TransportError('Invalid model list from /v1/models')
        return [row['id'] for row in records]

    def props(self, model=None):
        path = '/props'
        if model:
            path += '?' + urlencode({'model': model})
        return self._get_json(path)

    def stream(self, messages, *, model=None, ghost=False, insight=False, method=None, tools=None,
               max_tokens=None, temperature=None, thinking=None, seed=None, draft_tokens=None):
        """Yield each chat chunk, including telemetry-only and tool-call chunks."""
        body = {
            'messages': messages, 'stream': True, 'timings_per_token': True, 'return_progress': True,
            'reasoning_format': 'auto', 'cache_prompt': True,
        }
        for key, value in [('model', model), ('gaudium_method', method),
                           ('gaudium_draft_tokens', draft_tokens), ('max_tokens', max_tokens),
                           ('temperature', temperature), ('seed', seed)]:
            if value is not None:
                body[key] = value
        if ghost:
            body['gaudium_ghost'] = True
        if insight:
            body['gaudium_insight'] = True
        if thinking is not None:
            body['chat_template_kwargs'] = {'enable_thinking': thinking}
        if tools:
            body['tools'] = tools
        headers = {'Accept': 'text/event-stream', 'Content-Type': 'application/json'}
        raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        with _request_errors(), self.open('/v1/chat/completions', method='POST', data=raw,
                                          headers=headers) as response:
            if response.headers.get_content_type() != 'text/event-stream':
                raise TransportError('Expected a text/event-stream chat response')
            yield from _chat_chunks(response)
