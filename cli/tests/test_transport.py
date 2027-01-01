import io
import json
import secrets
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gaudium_cli.transport import Client, TransportError, _chat_chunks, sse_data


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, content_type='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/v1/models':
            self.reply(200, b'{"data":[{"id":"local"}]}')
        elif self.path == '/props?model=local%2Ftext':
            self.reply(200, b'{"ghost_drafts":{"enabled":true}}')
        elif self.path == '/redirect/props':
            self.send_response(302)
            self.send_header('Location', '/props')
            self.end_headers()
        else:
            self.reply(401, b'{"error":{"message":"invalid key"}}')

    def do_POST(self):
        self.server.received = (
            self.path, self.headers.get('Authorization'),
            json.loads(self.rfile.read(int(self.headers['Content-Length']))),
        )
        self.reply(200, b': ping\r\n\r\ndata: {"gaudium_ghost":{"draft":{"tokens":["x"]}},\r\n'
                        b'data: "choices":[]}\r\n\r\ndata: [DONE]\r\n\r\n', 'text/event-stream')


class TransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_token = secrets.token_hex(12)
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), ChatHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={'poll_interval': 0.02})
        cls.thread.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_sends_fields_and_preserves_raw_chunks(self):
        messages = [{'role': 'user', 'content': '☕'}]
        tools = [{'type': 'function', 'function': {'name': 'read'}}]
        client = Client(self.url + '/v1/', api_key=self.test_token)
        chunks = list(client.stream(messages, model='local/text', ghost=True, insight=True,
                                    tools=tools, seed=0, thinking=False, method='default',
                                    temperature=0, max_tokens=32, draft_tokens='max:3'))
        self.assertEqual(chunks, [{'gaudium_ghost': {'draft': {'tokens': ['x']}}, 'choices': []}])
        self.assertEqual(self.server.received, ('/v1/chat/completions', f'Bearer {self.test_token}', {
            'messages': messages, 'model': 'local/text', 'stream': True, 'reasoning_format': 'auto',
            'cache_prompt': True, 'timings_per_token': True, 'return_progress': True,
            'gaudium_ghost': True, 'gaudium_insight': True, 'gaudium_method': 'default',
            'gaudium_draft_tokens': 'max:3',
            'tools': tools, 'seed': 0, 'temperature': 0, 'max_tokens': 32,
            'chat_template_kwargs': {'enable_thinking': False},
        }))

    def test_models_and_model_specific_props(self):
        client = Client(self.url)
        self.assertEqual(client.models(), ['local'])
        self.assertEqual(client.props('local/text'), {'ghost_drafts': {'enabled': True}})
        with self.assertRaisesRegex(TransportError, 'HTTP 401: invalid key'):
            client.props()

    def test_redirect_refused(self):
        with self.assertRaisesRegex(TransportError, 'HTTP 302'):
            Client(self.url + '/redirect', api_key=self.test_token).props()

    def test_no_incomplete_turn_success(self):
        cases = [
            (b': still here\n\n', 'before \\[DONE\\]'),
            (b'data: {}\n\n', 'before \\[DONE\\]'),
            (b'data: nope\n\n', 'Invalid JSON'),
            (b'data: []\n\n', 'Expected an object'),
            (b'data: {"error":{"message":"backend failed"}}\n\n', 'backend failed'),
        ]
        for stream, error in cases:
            with self.subTest(stream=stream), self.assertRaisesRegex(TransportError, error):
                list(_chat_chunks(io.BytesIO(stream)))

    def test_sse_ignores_empty_and_unterminated_events(self):
        stream = b'data:\n\n: heartbeat\n\nevent: notification\ndata: hello\n\ndata: unfinished\n'
        self.assertEqual(list(sse_data(io.BytesIO(stream))), [b'hello'])
