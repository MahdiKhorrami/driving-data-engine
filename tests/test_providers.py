"""Exercise actual HTTP serialization against an in-process fake model server."""

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from dde.providers import OpenAIAnnotationProvider, ProviderError, _parse_objects


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.server.captured = {
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "payload": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
        }
        time.sleep(self.server.delay)
        self.send_response(self.server.status)
        if self.server.status == 302:
            self.send_header("Location", "http://127.0.0.1:1/leaked-key")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        body = self.server.response_data
        try:
            self.wfile.write(json.dumps(body).encode())
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class ProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.daemon_threads = True
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "frame.png"
        Image.new("RGB", (40, 30), "gray").save(self.path)
        self.record = {
            "id": "frame-1", "image_path": "frame.png",
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "width": 40, "height": 30, "split": "train", "source_id": "video-1",
            "attributes": {}, "objects": [],
        }
        self.server.status = 200
        self.server.delay = 0
        self.server.captured = None
        self.set_response('{"objects": [{"label": "car", "bbox": [1, 2, 20, 25]}]}')
        self.provider = OpenAIAnnotationProvider(
            f"http://127.0.0.1:{self.server.server_port}/v1", "test-vlm",
            api_key="PRIVATE-TEST-TOKEN", model_revision="revision-for-test",
        )

    def set_response(self, content, finish_reason="stop"):
        self.server.response_data = {
            "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        }

    def test_real_request_uses_base64_and_does_not_send_ground_truth(self):
        self.record["objects"] = [{"label": "truck", "bbox": [1, 2, 20, 25]}]
        result = self.provider.annotate(self.record, self.root)
        captured = self.server.captured
        self.assertEqual(captured["path"], "/v1/chat/completions")
        self.assertEqual(captured["authorization"], "Bearer PRIVATE-TEST-TOKEN")
        content = captured["payload"]["messages"][0]["content"]
        self.assertEqual(base64.b64decode(content[0]["image_url"]["url"].split(",", 1)[1]),
                         self.path.read_bytes())
        self.assertIn("40 pixels wide and 30 pixels high", content[1]["text"])
        self.assertEqual(result["id"], self.record["id"])
        self.assertEqual(result["objects"][0]["label"], "car")
        self.assertEqual(result["provenance"]["label_status"], "machine_proposed_unreviewed")
        self.assertNotIn("PRIVATE-TEST-TOKEN", json.dumps(result))
        self.assertNotIn("PRIVATE-TEST-TOKEN", json.dumps(self.provider.cache_identity()))

    def test_modified_input_rejected_before_request(self):
        self.path.write_bytes(self.path.read_bytes() + b"modified")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.provider.annotate(self.record, self.root)
        self.assertIsNone(self.server.captured)

    def test_wrong_dimensions_rejected(self):
        self.record["width"] = 41
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.provider.annotate(self.record, self.root)
        self.assertIsNone(self.server.captured)

    def test_corrupt_png_rejected_even_with_matching_hash(self):
        data = bytearray(self.path.read_bytes())
        data[data.index(b"IDAT") + 5] ^= 1
        self.path.write_bytes(data)
        self.record["sha256"] = hashlib.sha256(data).hexdigest()
        with self.assertRaisesRegex(ValueError, "Invalid image"):
            self.provider.annotate(self.record, self.root)
        self.assertIsNone(self.server.captured)

    def test_path_escape_rejected_before_request(self):
        self.record["image_path"] = "../frame.png"
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.provider.annotate(self.record, self.root)
        self.assertIsNone(self.server.captured)

    def test_http_error_is_sanitized(self):
        self.server.status = 401
        self.server.response_data = {"error": "PRIVATE-TEST-TOKEN image-base64"}
        with self.assertRaises(ProviderError) as raised:
            self.provider.annotate(self.record, self.root)
        self.assertEqual(raised.exception.category, "http_error")
        self.assertNotIn("PRIVATE-TEST-TOKEN", str(raised.exception))

    def test_redirect_is_not_followed(self):
        self.server.status = 302
        with self.assertRaises(ProviderError) as raised:
            self.provider.annotate(self.record, self.root)
        self.assertEqual(raised.exception.category, "http_error")

    def test_timeout_is_bounded_and_sanitized(self):
        self.server.delay = 0.15
        provider = OpenAIAnnotationProvider(self.provider.base_url, "test-vlm", timeout=0.02)
        with self.assertRaises(ProviderError) as raised:
            provider.annotate(self.record, self.root)
        self.assertEqual(raised.exception.category, "connection_error")

    def test_truncated_output_rejected(self):
        self.set_response('{"objects": []}', finish_reason="length")
        with self.assertRaises(ProviderError) as raised:
            self.provider.annotate(self.record, self.root)
        self.assertEqual(raised.exception.category, "incomplete_output")

    def test_malformed_chat_response_rejected(self):
        self.server.response_data = {"choices": []}
        with self.assertRaises(ProviderError) as raised:
            self.provider.annotate(self.record, self.root)
        self.assertEqual(raised.exception.category, "invalid_response")

    def test_strict_json_and_optional_one_fence(self):
        self.assertEqual(_parse_objects('```json\n{"objects": []}\n```', 40, 30), [])
        self.assertEqual(_parse_objects('{"objects": []}', 40, 30), [])
        for content in [
            'Here are annotations: {"objects": []}',
            '{"objects": [], "id": "wrong"}',
            '[{"label":"car", "bbox":[1,2,20,25]}]',
            '```json\n{"objects": []}\n```\nextra',
            '{"objects": [{"label":"car", "bbox":[1,2,20,25], "score":0.9}]}',
            '{"objects": [{"label":"unknown", "bbox":[1,2,20,25]}]}',
            '{"objects": [{"label":"car", "bbox":[1,2,999,25]}]}',
            '{"objects": [{"label":"car", "bbox":[1,2,NaN,25]}]}',
        ]:
            with self.subTest(content=content), self.assertRaises(ProviderError):
                _parse_objects(content, 40, 30)

    def test_url_credentials_and_queries_rejected(self):
        for url in ["file:///tmp/x", "https://token@localhost/v1", "https://localhost/v1?key=secret"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                OpenAIAnnotationProvider(url, "model")

    def test_prompt_copy_matches_embedded_template(self):
        from dde.providers import PROMPT_TEMPLATE
        prompt = Path(__file__).parents[1] / "configs" / "vlm-prompt.txt"
        self.assertEqual(prompt.read_text(encoding="utf-8"), PROMPT_TEMPLATE)

    def test_taxonomy_changes_invalidate_prompt_identity(self):
        baseline = self.provider.cache_identity()
        with patch("dde.providers.LABELS", ("car",)):
            changed = self.provider.cache_identity()
        self.assertNotEqual(baseline["prompt_sha256"], changed["prompt_sha256"])
        self.assertEqual(changed["taxonomy"], ["car"])
        self.assertEqual(changed["model_revision"], "revision-for-test")
        self.assertEqual(changed["temperature"], 0)
        self.assertEqual(changed["max_tokens"], 2048)

    def test_deployment_configuration_changes_cache_identity(self):
        first = OpenAIAnnotationProvider(self.provider.base_url, "test-vlm", deployment_id="pixels-602112-fp16")
        second = OpenAIAnnotationProvider(self.provider.base_url, "test-vlm", deployment_id="pixels-1204224-fp16")
        self.assertNotEqual(first.cache_identity(), second.cache_identity())
        self.assertEqual(second.cache_identity()["deployment_id"], "pixels-1204224-fp16")


if __name__ == "__main__":
    unittest.main()
