"""Optional API tests: install .[api] and httpx to execute these checks."""

import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from dde.api import create_app
from dde.providers import ProviderError


API_DEPS = (importlib.util.find_spec("fastapi") is not None
            and importlib.util.find_spec("httpx") is not None)


@unittest.skipUnless(API_DEPS, "Optional API checks require fastapi and httpx")
class APITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        self.TestClient = TestClient
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image_path = self.root / "frame.png"
        Image.new("RGB", (40, 30), "gray").save(image_path)
        self.record = {
            "id": "frame-1", "image_path": "frame.png",
            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "width": 40, "height": 30, "split": "train", "source_id": "video-1",
            "attributes": {}, "objects": [],
        }
        env_patch = patch.dict(os.environ, {
            "DDE_IMAGES_ROOT": str(self.root),
            "DDE_BASE_URL": "http://127.0.0.1:1/v1",
            "DDE_MODEL": "test-model",
            "DDE_MODEL_REVISION": "test-revision",
            "DDE_DEPLOYMENT_ID": "test-serving-config",
            "DDE_API_TOKEN": "private-test-api-token",
            "DDE_UPSTREAM_API_KEY": "private-test-upstream-token",
        })
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.headers = {"Authorization": "Bearer private-test-api-token"}

    def test_health_is_liveness_and_does_not_call_upstream(self):
        with patch("dde.api.OpenAIAnnotationProvider") as provider:
            with self.TestClient(create_app()) as client:
                response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "alive", "upstream_readiness": "not_checked"})
        provider.return_value.annotate.assert_not_called()
        self.assertNotIn("ready", response.json()["status"])

    def test_authentication_and_server_root(self):
        with patch("dde.api.OpenAIAnnotationProvider") as provider:
            provider.return_value.annotate.return_value = {"id": "frame-1", "objects": []}
            with self.TestClient(create_app()) as client:
                for headers in [{}, {"Authorization": "Bearer wrong"}]:
                    response = client.post("/annotate", json=self.record, headers=headers)
                    self.assertEqual(response.status_code, 401)
                provider.return_value.annotate.assert_not_called()
                response = client.post("/annotate", json=self.record, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"id": "frame-1", "objects": []})
        provider.return_value.annotate.assert_called_once_with(self.record, self.root.resolve())
        self.assertEqual(provider.call_args.kwargs["api_key"], "private-test-upstream-token")
        self.assertEqual(provider.call_args.kwargs["model_revision"], "test-revision")
        self.assertEqual(provider.call_args.kwargs["deployment_id"], "test-serving-config")

    def test_non_ascii_bad_auth_is_401_not_500(self):
        with patch("dde.api.OpenAIAnnotationProvider") as provider:
            with self.TestClient(create_app()) as client:
                response = client.post("/annotate", json=self.record,
                                       headers=[(b"authorization", b"Bearer \xff")])
        self.assertEqual(response.status_code, 401)
        provider.return_value.annotate.assert_not_called()

    def test_optional_auth_is_explicitly_configurable(self):
        with patch.dict(os.environ, {"DDE_API_TOKEN": ""}):
            with patch("dde.api.OpenAIAnnotationProvider") as provider:
                provider.return_value.annotate.return_value = {"id": "frame-1", "objects": []}
                with self.TestClient(create_app()) as client:
                    response = client.post("/annotate", json=self.record)
        self.assertEqual(response.status_code, 200)

    def test_upstream_errors_are_sanitized(self):
        with patch("dde.api.OpenAIAnnotationProvider") as provider:
            provider.return_value.annotate.side_effect = ProviderError(
                "http_error", "PRIVATE-SECRET server message containing the request",
            )
            with self.TestClient(create_app()) as client:
                response = client.post("/annotate", json=self.record, headers=self.headers)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"detail": {"error_category": "http_error"}})
        self.assertNotIn("PRIVATE-SECRET", response.text)
        self.assertNotIn("private-test", response.text)

    def test_invalid_records_and_paths_do_not_reach_upstream(self):
        # Use the real provider so its schema and filesystem guards are exercised
        # through FastAPI. No network request should reach this patched opener.
        with patch("dde.providers.build_opener") as opener:
            with self.TestClient(create_app()) as client:
                invalid_records = [
                    {**self.record, "image_path": "../outside.png"},
                    {**self.record, "image_path": "/etc/passwd"},
                    {**self.record, "image_path": "missing.png"},
                    {**self.record, "sha256": "0" * 64},
                    {**self.record, "width": -1},
                    {**self.record, "width": 41},
                    {**self.record, "objects": [{"label": "car", "bbox": [0, 0, 99, 99]}]},
                    {},
                ]
                for record in invalid_records:
                    with self.subTest(record=record):
                        response = client.post("/annotate", json=record, headers=self.headers)
                        self.assertEqual(response.status_code, 422)
                        self.assertEqual(response.json(), {"detail": "Invalid record or unavailable image"})
                response = client.post("/annotate", json=[self.record], headers=self.headers)
                self.assertEqual(response.status_code, 422)
        opener.assert_not_called()

    def test_missing_image_root_fails_at_startup(self):
        with patch.dict(os.environ, {"DDE_IMAGES_ROOT": str(self.root / "missing")}):
            with self.assertRaisesRegex(ValueError, "existing image directory"):
                create_app()

    def test_corrupt_image_returns_422(self):
        image_path = self.root / "frame.png"
        data = bytearray(image_path.read_bytes())
        data[data.index(b"IDAT") + 5] ^= 1
        image_path.write_bytes(data)
        self.record["sha256"] = hashlib.sha256(data).hexdigest()
        with patch("dde.providers.build_opener") as opener:
            with self.TestClient(create_app()) as client:
                response = client.post("/annotate", json=self.record, headers=self.headers)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "Invalid record or unavailable image"})
        opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
