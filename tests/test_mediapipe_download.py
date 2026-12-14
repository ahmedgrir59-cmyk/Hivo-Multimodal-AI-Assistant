import base64
import hashlib
import struct
import unittest

from download_mediapipe_assets import (
    BoundedClient,
    MAX_NETWORK_TOTAL,
    NoRedirectHandler,
    crc32c,
)


class FakeResponse:
    def __init__(self, body, headers=None, status=200, url="https://files.pythonhosted.org/demo.whl"):
        self.body = body
        self.headers = headers or {}
        self.status = status
        self.url = url
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        chunk, self.body = self.body[:size], self.body[size:]
        return chunk

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeOpener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        return self.response


class MediaPipeDownloadTests(unittest.TestCase):
    def test_pypi_metadata_request_counts_bounded_response_without_extra_read(self):
        url = "https://pypi.org/pypi/numpy/2.2.6/json"
        response = FakeResponse(b"{}", {"Content-Length": "2"}, url=url)
        opener = FakeOpener(response)
        client = BoundedClient(opener=opener)
        client.metadata_bytes = 30_000_000 - 2

        self.assertEqual(client.get_pypi_json("numpy", "2.2.6"), {})
        self.assertEqual(response.read_sizes, [2])
        self.assertEqual(client.metadata_bytes, 30_000_000)
        self.assertEqual(opener.requests[0].method, "GET")

    def test_crc32c_matches_google_castagnoli_reference_vector(self):
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(base64.b64encode(struct.pack(">I", crc32c(b"123456789"))).decode(), "4waSgw==")

    def test_model_body_checks_google_crc_and_returns_local_sha256(self):
        payload = b"123456789"
        crc_b64 = "4waSgw=="
        response = FakeResponse(payload, {
            "Content-Length": str(len(payload)), "x-goog-hash": f"crc32c={crc_b64}",
        })
        output = bytearray()
        client = BoundedClient(opener=object())

        result = client.consume_response(
            response,
            {"filename": "hand_landmarker.task", "size": len(payload), "sha256": None},
            crc_b64,
            output.extend,
        )

        self.assertEqual(bytes(output), payload)
        self.assertEqual(result["crc32c"], crc_b64)
        self.assertEqual(result["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(client.artifact_bytes, len(payload))

    def test_rejects_google_crc_mismatch_and_bad_length_before_completion(self):
        response = FakeResponse(b"123456789", {
            "Content-Length": "9", "x-goog-hash": "crc32c=AAAAAAAA",
        })
        with self.assertRaisesRegex(ValueError, "CRC32C header"):
            BoundedClient(opener=object()).consume_response(
                response,
                {"filename": "hand_landmarker.task", "size": 9, "sha256": None},
                "4waSgw==",
                bytearray().extend,
            )
        self.assertEqual(response.read_sizes, [])

        response = FakeResponse(b"abc", {"Content-Length": "3"})
        with self.assertRaisesRegex(ValueError, "Content-Length"):
            BoundedClient(opener=object()).consume_response(
                response, {"filename": "x.whl", "size": 4, "sha256": "0" * 64},
                None, bytearray().extend,
            )
        self.assertEqual(response.read_sizes, [])

    def test_stops_at_remaining_global_budget_before_an_extra_read(self):
        response = FakeResponse(b"123456789", {"Content-Length": "9"})
        client = BoundedClient(opener=object())
        client.metadata_bytes = MAX_NETWORK_TOTAL - 4

        with self.assertRaisesRegex(ValueError, "byte cap"):
            client.consume_response(
                response,
                {"filename": "x.whl", "size": 9, "sha256": hashlib.sha256(b"123456789").hexdigest()},
                None,
                bytearray().extend,
            )

        self.assertEqual(response.read_sizes, [4])
        self.assertEqual(client.artifact_bytes, 4)

    def test_redirect_is_declined_by_urllib_before_followup_request(self):
        handler = NoRedirectHandler()
        request = __import__("urllib.request", fromlist=["Request"]).Request(
            "https://pypi.org/pypi/demo/1/json"
        )

        self.assertIsNone(handler.redirect_request(
            request, object(), 302, "Found", {"Location": "https://evil.example/x"},
            "https://evil.example/x",
        ))


if __name__ == "__main__":
    unittest.main()
