import json
import unittest
import urllib.request

from metadata_audit_mediapipe import NoRedirectHandler, ReadOnlyMetadataClient


class FakeResponse:
    def __init__(self, body=b"{}", headers=None, status=200, url="https://pypi.org/pypi/demo/json"):
        self.body = body
        self.headers = headers or {}
        self.status = status
        self.url = url
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        result, self.body = self.body[:size], self.body[size:]
        return result

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        return self.responses.pop(0)


class RedirectHarnessOpener(FakeOpener):
    def open(self, request, timeout):
        self.requests.append(request)
        response = self.responses.pop(0)
        location = response.headers.get("Location")
        if response.status in (301, 302, 303, 307, 308) and location:
            redirected = NoRedirectHandler().redirect_request(
                request, response, response.status, "Redirect", response.headers, location
            )
            if redirected is None:
                raise ValueError("redirect blocked before follow-up request")
            return self.open(redirected, timeout)
        return response


class MetadataAuditTransportTests(unittest.TestCase):
    def test_redirect_handler_refuses_redirect_before_following_external_location(self):
        response = FakeResponse(
            headers={"Location": "https://evil.example/file.whl"}, status=302
        )
        opener = RedirectHarnessOpener([response])
        client = ReadOnlyMetadataClient(opener=opener)

        with self.assertRaisesRegex(ValueError, "redirect blocked"):
            client.get_json("https://pypi.org/pypi/demo/json")

        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(opener.requests[0].full_url, "https://pypi.org/pypi/demo/json")

    def test_google_model_request_is_head_and_never_reads_a_body(self):
        response = FakeResponse(
            body=b"must not read", headers={"Content-Length": "123", "ETag": '"tag"'},
            url="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        )
        opener = FakeOpener([response])
        client = ReadOnlyMetadataClient(opener=opener)

        headers = client.head_model()

        self.assertEqual(opener.requests[0].method, "HEAD")
        self.assertEqual(headers["content_length"], "123")
        self.assertEqual(response.read_sizes, [])
        self.assertEqual(client.request_count, 1)

    def test_total_byte_cap_is_checked_before_reading_response(self):
        response = FakeResponse(
            body=json.dumps({"ok": True}).encode(), headers={"Content-Length": "100"}
        )
        opener = FakeOpener([response])
        client = ReadOnlyMetadataClient(opener=opener, max_bytes=10, max_response=8)

        with self.assertRaises(ValueError):
            client.get_json("https://pypi.org/pypi/demo/json")

        self.assertEqual(response.read_sizes, [])
        self.assertEqual(client.total_bytes, 0)
        self.assertEqual(client.request_count, 1)

    def test_remaining_total_byte_budget_is_used_for_next_response_read_limit(self):
        first = FakeResponse(body=b"123456", headers={"Content-Length": "6"})
        second = FakeResponse(body=b"123456", headers={"Content-Length": "6"})
        opener = FakeOpener([first, second])
        client = ReadOnlyMetadataClient(opener=opener, max_bytes=10, max_response=8)
        client.get_json("https://pypi.org/pypi/demo/json")

        with self.assertRaises(ValueError):
            client.get_json("https://pypi.org/pypi/demo/json")

        self.assertEqual(first.read_sizes, [8])
        self.assertEqual(second.read_sizes, [])
        self.assertEqual(client.total_bytes, 6)
        self.assertEqual(client.request_count, 2)

    def test_json_request_rejects_non_pypi_and_wheel_paths_without_transport(self):
        opener = FakeOpener([])
        client = ReadOnlyMetadataClient(opener=opener)

        for url in (
            "https://files.pythonhosted.org/packages/demo.whl",
            "https://pypi.org/simple/demo/",
            "https://evil.example/pypi/demo/json",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                client.get_json(url)

        self.assertEqual(opener.requests, [])

    def test_request_limit_counts_get_and_head_together(self):
        opener = FakeOpener([FakeResponse(body=b"{}", headers={"Content-Length": "2"})])
        client = ReadOnlyMetadataClient(opener=opener, max_requests=1)
        client.get_json("https://pypi.org/pypi/demo/json")

        with self.assertRaises(ValueError):
            client.head_model()

        self.assertEqual(client.request_count, 1)
        self.assertEqual(len(opener.requests), 1)

    def test_metadata_client_does_not_write_a_manifest_or_artifact(self):
        before = set(__import__("os").listdir("."))
        opener = FakeOpener([FakeResponse(body=b"{}", headers={"Content-Length": "2"})])
        client = ReadOnlyMetadataClient(opener=opener)
        self.assertEqual(client.get_json("https://pypi.org/pypi/demo/json"), {})
        after = set(__import__("os").listdir("."))

        self.assertEqual(after, before)
        self.assertEqual(client.total_bytes, 2)


if __name__ == "__main__":
    unittest.main()
