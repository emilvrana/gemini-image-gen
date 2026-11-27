import base64
import io
import json
import os
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import gemini_image_gen as gig

PNG = b"\x89PNG\r\n\x1a\nfake"


def image_response(*blobs, mime="image/png", text=None):
    parts = [{"text": text}] if text else []
    parts += [{"inlineData": {"mimeType": mime, "data": base64.b64encode(b).decode()}} for b in blobs]
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}


class BuildRequestTest(unittest.TestCase):
    def test_text_only(self):
        body = gig.build_request("a red fox")
        self.assertEqual(body["contents"][0]["parts"], [{"text": "a red fox"}])
        self.assertEqual(body["generationConfig"], {"responseModalities": ["TEXT", "IMAGE"]})

    def test_images_and_image_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "in.png")
            src.write_bytes(PNG)
            body = gig.build_request("make it blue", [src], aspect_ratio="16:9", size="2K")
        inline = body["contents"][0]["parts"][1]["inlineData"]
        self.assertEqual(inline["mimeType"], "image/png")
        self.assertEqual(base64.b64decode(inline["data"]), PNG)
        self.assertEqual(body["generationConfig"]["imageConfig"], {"aspectRatio": "16:9", "imageSize": "2K"})

    def test_rejects_non_image(self):
        with self.assertRaisesRegex(gig.GeminiError, "not an image"):
            gig.image_part("notes.txt")


class ParseResponseTest(unittest.TestCase):
    def test_images_and_text(self):
        images, text = gig.parse_response(image_response(PNG, b"second", text=" Here you go. "))
        self.assertEqual(images, [("image/png", PNG), ("image/png", b"second")])
        self.assertEqual(text, "Here you go.")

    def test_skips_thought_parts(self):
        response = image_response(PNG)
        draft = {"inlineData": {"mimeType": "image/png", "data": "ZHJhZnQ="}, "thought": True}
        response["candidates"][0]["content"]["parts"].insert(0, draft)
        images, _ = gig.parse_response(response)
        self.assertEqual(images, [("image/png", PNG)])

    def test_blocked_prompt(self):
        with self.assertRaisesRegex(gig.GeminiError, "reason: SAFETY"):
            gig.parse_response({"promptFeedback": {"blockReason": "SAFETY"}})

    def test_text_instead_of_image(self):
        response = image_response(text="I can't draw that.")
        with self.assertRaisesRegex(gig.GeminiError, r"reason: STOP\): I can't draw that\."):
            gig.parse_response(response)


class OutputPathsTest(unittest.TestCase):
    def test_numbering_and_extensions(self):
        self.assertEqual(
            gig.output_paths("out/cat", ["image/png", "image/jpeg"]),
            [Path("out/cat.png"), Path("out/cat-2.jpg")],
        )

    def test_user_extension_wins(self):
        self.assertEqual(
            gig.output_paths("cat.webp", ["image/png", "image/png"]),
            [Path("cat.webp"), Path("cat-2.webp")],
        )


class CallApiTest(unittest.TestCase):
    def test_sends_key_header_and_model(self):
        with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"ok": 1}')) as urlopen:
            self.assertEqual(gig.call_api({"x": 1}, "YOUR_API_KEY", "some-model"), {"ok": 1})
        request = urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/models/some-model:generateContent"))
        self.assertEqual(request.get_header("X-goog-api-key"), "YOUR_API_KEY")
        self.assertEqual(json.loads(request.data), {"x": 1})

    def test_http_error_message(self):
        error = urllib.error.HTTPError(
            "https://example.com", 400, "Bad Request", {},
            io.BytesIO(b'{"error": {"message": "API key not valid."}}'),
        )
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(gig.GeminiError, "HTTP 400: API key not valid."):
                gig.call_api({}, "YOUR_API_KEY", "some-model")


class MainTest(unittest.TestCase):
    def run_main(self, argv, response):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "YOUR_API_KEY"}), \
                mock.patch.object(gig, "call_api", return_value=response), \
                redirect_stdout(out), redirect_stderr(err):
            code = gig.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "new", "fox.png")
            code, out, err = self.run_main(["a fox", "-o", str(target)], image_response(PNG, text="Done."))
            self.assertEqual(code, 0)
            self.assertEqual(target.read_bytes(), PNG)
            self.assertEqual(out.strip(), str(target))
            self.assertEqual(err.strip(), "Done.")

    def test_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "renders") + "/"  # does not exist yet
            code, out, _ = self.run_main(["a fox", "-o", target], image_response(PNG))
            written = Path(out.strip())
            self.assertEqual(code, 0)
            self.assertEqual(written.parent, Path(tmp, "renders"))
            self.assertRegex(written.name, r"^gemini-\d{8}-\d{6}\.png$")
            self.assertEqual(written.read_bytes(), PNG)

    def test_no_image_exits_1(self):
        code, out, err = self.run_main(["a fox"], {"promptFeedback": {"blockReason": "OTHER"}})
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("reason: OTHER", err)

    def test_missing_key(self):
        with mock.patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                gig.main(["a fox"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
