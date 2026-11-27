"""Generate and edit images with the Gemini API from the command line.

Talks to the REST endpoint directly, so it needs nothing beyond the standard library.
"""

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

__version__ = "0.1.0"

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-2.5-flash-image"
EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


class GeminiError(Exception):
    """A failure worth showing to the user as a one-line message."""


def image_part(path):
    """Encode a local image file as an inline request part."""
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        raise GeminiError(f"not an image file: {path}")
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"inlineData": {"mimeType": mime, "data": data}}


def build_request(prompt, images=(), aspect_ratio=None, size=None):
    """Build the generateContent body: the prompt first, then any input images."""
    parts = [{"text": prompt}] + [image_part(p) for p in images]
    config = {"responseModalities": ["TEXT", "IMAGE"]}
    image_config = {}
    if aspect_ratio:
        image_config["aspectRatio"] = aspect_ratio
    if size:
        image_config["imageSize"] = size
    if image_config:
        config["imageConfig"] = image_config
    return {"contents": [{"parts": parts}], "generationConfig": config}


def call_api(body, api_key, model, timeout=180):
    """POST the body and return the decoded JSON response."""
    request = urllib.request.Request(
        API_URL.format(model=model),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            message = json.loads(raw)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = raw.strip() or e.reason
        raise GeminiError(f"HTTP {e.code}: {message}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise GeminiError(f"request failed: {getattr(e, 'reason', e)}") from None


def parse_response(response):
    """Return (images, text); images is a list of (mime_type, bytes).

    Raises GeminiError when the response holds no final image, with the
    block or finish reason and any text the model sent instead.
    """
    images, texts = [], []
    for candidate in response.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            if part.get("thought"):  # interim drafts from thinking models
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if inline:
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                images.append((mime, base64.b64decode(inline["data"])))
            elif part.get("text"):
                texts.append(part["text"].strip())
    text = "\n".join(t for t in texts if t)
    if not images:
        reason = response.get("promptFeedback", {}).get("blockReason") or next(
            (c["finishReason"] for c in response.get("candidates", []) if c.get("finishReason")),
            "unknown",
        )
        detail = f": {text}" if text else ""
        raise GeminiError(f"no image in response (reason: {reason}){detail}")
    return images, text


def output_paths(output, mime_types):
    """Name one file per image: out.png, out-2.png, ...

    An extension given by the user wins; otherwise it follows the image's MIME type.
    """
    base = Path(output)
    stem = base.with_suffix("") if base.suffix else base
    paths = []
    for i, mime in enumerate(mime_types, 1):
        ext = base.suffix or EXTENSIONS.get(mime, ".png")
        name = stem.name if i == 1 else f"{stem.name}-{i}"
        paths.append(stem.with_name(name + ext))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="gemini-image-gen",
        description="Generate or edit images with the Gemini API.",
    )
    parser.add_argument("prompt", help="text prompt; use - to read it from stdin")
    parser.add_argument(
        "-i", "--image", action="append", default=[], metavar="PATH",
        help="input image to edit or use as a reference (repeatable)",
    )
    parser.add_argument(
        "-o", "--output", metavar="PATH",
        help="output file or directory (default: gemini-<timestamp>.png); extra images get -2, -3, ...",
    )
    parser.add_argument("-a", "--aspect-ratio", metavar="W:H", help="for example 1:1, 16:9, 9:16")
    parser.add_argument("-s", "--size", metavar="SIZE", help="1K, 2K or 4K (models that support it)")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        parser.error("set the GEMINI_API_KEY environment variable")
    prompt = (sys.stdin.read() if args.prompt == "-" else args.prompt).strip()
    if not prompt:
        parser.error("the prompt is empty")

    try:
        body = build_request(prompt, args.image, args.aspect_ratio, args.size)
        images, text = parse_response(call_api(body, api_key, args.model))
        output = default_name = time.strftime("gemini-%Y%m%d-%H%M%S")
        if args.output:
            is_dir = args.output.endswith(("/", os.sep)) or Path(args.output).is_dir()
            output = Path(args.output) / default_name if is_dir else args.output
        paths = output_paths(output, [mime for mime, _ in images])
        for path, (_, data) in zip(paths, images):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print(path)
    except (GeminiError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if text:
        print(text, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
