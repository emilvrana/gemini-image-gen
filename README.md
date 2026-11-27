# gemini-image-gen

A small command-line tool for generating and editing images with the Gemini API.
It calls the REST endpoint directly, so it has no dependencies beyond the Python
standard library.

- Text to image: describe what you want, get a PNG.
- Image editing: pass one or more input images with `-i` and say what to change.
- Aspect ratio and output size control.
- Any text the model returns is printed to stderr; saved file paths go to stdout,
  so the tool composes well in scripts.

## Install

Requires Python 3.9 or newer.

From a clone of this repository:

```sh
pipx install .   # or: pip install .
```

You can also run the single file directly: `python gemini_image_gen.py "..."`.

Create a Gemini API key and export it:

```sh
export GEMINI_API_KEY=YOUR_API_KEY
```

## Usage

```sh
# Generate an image; saved as gemini-<timestamp>.png in the current directory
gemini-image-gen "a lighthouse on a cliff at dusk, watercolor"

# Choose the file name and aspect ratio
gemini-image-gen "a minimal flat logo of a paper boat" -o boat.png -a 1:1

# Save into a directory (a trailing slash creates it if needed)
gemini-image-gen "isometric pixel-art coffee shop" -o renders/

# Edit an existing image
gemini-image-gen "replace the sky with a starry night" -i photo.jpg -o night.png

# Combine several reference images
gemini-image-gen "put the cat from the first image on the sofa from the second" \
    -i cat.png -i sofa.png -o cat-on-sofa.png

# Read a long prompt from a file
gemini-image-gen - < prompt.txt
```

| Option | Meaning |
| --- | --- |
| `-i, --image PATH` | Input image to edit or use as a reference. Repeatable. |
| `-o, --output PATH` | Output file or directory. If the model returns several images, they are saved as `name.png`, `name-2.png`, ... |
| `-a, --aspect-ratio W:H` | For example `1:1`, `3:2`, `16:9`, `9:16`, `21:9`. |
| `-s, --size SIZE` | `1K`, `2K` or `4K`, on models that support it. |
| `-m, --model ID` | Model id, default `gemini-2.5-flash-image`. |

If `-o` has no extension, the extension follows the image type the API returns.
An extension you give is kept as is.

Exit codes: `0` when at least one image was saved, `1` for API, network or file
errors and for responses without an image (a blocked prompt, for example; the
reason and any text the model sent are shown), `2` for usage errors such as a
missing `GEMINI_API_KEY`.

## Development

```sh
python -m unittest discover -s tests
```

The tests mock the HTTP call, so they need neither a key nor network access.

## License

MIT, see [LICENSE](LICENSE).
