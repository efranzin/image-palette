# image-palette

Extract the dominant colors of an image with k-means and display them as a palette, optionally labeled with the hex code and the name of the closest named color.

![Example palette](example.png)

## Features

- Dominant colors via k-means (scikit-learn), sorted from the most to the least frequent.
- Fast on large photos: k-means runs on a reproducible random sample of the pixels.
- Handles RGB, RGBA, grayscale and palette images; mostly transparent pixels are ignored.
- Palettes are computed once and cached, so showing them again costs nothing.
- Matplotlib display with optional labels: hex code, or hex code + color name (from [The Color API](https://www.thecolorapi.com/)).
- Works offline: if the API is unreachable, the palette is still shown, just without names.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/efranzin/image-palette.git
cd image-palette
# With pip
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -e .
# With uv
uv venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
uv pip install -e .
```

## Quick start

```python
from palette import Img

img = Img("photo.jpg")
img.show()                                   # the image (rendered inline in a notebook)

palette = img.make_palette(k=5)              # k-means runs here, once
print(palette.hex())                         # ['#2b3a4f', '#c8a165', ...]
print(palette.proportions)                   # share of each color, most frequent first

img.show_palette(k=5)                        # colors only
img.show_palette(k=5, labels="rgb")          # + hex code on each swatch
img.show_palette(k=5, labels="rgb+name")     # + name of the closest named color
```

A demo notebook (`demo_palette.ipynb`) walks through all of this step by step.

## API overview

### `Img(filename)`

Opens an image. Mostly transparent pixels (alpha ≤ 127) are ignored. Raises `ValueError` if no opaque pixels are left.

| Method | Description |
| --- | --- |
| `show()` | Returns the image as a PIL `Image`. |
| `make_palette(k=5, max_pixels=50_000)` | Returns a `Palette`. Cached per `(k, max_pixels)`. If the image has more than `max_pixels` pixels, k-means is fitted on a random sample (reproducible), and counts/proportions refer to that sample. If the image has fewer than `k` distinct colors, the palette has fewer than `k` colors. |
| `show_palette(k=5, labels=None, vertical=None)` | Shortcut for `make_palette(k).show(...)`. |

### `Palette`

| Member | Description |
| --- | --- |
| `colors`, `counts`, `proportions` | Read-only NumPy arrays, sorted by frequency. |
| `hex()` | Colors as hex strings. |
| `info()` | `(name, text_color)` for each color; the name is `None` if the API could not be reached. |
| `show(labels=None, vertical=None)` | Draws the palette (see below). |

### Display options

| `labels` | Result |
| --- | --- |
| `None` | Colors only. |
| `"rgb"` | Hex code on each swatch. |
| `"rgb+name"` | Color name (bold) and hex code (smaller) on each swatch. |

`vertical=None` stacks the swatches vertically only when labels are shown, since text needs more room; pass `True` or `False` to override.

## Color names and the network

Names and readable text colors come from [The Color API](https://www.thecolorapi.com/). Only the hex code of each palette color is sent, never the image.

- Each color is requested at most once per palette: results are cached.
- If a request fails (no network, timeout, unexpected answer), the text color is computed locally from the swatch luminance, the name is omitted, and the request is retried the next time you display the palette.
- The service is third-party and may change or become unavailable; please keep the request volume reasonable.

## How it works

1. The pixels are flattened to an `(N, 3)` RGB array (transparent ones are dropped).
2. If there are more than `max_pixels`, a random sample is drawn.
3. k-means finds `k` clusters; the cluster centers are the dominant colors.
4. Clusters are sorted by size, and the result is wrapped in a `Palette`.

k-means runs in RGB space, which is simple but not perceptually uniform: colors that look similar to the eye are not always close in RGB.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests do not need network access: the color API is replaced by a fake.

## License

This project is licensed under the MIT License; see the [LICENSE](LICENSE) file for details.

## Acknowledgments

I acknowledge help from [Claude](https://claude.ai) (Anthropic) and [ChatGPT](https://chatgpt.com/) (OpenAI) with the design and refactoring of the code, type annotations, documentation, the README, the demo notebook and the tests.
