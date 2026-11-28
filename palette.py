"""Extract the dominant colors of an image with k-means and display them as a palette.

Requires Python 3.10 or later.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import matplotlib.pyplot as plt
import numpy as np
import requests
from numpy.typing import NDArray
from PIL import Image
from sklearn.cluster import KMeans

COLOR_API = "https://www.thecolorapi.com/id"

# Allowed values for the `labels` argument (use None for no text).
Labels: TypeAlias = Literal["rgb", "rgb+name"]


def _local_contrast(rgb: Sequence[int]) -> str:
    """Return a readable text color (black or white) for a given RGB background.

    Used as a fallback when the color API is unavailable: the choice is based
    on the perceived luminance of the background.
    """
    r, g, b = rgb
    return "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#ffffff"


class Palette:
    """A set of dominant colors, sorted from the most to the least frequent.

    Color names and text colors are fetched lazily from The Color API and
    cached, so each color is requested at most once (failed requests are
    retried next time).
    """

    def __init__(self, colors: NDArray[np.integer], counts: NDArray[np.integer]) -> None:
        """
        Args:
            colors: Array of shape (k, 3) with RGB values, sorted by frequency.
            counts: Array of shape (k,) with the number of pixels per color.

        Notes:
            The input arrays are copied and made read-only.
        """
        self.colors = np.array(colors, copy=True)
        self.counts = np.array(counts, copy=True)
        # Prevent accidental modification of the palette data
        self.colors.flags.writeable = False
        self.counts.flags.writeable = False
        self.proportions = self.counts / self.counts.sum()
        self.proportions.flags.writeable = False
        # Cache of successful API lookups: hex code -> (name, text color).
        self._info: dict[str, tuple[str, str]] = {}

    def __len__(self) -> int:
        return len(self.colors)

    def hex(self) -> list[str]:
        """Return the colors as hex strings, e.g. ``'#2b3a4f'``."""
        return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in self.colors]

    def info(self) -> list[tuple[str | None, str]]:
        """Return ``(name, text_color)`` for each color, in palette order.

        The API is called only for colors that are not cached yet. If a lookup
        fails, the name is None, the text color is computed locally, and the
        lookup is retried on the next call.
        """
        result: list[tuple[str | None, str]] = []
        for h, rgb in zip(self.hex(), self.colors):
            cached = self._info.get(h)
            if cached is not None:
                result.append(cached)
                continue
            name, text_color = self._lookup(h, rgb)
            if name is not None:  # Cache only if the API answered
                self._info[h] = (name, text_color)
            result.append((name, text_color))
        return result

    @staticmethod
    def _lookup(hexcode: str, rgb: Sequence[int]) -> tuple[str | None, str]:
        """Query The Color API for the closest named color.

        Args:
            hexcode: Color as ``'#rrggbb'``.
            rgb: The same color as RGB values, used for the local fallback.

        Returns:
            ``(name, text_color)``. The text color is obtained from the API
            contrast field. On any network or parsing error, the name is None
            and the text color is computed locally.
        """
        try:
            r = requests.get(COLOR_API, params={"hex": hexcode[1:]}, timeout=5)
            r.raise_for_status()
            data = r.json()
            return data["name"]["value"], data["contrast"]["value"]
        except (requests.RequestException, KeyError, ValueError):
            return None, _local_contrast(rgb)

    def show(self, labels: Labels | None = None, vertical: bool | None = None) -> None:
        """Display the palette using Matplotlib.

        Args:
            labels: ``None`` for colors only, ``'rgb'`` to print the hex code
                on each swatch, ``'rgb+name'`` to also print the color name.
                Text colors are obtained from the API and cached, with a
                local luminance-based fallback if the API is unavailable.
            vertical: Stack the swatches vertically. If None, it is vertical
                only when labels are shown, since text needs more room.

        Raises:
            ValueError: If `labels` is not one of the allowed values.
        """
        if labels not in (None, "rgb", "rgb+name"):
            raise ValueError("labels must be None, 'rgb' or 'rgb+name'")
        if vertical is None:
            vertical = labels is not None

        k = len(self)
        img = self.colors.astype(np.uint8)
        if vertical:
            fig, ax = plt.subplots(figsize=(3, 0.66 * k))
            # aspect="auto" lets the cells fill the whole figure
            ax.imshow(img.reshape(k, 1, 3), aspect="auto")
        else:
            fig, ax = plt.subplots(figsize=(1.2 * k, 1.5))
            ax.imshow(img.reshape(1, k, 3))
        ax.set_xticks([])
        ax.set_yticks([])

        def put(i: int, text: str, color: str, dy: float = 0, **style: Any) -> None:
            """Write `text` at the bottom-left corner of swatch `i`, with a 6 pt margin."""
            xy = (-0.5, i + 0.5) if vertical else (i - 0.5, 0.5)
            ax.annotate(text, xy=xy, xytext=(6, 6 + dy),
                        textcoords="offset points", ha="left", va="bottom",
                        color=color, **style)

        # Vertical swatches are wide, so names can be longer before wrapping.
        wrap = 30 if vertical else 10

        if labels == "rgb":
            for i, (h, (_name, text_color)) in enumerate(zip(self.hex(), self.info())):
                put(i, h, text_color, fontsize=10)

        elif labels == "rgb+name":
            for i, (h, (name, text_color)) in enumerate(zip(self.hex(), self.info())):
                put(i, h, text_color, fontsize=8)  # Smaller hex label below the color name
                if name is not None:
                    # bold name just above the code
                    put(i, textwrap.fill(name, wrap), text_color, dy=13,
                        fontsize=10, fontweight="bold")

        plt.tight_layout()
        plt.show()
        plt.close(fig)


class Img:
    """An image from which dominant-color palettes can be extracted."""

    def __init__(self, filename: str | Path) -> None:
        """Open an image and flatten its pixels into an (N, 3) RGB array.

        The image is converted to RGB, so RGBA, grayscale and palette images
        are handled too. Mostly transparent pixels (alpha <= 127) are ignored,
        so that a transparent background does not distort the palette.
        The original file is closed after loading.

        Raises:
            ValueError: If the image has no (mostly) opaque pixels.
        """
        with Image.open(filename) as image:
            # Go through RGBA first: converting a palette image with transparency
            # straight to RGB makes Pillow emit a warning.
            rgba_img = image.convert("RGBA")
        self.img = rgba_img.convert("RGB")
        rgba = np.asarray(rgba_img)
        self.pixels = rgba[rgba[..., 3] > 127, :3]  # Keep opaque pixels, drop alpha
        if len(self.pixels) == 0:
            raise ValueError("the image has no opaque pixels")
        self._palettes: dict[tuple[int, int], Palette] = {}  # Cache: (k, max_pixels) -> Palette

    def show(self) -> Image.Image:
        """Return the image as a PIL Image object."""
        return self.img

    def make_palette(self, k: int = 5, max_pixels: int = 50_000) -> Palette:
        """Compute the `k` dominant colors with k-means.

        The result is cached per combination of `k` and `max_pixels`,
        so repeated calls with the same parameters do not recompute it.

        Args:
            k: Number of colors to extract.
            max_pixels: If the image has more pixels, k-means is fitted on a
                random sample of this size to keep it fast. The sample is
                reproducible. Counts and proportions in the palette then
                refer to the sample.

        Returns:
            A Palette sorted from the most to the least frequent color. It has
            fewer than `k` colors if the (sampled) image has fewer distinct
            colors than that.

        Raises:
            ValueError: If `k` or `max_pixels` are outside the valid range.
        """
        if k < 1:
            raise ValueError("k must be greater than 0")
        if max_pixels < k:
            raise ValueError("max_pixels must be greater than or equal to k")
        if k > len(self.pixels):
            raise ValueError("k cannot be greater than the number of pixels")

        # Reuse the cached palette if available
        key = (k, max_pixels)
        if key in self._palettes:
            return self._palettes[key]

        # Fit k-means on a random sample to reduce computation time
        pixels = self.pixels
        if len(pixels) > max_pixels:
            rng = np.random.default_rng(42)
            pixels = pixels[rng.choice(len(pixels), max_pixels, replace=False)]

        # k-means cannot find more clusters than there are distinct colors
        k_eff = min(k, len(np.unique(pixels, axis=0)))
        kmeans = KMeans(n_clusters=k_eff, random_state=42, n_init=10).fit(pixels)

        colors = np.round(kmeans.cluster_centers_).astype(int)
        counts = np.bincount(kmeans.labels_, minlength=k_eff)

        # Sort clusters by descending size
        order = np.argsort(counts)[::-1]
        palette = Palette(colors[order], counts[order])

        self._palettes[key] = palette
        return palette

    def show_palette(self, k: int = 5, labels: Labels | None = None,
                     vertical: bool | None = None) -> None:
        """Display the palette of `k` colors (see `Palette.show` for the options)."""
        self.make_palette(k).show(labels=labels, vertical=vertical)  # uses the cache
