"""Tests for palette.py.

Run with:  pytest -v
No network access is needed: The Color API is replaced by a fake.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend, must be set before importing pyplot

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import requests  # noqa: E402
from PIL import Image  # noqa: E402

from palette import Img, Palette, _local_contrast  # noqa: E402

RED = (220, 20, 20)
BLUE = (0, 128, 255)
GREEN = (20, 180, 60)


# --------------------------------------------------------------------------- #
# Helpers and fixtures
# --------------------------------------------------------------------------- #

class FakeAPI:
    """Stand-in for `requests.get`: records calls and can be told to fail."""

    CONTRAST = "#123456"

    def __init__(self):
        self.calls: list[str] = []   # hex codes requested (without '#')
        self.fail = False            # simulate a network error
        self.payload = None          # if set, returned instead of a valid answer

    def __call__(self, url, params=None, timeout=None):
        self.calls.append(params["hex"])
        if self.fail:
            raise requests.ConnectionError("network down")
        payload = self.payload if self.payload is not None else {
            "name": {"value": f"Name {params['hex']}"},
            "contrast": {"value": self.CONTRAST},
        }

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return payload

        return Response()


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()
    monkeypatch.setattr(requests, "get", fake)
    return fake


@pytest.fixture
def shown(monkeypatch):
    """Replace plt.show: collect the figures that would have been displayed."""
    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    yield figures
    plt.close("all")


def save_blocks(path, blocks, height=20):
    """Save an image made of vertical bands: blocks = [(color, width), ...]."""
    width = sum(w for _, w in blocks)
    data = np.empty((height, width, 3), dtype=np.uint8)
    x = 0
    for color, w in blocks:
        data[:, x:x + w] = color
        x += w
    Image.fromarray(data).save(path)
    return path


@pytest.fixture
def palette():
    """A 3-color palette: light, dark, mid (sorted by frequency)."""
    return Palette(np.array([[250, 250, 250], [10, 10, 10], [200, 30, 30]]),
                   np.array([5, 3, 2]))


# --------------------------------------------------------------------------- #
# _local_contrast
# --------------------------------------------------------------------------- #

def test_local_contrast_black_on_light_white_on_dark():
    assert _local_contrast((255, 255, 255)) == "#000000"
    assert _local_contrast((0, 0, 0)) == "#ffffff"


# --------------------------------------------------------------------------- #
# Palette: data
# --------------------------------------------------------------------------- #

def test_palette_basics(palette):
    assert len(palette) == 3
    assert palette.hex() == ["#fafafa", "#0a0a0a", "#c81e1e"]
    assert palette.proportions.tolist() == [0.5, 0.3, 0.2]


def test_palette_data_is_read_only(palette):
    for array in (palette.colors, palette.counts, palette.proportions):
        with pytest.raises(ValueError):
            array[0] = 0


def test_palette_copies_its_input():
    colors = np.array([[1, 2, 3], [4, 5, 6]])
    counts = np.array([2, 1])
    pal = Palette(colors, counts)
    colors[0, 0] = 99  # the caller's array stays writable and independent
    assert pal.colors[0, 0] == 1


# --------------------------------------------------------------------------- #
# Palette.info: API, cache and fallback
# --------------------------------------------------------------------------- #

def test_info_uses_api_name_and_contrast(palette, api):
    info = palette.info()
    assert info[0] == ("Name fafafa", FakeAPI.CONTRAST)
    assert len(info) == len(palette)


def test_info_calls_api_once_per_color(palette, api):
    palette.info()
    palette.info()
    assert sorted(api.calls) == ["0a0a0a", "c81e1e", "fafafa"]


def test_info_offline_uses_local_fallback_and_is_not_cached(palette, api):
    api.fail = True
    info = palette.info()
    assert [name for name, _ in info] == [None, None, None]
    assert [c for _, c in info] == ["#000000", "#ffffff", "#ffffff"]  # light, dark, dark-ish red
    assert palette._info == {}

    # the lookups are retried once the network is back, then cached
    api.fail = False
    assert palette.info()[0][0] == "Name fafafa"
    n_calls = len(api.calls)
    palette.info()
    assert len(api.calls) == n_calls


@pytest.mark.parametrize("payload", [{}, {"name": {}}, {"name": {"value": "X"}}])
def test_info_malformed_response_falls_back(palette, api, payload):
    api.payload = payload
    assert palette.info()[0] == (None, "#000000")


# --------------------------------------------------------------------------- #
# Palette.show
# --------------------------------------------------------------------------- #

def test_show_rejects_invalid_labels(palette, shown):
    with pytest.raises(ValueError, match="labels"):
        palette.show(labels="hex")


def test_show_without_labels_has_no_text_and_no_api_calls(palette, api, shown):
    palette.show()
    assert api.calls == []
    assert len(shown[0].axes[0].texts) == 0


@pytest.mark.parametrize("labels, vertical, shape", [
    (None, None, (1, 3, 3)),        # horizontal by default
    ("rgb", None, (3, 1, 3)),       # vertical by default with labels
    ("rgb+name", None, (3, 1, 3)),
    ("rgb", False, (1, 3, 3)),      # explicit override
    (None, True, (3, 1, 3)),
])
def test_show_orientation(palette, api, shown, labels, vertical, shape):
    palette.show(labels=labels, vertical=vertical)
    assert shown[0].axes[0].images[0].get_array().shape == shape


def test_show_rgb_prints_hex_codes(palette, api, shown):
    palette.show("rgb")
    texts = [t.get_text() for t in shown[0].axes[0].texts]
    assert texts == palette.hex()


def test_show_rgb_plus_name_prints_name_and_hex(palette, api, shown):
    palette.show("rgb+name")
    texts = shown[0].axes[0].texts
    assert len(texts) == 2 * len(palette)
    names = [t for t in texts if t.get_fontweight() == "bold"]
    assert [t.get_text() for t in names] == [f"Name {h[1:]}" for h in palette.hex()]
    codes = [t for t in texts if t.get_fontweight() != "bold"]
    assert [t.get_text() for t in codes] == palette.hex()
    assert all(c.get_fontsize() < n.get_fontsize() for c, n in zip(codes, names))


def test_show_offline_still_prints_codes(palette, api, shown):
    api.fail = True
    palette.show("rgb+name")
    assert [t.get_text() for t in shown[0].axes[0].texts] == palette.hex()


def test_rgb_and_rgb_plus_name_share_text_colors_and_api_calls(palette, api, shown):
    palette.show("rgb")
    palette.show("rgb+name")
    colors_rgb = {t.get_text(): t.get_color() for t in shown[0].axes[0].texts}
    colors_name = {t.get_text(): t.get_color() for t in shown[1].axes[0].texts}
    for h in palette.hex():
        assert colors_rgb[h] == colors_name[h] == FakeAPI.CONTRAST
    assert len(api.calls) == len(palette)  # fetched once, reused by the second call


def test_show_closes_the_figure(palette, shown):
    palette.show()
    assert plt.get_fignums() == []


# --------------------------------------------------------------------------- #
# Img: loading
# --------------------------------------------------------------------------- #

def test_img_loads_rgb_image(tmp_path):
    img = Img(save_blocks(tmp_path / "a.png", [(RED, 10), (BLUE, 10)], height=5))
    assert img.pixels.shape == (100, 3)
    assert img.show().mode == "RGB"


def test_img_accepts_grayscale(tmp_path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((4, 4), 120, np.uint8)).save(path)
    assert Img(path).pixels.shape == (16, 3)


def test_img_ignores_transparent_pixels(tmp_path):
    data = np.zeros((10, 10, 4), np.uint8)       # fully transparent black...
    data[2:6, 2:6] = (*RED, 255)                 # ...with a 4x4 opaque red square
    path = tmp_path / "logo.png"
    Image.fromarray(data, "RGBA").save(path)

    img = Img(path)
    assert len(img.pixels) == 16
    assert img.make_palette(3).hex() == ["#dc1414"]


@pytest.mark.filterwarnings("error")
def test_img_palette_mode_with_transparency_does_not_warn(tmp_path):
    im = Image.new("P", (20, 20), 0)
    im.putpalette([0, 0, 0, *RED, *BLUE] + [0] * (256 - 3) * 3)
    im.paste(1, (2, 2, 10, 10))
    im.paste(2, (10, 10, 18, 18))
    path = tmp_path / "p.png"
    im.save(path, transparency=bytes([0, 255, 255]))   # index 0 transparent

    img = Img(path)                                    # a warning would fail the test
    assert len(img.pixels) == 8 * 8 * 2


def test_img_fully_transparent_raises(tmp_path):
    path = tmp_path / "empty.png"
    Image.fromarray(np.zeros((5, 5, 4), np.uint8), "RGBA").save(path)
    with pytest.raises(ValueError, match="opaque"):
        Img(path)


def test_img_missing_file():
    with pytest.raises(FileNotFoundError):
        Img("does_not_exist.png")


# --------------------------------------------------------------------------- #
# Img.make_palette
# --------------------------------------------------------------------------- #

@pytest.fixture
def three_color_img(tmp_path):
    """60% red, 30% blue, 10% green (flat colors, so k-means is exact)."""
    return Img(save_blocks(tmp_path / "three.png", [(RED, 60), (BLUE, 30), (GREEN, 10)]))


def test_palette_sorted_by_frequency(three_color_img):
    pal = three_color_img.make_palette(3)
    assert pal.hex() == ["#dc1414", "#0080ff", "#14b43c"]
    assert pal.proportions == pytest.approx([0.6, 0.3, 0.1])
    assert pal.proportions.sum() == pytest.approx(1.0)


def test_palette_is_cached_per_k_and_max_pixels(three_color_img):
    p3 = three_color_img.make_palette(3)
    assert three_color_img.make_palette(3) is p3
    assert three_color_img.make_palette(2) is not p3
    assert three_color_img.make_palette(3, max_pixels=100) is not p3


@pytest.mark.parametrize("k, max_pixels, message", [
    (0, 100, "greater than 0"),
    (-1, 100, "greater than 0"),
    (5, 3, "max_pixels"),
])
def test_make_palette_validates_arguments(three_color_img, k, max_pixels, message):
    with pytest.raises(ValueError, match=message):
        three_color_img.make_palette(k, max_pixels=max_pixels)


def test_make_palette_k_larger_than_pixel_count(tmp_path):
    img = Img(save_blocks(tmp_path / "tiny.png", [(RED, 2)], height=2))  # 4 pixels
    with pytest.raises(ValueError, match="number of pixels"):
        img.make_palette(5)


@pytest.mark.filterwarnings("error")
def test_fewer_distinct_colors_than_k(tmp_path):
    img = Img(save_blocks(tmp_path / "two.png", [(RED, 50), (BLUE, 50)]))
    pal = img.make_palette(6)                      # no ConvergenceWarning expected
    assert len(pal) == 2
    assert sorted(pal.hex()) == ["#0080ff", "#dc1414"]
    assert pal.proportions == pytest.approx([0.5, 0.5])


def test_two_color_ratio(tmp_path):
    img = Img(save_blocks(tmp_path / "ratio.png", [(RED, 80), (BLUE, 20)]))
    pal = img.make_palette(2)
    assert pal.hex()[0] == "#dc1414"               # dominant color first
    assert pal.proportions == pytest.approx([0.8, 0.2])


def test_sampling_is_used_and_reproducible(tmp_path):
    path = save_blocks(tmp_path / "big.png", [(RED, 60), (BLUE, 40)], height=50)  # 5000 px
    first = Img(path).make_palette(2, max_pixels=1000)
    second = Img(path).make_palette(2, max_pixels=1000)
    assert first.counts.sum() == 1000              # fitted on the sample only
    assert first.hex() == second.hex()
    assert first.counts.tolist() == second.counts.tolist()


def test_show_palette_delegates_to_palette(three_color_img, monkeypatch):
    received = {}
    monkeypatch.setattr(Palette, "show",
                        lambda self, labels=None, vertical=None: received.update(
                            palette=self, labels=labels, vertical=vertical))
    three_color_img.show_palette(k=3, labels="rgb", vertical=False)
    assert received["palette"] is three_color_img.make_palette(3)
    assert (received["labels"], received["vertical"]) == ("rgb", False)
