import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import steganography as s

RNG = np.random.default_rng(7)


def images():
    y, x = np.mgrid[0:128, 0:160]
    yield "noise", RNG.integers(0, 256, (128, 160), dtype=np.uint8)
    yield "smooth", (60 + x // 4 + y // 8).astype(np.uint8)
    yield "extremes", np.where((x // 7 + y // 5) % 2, 255, 0).astype(np.uint8)
    yield "flat black", np.zeros((128, 160), np.uint8)
    yield "flat white", np.full((128, 160), 255, np.uint8)


@pytest.mark.parametrize("tiling", ["variable", "fixed", "fixed-public"])
def test_round_trip_and_wrong_key(tiling):
    cfg = s.Config(tiling=tiling)
    for name, img in images():
        for n in (0, 1, 37, 600):
            key, data = RNG.bytes(32), RNG.bytes(n)
            stego, _ = s.embed_array(img, data, key, cfg)
            assert s.extract_array(stego, key, cfg) == data, (name, n)
            with pytest.raises((s.ExtractionError, ValueError)):
                s.extract_array(stego, RNG.bytes(32), cfg)


def test_full_capacity():
    for name, img in images():
        key = RNG.bytes(32)
        _, info = s.embed_array(img, b"", key)
        data = RNG.bytes(info["capacity"] // 8)
        stego, _ = s.embed_array(img, data, key)
        assert s.extract_array(stego, key) == data, name
        with pytest.raises(ValueError):
            s.embed_array(img, data + b"xx", key)


def test_tiles_cover_every_pixel_once():
    for _ in range(50):
        H, W = RNG.integers(1, 200, 2)
        x0, r = s.logistic_seed(RNG.bytes(32))
        seen = np.zeros((H, W), int)
        for a, b, h, w, p, _ in s.variable_tiles(H, W, x0, r, 3, 8):
            seen[a:a + h, b:b + w] += 1
            assert 0 <= p < h * w
            assert min(h, H) >= min(3, H) and w >= min(3, W) and max(h, w) <= 8
        assert (seen == 1).all()


def test_receiver_sees_the_same_plan():
    for _, img in images():
        key = RNG.bytes(32)
        stego, info = s.embed_array(img, RNG.bytes(900), key)
        a, b = info["plan"], s._Plan(stego.astype(np.int64), key, s.Config())
        for name in ("pivot", "bits", "cost", "head", "rest", "rest_cost"):
            assert (getattr(a, name) == getattr(b, name)).all()


def test_logistic_orbits_do_not_repeat():
    for _ in range(300):
        t = s.variable_tiles(256, 256, *s.logistic_seed(RNG.bytes(32)), 3, 8)
        rows = {tuple(t[i:i + 6, 2:5].ravel()) for i in range(200, 700)}
        assert len(rows) > 480


def test_text_files_and_colour(tmp_path):
    from PIL import Image
    text = "Grüße, नमस्ते, hello"
    for shape in ((90, 100), (90, 100, 3)):
        a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
        Image.fromarray(RNG.integers(0, 256, shape, dtype=np.uint8)).save(a)
        s.embed_data(a, text, "secret", output_path=b)
        assert s.extract_data(b, "secret") == text
        assert s.extract_data(b, "Secret") == ""
        assert s.extract_data(a, "secret") == ""
