import io
import struct
import zlib
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter
import unpng


def picture(w, h, seed=0):
    """A photo-like test image: smooth shading, edges, some noise, some pure white."""
    r = np.random.default_rng(seed)
    gray = r.integers(40, 235, (h // 24 + 2, w // 24 + 2, 1)) + r.integers(-35, 36, (h // 24 + 2, w // 24 + 2, 3))
    im = Image.fromarray(gray.clip(0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w // 4, h // 5], fill=(255, 255, 255))
    for _ in range(12):
        x, y, s = r.integers(0, w), r.integers(0, h), r.integers(5, 60)
        d.ellipse([x, y, x + s, y + s], fill=tuple(int(v) for v in r.integers(20, 240, 3)))
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(0.7))).astype(float) + r.normal(0, 2, (h, w, 1))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def jpeg(im, **kw):
    b = io.BytesIO()
    im.save(b, "JPEG", **kw)
    return b.getvalue()


def png(a, **kw):
    b = io.BytesIO()
    Image.fromarray(np.asarray(a)).save(b, "PNG", **kw)
    return b.getvalue()


def pixels(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@pytest.mark.parametrize("sub", [0, 1, 2])
@pytest.mark.parametrize("q", [30, 50, 75, 85, 90, 95])
@pytest.mark.parametrize("size", [(320, 240), (301, 223), (97, 130)])
def test_known_jpegs_are_recovered(sub, q, size):
    original = jpeg(picture(*size, seed=q), quality=q, subsampling=sub)
    p = png(pixels(original))
    r = unpng.convert(p)
    assert r is not None
    assert np.array_equal(unpng.decode(r.data), pixels(original))
    assert len(r.data) < 1.12 * len(original) + 300 and len(r.data) < 0.75 * len(p)
    if size == (320, 240) and q <= 85:
        assert np.count_nonzero((pixels(r.data) != pixels(original)).any(-1)) == r.corrected < 0.004 * 320 * 240


def test_saturated_art_and_double_compression_stay_exact():
    r = np.random.default_rng(2)
    loud = Image.fromarray(r.integers(0, 256, (12, 12, 3), np.uint8)).resize((240, 240), Image.BICUBIC)
    twice = Image.fromarray(pixels(jpeg(picture(320, 240, 4), quality=70)))
    for im, q in ((loud, 80), (twice, 95), (twice, 90)):
        data = jpeg(im, quality=q)
        res = unpng.convert(png(pixels(data)))
        assert res and np.array_equal(unpng.decode(res.data), pixels(data))
    assert len(res.data) < 1.1 * len(data)


def test_grayscale_progressive_and_custom_tables():
    im = picture(256, 192, 3)
    for data in (jpeg(im.convert("L"), quality=80), jpeg(im, quality=80, progressive=True), jpeg(im, qtables=[[3 + i // 4 for i in range(64)], [7 + i // 3 for i in range(64)]], subsampling=2)):
        r = unpng.convert(png(pixels(data)))
        assert r and np.array_equal(unpng.decode(r.data), pixels(data)) and len(r.data) < 1.15 * len(data)


def test_images_that_never_were_jpeg_are_left_alone():
    im = picture(256, 256, 5)
    shifted = pixels(jpeg(im, quality=80))[3:, 5:]
    resized = Image.fromarray(pixels(jpeg(im, quality=80))).resize((200, 200), Image.BICUBIC)
    noise = np.random.default_rng(0).integers(0, 256, (128, 128, 3), np.uint8)
    for a in (im, resized, noise, np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 255, np.uint8), picture(12, 40)):
        assert unpng.convert(png(a)) is None
    r = unpng.convert(png(shifted))  # off the 8x8 grid: either refused, or still exact
    assert r is None or np.array_equal(unpng.decode(r.data), shifted)


def test_damaged_by_edits_stays_exact():
    """Draw on the decoded image, then recover: the edit goes into the correction."""
    a = Image.fromarray(pixels(jpeg(picture(320, 240, 8), quality=75)))
    ImageDraw.Draw(a).text((40, 40), "hello", fill=(255, 0, 0))
    r = unpng.convert(png(a))
    assert r and r.corrected > 0 and np.array_equal(unpng.decode(r.data), np.asarray(a))
    assert unpng.convert(png(a), pure_only=True) is None


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def with_chunk(p, kind, body, late):
    """Insert a chunk before the first IDAT, or after the last one."""
    at = p.rindex(b"IEND") - 4 if late else p.index(b"IDAT") - 4
    return p[:at] + chunk(kind, body) + p[at:]


HIDDEN = png(pixels(jpeg(picture(128, 128, 9), quality=75)))


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("kind,body", [(b"tEXt", b"prompt\0a cat"), (b"iTXt", b"k\0\0\0\0\0v"), (b"eXIf", b"II*\0\x08\0\0\0\0\0"), (b"cICP", b"\x09\x10\0\1"), (b"gAMA", struct.pack(">I", 100000)), (b"sRGB", b"\0"), (b"pHYs", struct.pack(">IIB", 99, 99, 1)), (b"sBIT", b"\5\6\5"), (b"tIME", b"\7" * 7), (b"prIv", b"x"), (b"iCCP", b"n\0\0" + zlib.compress(b"p"))])
def test_files_with_metadata_are_left_alone(kind, body, late):
    assert unpng.convert(HIDDEN) and unpng.convert(with_chunk(HIDDEN, kind, body, late)) is None


def test_depth_alpha_trailing_data_and_other_formats_are_left_alone():
    base = Image.fromarray(pixels(HIDDEN))
    wide = (np.asarray(base).astype(int) << 8 | 7).astype(">u2").tobytes()
    rows = b"".join(b"\0" + wide[i : i + 768] for i in range(0, len(wide), 768))
    deep = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 16, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    assert np.array_equal(pixels(deep), pixels(HIDDEN))  # Pillow silently drops the low bytes
    alpha = io.BytesIO()
    base.convert("RGBA").save(alpha, "PNG")
    for data in (deep, alpha.getvalue(), HIDDEN + b"more", HIDDEN[:-20], jpeg(base), b"", b"junk"):
        assert unpng.convert(data) is None
    assert unpng.convert(with_chunk(HIDDEN, b"bKGD", b"\0\1\0\1\0\1", False))
    with pytest.raises(ValueError):
        unpng.convert(np.zeros((9, 9), np.uint8))


def test_ordinary_loaders_keep_seeing_the_same_shape():
    gray = pixels(jpeg(picture(160, 128, 3).convert("L"), quality=80))
    for a, shape in ((gray, gray.shape), (gray[..., 0], gray.shape[:2])):
        r = unpng.convert(png(a))
        assert r.pure and np.asarray(Image.open(io.BytesIO(r.data))).shape == shape and np.array_equal(unpng.decode(r.data), gray)


@pytest.mark.parametrize("size", [(301, 223), (320, 240)])
def test_every_damaged_or_resaved_file_is_an_error(size):
    a = Image.fromarray(pixels(jpeg(picture(*size, seed=8), quality=75)))
    data, want = unpng.convert(png(a)).data, np.asarray(a)
    r = np.random.default_rng(1)
    for at in r.integers(2, len(data) - 2, 400):
        bad = bytearray(data)
        bad[at] ^= 1 << int(r.integers(8))
        try:
            got = unpng.decode(bytes(bad))
        except (ValueError, OSError, SyntaxError):
            continue
        # The only way to go unnoticed is to lose our marker itself, which makes it an ordinary JPEG.
        assert np.array_equal(got, want) or b"UNPNG\0" not in bad or unpng._extra(bytes(bad)) == b""


def write(path, values, kind, **kw):
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pa.table({"id": range(len(values)), "image": pa.array(values, kind), "text": ["x"] * len(values)})
    pq.write_table(t, path, **kw)
    return t


def test_parquet_layouts(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from unpng.__main__ import main

    keep = png(picture(64, 64, 1))
    hidden = [png(pixels(jpeg(picture(200, 150, s), quality=80))) for s in range(3)]
    im = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    cell = lambda b: {"bytes": b, "path": "p.png"}
    cases = [
        ([cell(keep), *map(cell, hidden), None, cell(None), cell(b"not an image")], im, dict(compression="none")),
        ([[cell(hidden[0]), None, cell(keep)], [], None, [cell(hidden[1])]], pa.list_(im), dict(compression={"id": "zstd", "image.list.element.bytes": "none", "image.list.element.path": "gzip", "text": "snappy"})),
        ([keep, *hidden] * 3, pa.binary(), dict(row_group_size=5)),
    ]
    for i, (values, kind, kw) in enumerate(cases):
        src, dst = tmp_path / f"{i}.parquet", tmp_path / f"{i}.out.parquet"
        write(src, values, kind, **kw)
        main(["convert", str(src), str(dst), *(["--column", "image"] if kind == pa.binary() else [])])
        a, b = pq.ParquetFile(src), pq.ParquetFile(dst)
        t, u = a.read(), b.read()
        assert u.schema.equals(t.schema, check_metadata=True) and u.drop(["image"]) == t.drop(["image"])
        assert [a.metadata.row_group(g).num_rows for g in range(a.num_row_groups)] == [b.metadata.row_group(g).num_rows for g in range(b.num_row_groups)]
        codecs = lambda f: [f.metadata.row_group(0).column(c).compression for c in range(f.metadata.num_columns)]
        assert codecs(a) == codecs(b)

        def flat(v):
            return [x for y in v for x in flat(y)] if isinstance(v, list) else [v["bytes"] if isinstance(v, dict) else v]

        old, new = flat(values), flat(u.column("image").to_pylist())
        assert len(old) == len(new)
        for x, y in zip(old, new):
            assert (x == y) if x in (None, keep, b"not an image") else len(y) < len(x) and np.array_equal(unpng.decode(y), pixels(x))
        assert not list(tmp_path.glob("*.tmp"))


def test_command_line(tmp_path):
    from unpng.__main__ import main

    gray = png(pixels(jpeg(picture(128, 128, 2).convert("L"), quality=80))[..., 0])
    for name, data in (("a.png", HIDDEN), ("g.png", gray)):
        (tmp_path / name).write_bytes(data)
        main(["convert", str(tmp_path / name), str(tmp_path / "x.jpg")])
        main(["restore", str(tmp_path / "x.jpg"), str(tmp_path / "back.png")])
        x, y = Image.open(tmp_path / name), Image.open(tmp_path / "back.png")
        assert x.mode == y.mode and np.array_equal(np.asarray(x), np.asarray(y))
    main(["scan", str(tmp_path)])
    (tmp_path / "plain.jpg").write_bytes(jpeg(picture(64, 64)))
    for bad in (["restore", "x.jpg", "y.jpg"], ["restore", "plain.jpg", "y.png"], ["convert", "a.png", "a.png"], ["scan", "nothing.png"], ["scan", "plain.jpg"], ["convert", "plain.jpg", "z.jpg"]):
        with pytest.raises(SystemExit) as e:
            main([bad[0], *(str(tmp_path / x) for x in bad[1:])])
        assert e.value.code not in (0, None)
    assert not (tmp_path / "y.jpg").exists() and not (tmp_path / "y.png").exists()
