import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import _decode, convert


def attempt(data, pure_only=False):
    """convert() that reports an unreadable image instead of stopping the whole job."""
    try:
        return convert(data, pure_only)
    except Exception as e:
        return e


def pool_map(f, items):
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        return list(ex.map(f, items))


def leaves(value):
    """The image bytes inside a cell: bytes, Hugging Face's {bytes, path}, or lists of those."""
    if isinstance(value, bytes):
        yield value
    elif isinstance(value, dict) and value.get("bytes"):
        yield value["bytes"]
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v)


def replaced(value, new):
    if isinstance(value, bytes):
        return new.get(value, value)
    if isinstance(value, dict) and value.get("bytes"):
        return {**value, "bytes": new.get(value["bytes"], value["bytes"])}
    if isinstance(value, list):
        return [replaced(v, new) for v in value]
    return value


def image_columns(schema, chosen):
    import pyarrow as pa

    def holds_images(t):
        if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
            return holds_images(t.value_type)
        return pa.types.is_struct(t) and {"bytes", "path"} <= {x.name for x in t}

    if chosen:
        if schema.get_field_index(chosen) < 0:
            sys.exit(f"unpng: no single column named {chosen!r}")
        return [chosen]
    names = [f.name for f in schema if holds_images(f.type)]
    if not names:
        sys.exit("unpng: no image column found; name it with --column")
    return names


def scan(paths, column, sample):
    """Estimate what would be saved, without writing anything."""
    import itertools

    def file(p):
        return report(p.read_bytes(), p)

    def report(data, where):
        r = attempt(data)
        if isinstance(r, Exception):
            print(f"unpng: {where}: {r}", file=sys.stderr)
            return len(data), len(data), False, False
        return len(data), len(r.data) if r else len(data), bool(r), bool(r and r.pure)

    done = pool_map(file, [p for p in paths if p.suffix.lower() == ".png"])
    for p in (p for p in paths if p.suffix.lower() == ".parquet"):
        import pyarrow.parquet as pq

        with pq.ParquetFile(p) as f:
            cols = image_columns(f.schema_arrow, column)
            cells = (v for batch in f.iter_batches(32, columns=cols) for c in batch.columns for v in c.to_pylist())
            done += pool_map(lambda b: report(b, p), itertools.islice((b for v in cells for b in leaves(v)), sample))
    before, after = sum(d[0] for d in done), sum(d[1] for d in done)
    print(f"{len(done)} images: {sum(d[2] for d in done)} hide a JPEG ({sum(d[3] for d in done)} of them need no correction)")
    if after:
        print(f"{before / 1e6:.1f} MB -> {after / 1e6:.1f} MB ({before / after:.2f}x smaller), every pixel identical")


def rewrite_parquet(src, dst, column, pure_only):
    """Copy a parquet file, replacing image bytes. Rows, row groups, other columns, schema and codecs stay."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmp, total, changed, broken = Path(f"{dst}.tmp"), 0, 0, 0
    try:
        with pq.ParquetFile(src) as f:
            cols = image_columns(f.schema_arrow, column)
            codecs = {}
            if f.num_row_groups:
                g = f.metadata.row_group(0)
                codecs = {g.column(i).path_in_schema: g.column(i).compression.replace("UNCOMPRESSED", "NONE") for i in range(g.num_columns)}
            with pq.ParquetWriter(tmp, f.schema_arrow, compression=codecs or "snappy") as out:
                for group in range(f.num_row_groups):
                    parts = []
                    for batch in f.iter_batches(256, row_groups=[group]):
                        for c in cols:
                            at = batch.schema.get_field_index(c)
                            field, values = batch.schema.field(at), batch.column(at).to_pylist()
                            images = [b for v in values for b in leaves(v)]
                            results = dict(zip(images, pool_map(lambda b: attempt(b, pure_only), images)))
                            total += len(images)
                            broken += sum(isinstance(results[b], Exception) for b in images)
                            new = {b: r.data for b, r in results.items() if r and not isinstance(r, Exception)}
                            changed += sum(b in new for b in images)
                            batch = batch.set_column(at, field, pa.array([replaced(v, new) for v in values], type=field.type))
                        parts.append(batch)
                    table = pa.Table.from_batches(parts, f.schema_arrow)
                    out.write_table(table, row_group_size=max(table.num_rows, 1))
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    a, b = Path(src).stat().st_size, Path(dst).stat().st_size
    print(f"{', '.join(cols)}: {changed} of {total} images converted: {a / 1e6:.1f} MB -> {b / 1e6:.1f} MB ({a / b:.2f}x smaller)")
    if broken:
        print(f"unpng: {broken} images could not be read and were left unchanged", file=sys.stderr)


def restore(src, dst):
    from PIL import Image

    if dst.suffix.lower() != ".png":
        sys.exit("unpng: the output must be a .png file; other formats would change pixels")
    pixels, was_gray = _decode(src.read_bytes())
    if was_gray is None:
        sys.exit(f"unpng: {src} was not made by unpng")
    Image.fromarray(pixels[..., 0] if was_gray else pixels).save(dst, format="PNG")


def main(argv=None):
    p = argparse.ArgumentParser("unpng", description=__import__("unpng").__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("scan", help="estimate the saving for PNG files, folders or parquet files; writes nothing")
    c.add_argument("paths", nargs="+", type=Path)
    c.add_argument("--sample", type=int, default=64, help="images to try per parquet file")
    c.add_argument("--column")
    c = s.add_parser("convert", help="one PNG, or a parquet file with images, to a new file")
    c.add_argument("input", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--column", help="parquet column to convert (default: every image column)")
    c.add_argument("--pure-only", action="store_true", help="convert only images that ordinary JPEG loaders decode exactly")
    c = s.add_parser("restore", help="turn a converted image back into a PNG with the original pixels")
    c.add_argument("input", type=Path)
    c.add_argument("output", type=Path)
    a = p.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")
    try:
        if a.cmd == "scan":
            files = [q for x in a.paths for q in (sorted(x.rglob("*")) if x.is_dir() else [x])]
            files = [q for q in files if q.suffix.lower() in (".png", ".parquet")]
            missing = [str(x) for x in a.paths if not x.exists()]
            if missing or not files:
                sys.exit(f"unpng: not found: {', '.join(missing)}" if missing else "unpng: no .png or .parquet files there")
            return scan(files, a.column, a.sample)
        if a.output.exists() and a.input.exists() and os.path.samefile(a.input, a.output):
            sys.exit("unpng: input and output must differ")
        if a.cmd == "restore":
            return restore(a.input, a.output)
        if a.input.suffix.lower() == ".parquet":
            return rewrite_parquet(a.input, a.output, a.column, a.pure_only)
        data = a.input.read_bytes()
        r = convert(data, a.pure_only)
        if r is None:
            sys.exit(f"unpng: {a.input}: no hidden JPEG, or it holds more than plain 8-bit pixels; nothing written")
        a.output.write_bytes(r.data)
        note = "an ordinary JPEG decoder gives the exact pixels" if r.pure else f"{r.corrected} pixels are corrected by unpng.decode()"
        print(f"{len(data)} -> {len(r.data)} bytes ({len(data) / len(r.data):.2f}x smaller); {note}")
    except (OSError, ValueError) as e:
        sys.exit(f"unpng: {e}")


if __name__ == "__main__":
    main()
