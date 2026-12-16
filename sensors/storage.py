"""Small Spike B PNG frame. Only committed directories in this run are results."""
import json
import hashlib
from io import BytesIO
from time import perf_counter
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
from PIL import Image


def millimetres(depth):
    scaled = depth.astype(np.float64) * 1000
    valid = np.isfinite(scaled) & (scaled >= .5) & (scaled <= 65535)
    return np.where(valid, np.floor(scaled + .5), 0).astype(np.uint16)


def prepare(root, pixels, frames, quota):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # Seven raw bytes per pixel, plus compression/scanline and JSON headroom.
    estimate = pixels * 8 + frames * 65536
    if min(quota, shutil.disk_usage(root).free) < estimate:
        raise OSError("insufficient PNG storage budget")
    for directory in root.glob("*.writing"):
        if directory.is_dir():
            directory.rename(root / (uuid4().hex + ".aborted"))
    return estimate


def seal(meta):
    return hashlib.sha256(json.dumps(meta,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def commit(root, name, arrays, meta, remaining, *, metrics=None, validation=None):
    # Only collection mode may defer decoding. Always verify the encoded files.
    if validation not in (None,"strict","collection"):
        raise ValueError("validation mode")
    if validation:
        metrics = {} if metrics is None else metrics
        meta = dict(meta,checksums={},validation=validation)
    start = perf_counter()
    encode = write = reload = read_png = verify = 0.
    tmp = root / (name + ".writing")
    tmp.mkdir()
    try:
        info = tmp / "frame.json"
        if not validation:
            info.write_text('{"status":"writing"}', encoding="utf8")
        if "tag" in meta and set(meta["tag"]["modalities"]) != set(arrays) and not (
                validation and set(meta["stored"])==set(arrays)<set(meta["tag"]["modalities"])):
            raise ValueError("incomplete frame")
        png = dict(arrays)
        if "depth" in arrays:
            png["depth"] = millimetres(arrays["depth"])
        decoded = {}
        for key, pixels in png.items():
            path = tmp / (key + ".png")
            t = perf_counter()
            if metrics is None:
                Image.fromarray(pixels).save(path, compress_level=1)
            else:
                payload = BytesIO()
                Image.fromarray(pixels).save(payload, format="PNG", compress_level=1)
                encode += perf_counter()-t
                t = perf_counter()
                if validation:
                    with path.open("x+b") as f:
                        f.write(payload.getbuffer())
                        f.flush()
                        write += perf_counter()-t
                        t = perf_counter()
                        f.seek(0)
                        raw = f.read()
                        read_png += perf_counter()-t
                else:
                    path.write_bytes(payload.getbuffer())
                    write += perf_counter()-t
            t = perf_counter()
            if validation:
                if raw != payload.getvalue():
                    raise ValueError("PNG file mismatch")
                meta["checksums"][key] = dict(file=hashlib.sha256(raw).hexdigest(),
                    pixels=hashlib.sha256(pixels).hexdigest())
                verify += perf_counter()-t
                t = perf_counter()
            # PNG IHDR sample depth and color type (2 = truecolor, 0 = grayscale).
            if validation:
                header = raw[:26]
                if (header[:8]!=b"\x89PNG\r\n\x1a\n" or int.from_bytes(header[16:20],"big")!=pixels.shape[1]
                    or int.from_bytes(header[20:24],"big")!=pixels.shape[0] or raw[-8:]!=b"IEND\xaeB\x60\x82"):
                    raise ValueError("PNG structure")
            else:
                with path.open("rb") as stream:
                    header = stream.read(26)
            read_png += perf_counter()-t
            check_start = perf_counter()
            if header[24:26] != (bytes([8, 2]) if key == "rgb" else bytes([16, 0])):
                raise ValueError(f"wrong PNG type: {key}")
            verify += perf_counter()-check_start
            if validation=="collection":
                continue
            read_start = perf_counter()
            with Image.open(BytesIO(raw) if validation else path) as image:
                decoded[key] = np.array(image)
            read_png += perf_counter()-read_start
            check_start = perf_counter()
            if decoded[key].dtype != pixels.dtype or not np.array_equal(decoded[key], pixels):
                raise ValueError(f"PNG roundtrip: {key}")
            verify += perf_counter()-check_start
            reload += perf_counter()-t
        check_start = perf_counter()
        if "depth" in arrays:
            err = np.abs(png["depth"].astype(float) - arrays["depth"].astype(float)*1000)
            if not np.isfinite(err).all() or err.max() > .5:
                raise ValueError("Z quantization exceeds 0.5 mm")
        verify += perf_counter()-check_start
        if validation:
            meta["metadata_sha256"] = seal(meta)
        data = json.dumps(dict(meta, status="committed"), indent=None if validation else 2, allow_nan=False)
        if validation:
            with info.open("x+b") as f:
                f.write(data.encode())
                f.flush()
                f.seek(0)
                stored = f.read()
        else:
            info.write_text(data, encoding="utf8")
            stored = info.read_text(encoding="utf8")
        if json.loads(stored) != dict(meta, status="committed"):
            raise ValueError("metadata roundtrip")
        used = sum(p.stat().st_size for p in tmp.iterdir())
        if used > remaining:
            raise OSError("quota exceeded")
        t = perf_counter()
        tmp.rename(root / name)
        if metrics is not None:
            end = perf_counter()
            metrics.update(png_ms=encode*1000,write_ms=write*1000,reload_ms=reload*1000,
                           read_png_ms=read_png*1000,verify_ms=verify*1000,
                           rename_ms=(end-t)*1000,storage_ms=(end-start)*1000)
        return decoded, used
    except Exception:
        tmp.rename(root / (uuid4().hex + ".aborted"))
        raise
