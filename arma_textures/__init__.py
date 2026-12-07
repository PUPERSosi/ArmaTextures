# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Pin

bl_info = {
    "name": "Arma Textures",
    "author": "Pin",
    "version": (1, 2, 0),
    "blender": (3, 6, 0),
    "location": "View3D header > Arma Tex  |  File > Import > Arma PAA",
    "description": "Reads PAA directly, parses RVMAT and builds Principled BSDF materials for imported P3D models",
    "doc_url": "https://github.com/PUPERSosi/ArmaTextures",
    "tracker_url": "https://github.com/PUPERSosi/ArmaTextures/issues",
    "category": "Material",
}

# ---------------------------------------------------------------------------
#  Layout:
#    1. LZO1X / LZSS decompressors          (pure python)
#    2. PAA reader -> numpy RGBA            (DXT1/DXT5/ARGB4444/1555/8888/AI88)
#    3. RVMAT reader                         (text config + binarized raP)
#    4. Arma path resolving (P:\ etc.)
#    5. Blender side: images, node setup, operators, panel, auto-hook
# ---------------------------------------------------------------------------

import os
import re
import struct
import hashlib
import tempfile

import numpy as np

try:
    import bpy
    from bpy.props import StringProperty, BoolProperty, IntProperty, EnumProperty
    from bpy_extras.io_utils import ImportHelper
except ImportError:          # allows using the PAA/RVMAT readers outside Blender
    bpy = None


# =========================================================================== 1
def lzo1x_decompress(src, out_len, ip=0):
    """LZO1X decompression (minilzo semantics). Returns (bytes, bytes_consumed)."""
    dst = bytearray()
    n = len(src)

    def ext_len(ip, base):
        t = 0
        while src[ip] == 0:
            t += 255
            ip += 1
        return t + base + src[ip], ip + 1

    def copy_match(dist, length):
        start = len(dst) - dist
        if start < 0:
            raise ValueError("LZO: lookbehind overrun")
        if dist >= length:
            dst.extend(dst[start:start + length])
        else:
            for i in range(length):
                dst.append(dst[start + i])

    state = 0          # 0: expect literal run, 1..3: short literals copied, 4: long literal run copied
    if src[ip] > 17:
        t = src[ip] - 17
        ip += 1
        dst.extend(src[ip:ip + t])
        ip += t
        state = 4 if t >= 4 else t

    while ip < n:
        t = src[ip]
        ip += 1
        if t < 16:
            if state == 0:                       # literal run
                if t == 0:
                    t, ip = ext_len(ip, 15)
                t += 3
                dst.extend(src[ip:ip + t])
                ip += t
                state = 4
                continue
            if state == 4:                       # 3-byte match right after a literal run
                dist = 1 + 0x0800 + (t >> 2) + (src[ip] << 2)
                ip += 1
                copy_match(dist, 3)
            else:                                # M1: 2-byte match
                dist = 1 + (t >> 2) + (src[ip] << 2)
                ip += 1
                copy_match(dist, 2)
        elif t >= 64:                            # M2
            dist = 1 + ((t >> 2) & 7) + (src[ip] << 3)
            ip += 1
            copy_match(dist, (t >> 5) + 1)
        elif t >= 32:                            # M3
            length = t & 31
            if length == 0:
                length, ip = ext_len(ip, 31)
            dist = 1 + (src[ip] >> 2) + (src[ip + 1] << 6)
            ip += 2
            copy_match(dist, length + 2)
        else:                                    # M4 (16..31)
            length = t & 7
            if length == 0:
                length, ip = ext_len(ip, 7)
            dist = ((t & 8) << 11) + (src[ip] >> 2) + (src[ip + 1] << 6)
            ip += 2
            if dist == 0:                        # end of stream marker
                break
            copy_match(dist + 0x4000, length + 2)

        s = src[ip - 2] & 3                      # trailing literals after a match
        if s:
            dst.extend(src[ip:ip + s])
            ip += s
        state = s

    if out_len and len(dst) < out_len:
        raise ValueError("LZO: output too short (%d < %d)" % (len(dst), out_len))
    return bytes(dst[:out_len] if out_len else dst), ip


def lzss_decompress(src, out_len):
    """BI LZSS (4 KiB window, filled with spaces). Trailing 4-byte checksum is ignored."""
    buf = bytearray(b" " * 4096)
    r = 4096 - 18
    dst = bytearray()
    ip, n = 0, len(src)
    flags = 0
    while len(dst) < out_len and ip < n:
        flags >>= 1
        if not (flags & 0x100):
            flags = src[ip] | 0xFF00
            ip += 1
            if ip >= n:
                break
        if flags & 1:
            c = src[ip]; ip += 1
            dst.append(c); buf[r] = c; r = (r + 1) & 4095
        else:
            if ip + 1 >= n:
                break
            i = src[ip] | ((src[ip + 1] & 0xF0) << 4)
            j = (src[ip + 1] & 0x0F) + 2
            ip += 2
            ii = r - i
            for k in range(j + 1):
                c = buf[(ii + k) & 4095]
                dst.append(c); buf[r] = c; r = (r + 1) & 4095
    return bytes(dst[:out_len])


# =========================================================================== 2
PAA_TYPES = {
    0xFF01: "DXT1", 0xFF02: "DXT2", 0xFF03: "DXT3", 0xFF04: "DXT4", 0xFF05: "DXT5",
    0x4444: "ARGB4444", 0x1555: "ARGB1555", 0x8888: "ARGB8888", 0x8080: "AI88",
}


def _rgb565(c):
    r = ((c >> 11) & 31).astype(np.float32) * (255.0 / 31.0)
    g = ((c >> 5) & 63).astype(np.float32) * (255.0 / 63.0)
    b = (c & 31).astype(np.float32) * (255.0 / 31.0)
    return np.stack([r, g, b], axis=-1)


def _dxt_color(blocks, force4):
    """blocks: (N, 8) uint8 -> (N, 16, 4) uint8."""
    c0 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
    c1 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    p0, p1 = _rgb565(c0), _rgb565(c1)
    four = (c0 > c1) | force4
    f = four[:, None]
    p2 = np.where(f, (2 * p0 + p1) / 3.0, (p0 + p1) / 2.0)
    p3 = np.where(f, (p0 + 2 * p1) / 3.0, 0.0)
    pal = np.stack([p0, p1, p2, p3], axis=1)                       # (N,4,3)
    alpha = np.full((len(blocks), 4), 255, np.uint8)
    alpha[:, 3] = np.where(four, 255, 0)
    bits = blocks[:, 4:8].copy().view("<u4").reshape(-1).astype(np.uint32)
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3  # (N,16)
    rows = np.arange(len(blocks))[:, None]
    rgb = pal[rows, idx]
    a = alpha[rows, idx]
    out = np.empty((len(blocks), 16, 4), np.uint8)
    out[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = a
    return out


def _dxt5_alpha(blocks):
    a0 = blocks[:, 0].astype(np.float32)
    a1 = blocks[:, 1].astype(np.float32)
    big = (a0 > a1)[:, None]
    k = np.arange(1, 7, dtype=np.float32)[None, :]
    interp8 = ((7 - k) * a0[:, None] + k * a1[:, None]) / 7.0           # 6 values
    k4 = np.arange(1, 5, dtype=np.float32)[None, :]
    interp6 = ((5 - k4) * a0[:, None] + k4 * a1[:, None]) / 5.0          # 4 values
    alt = np.concatenate([interp6, np.zeros((len(blocks), 1)), np.full((len(blocks), 1), 255.0)], 1)
    rest = np.where(big, interp8, alt)
    pal = np.concatenate([a0[:, None], a1[:, None], rest], 1)            # (N,8)
    b = blocks[:, 2:8].astype(np.uint64)
    bits = np.zeros(len(blocks), np.uint64)
    for i in range(6):
        bits |= b[:, i] << np.uint64(8 * i)
    idx = ((bits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)).astype(np.intp)
    return np.clip(pal[np.arange(len(blocks))[:, None], idx] + 0.5, 0, 255).astype(np.uint8)


def decode_dxt(data, w, h, fmt):
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    bsize = 8 if fmt == "DXT1" else 16
    raw = np.frombuffer(data, np.uint8, bw * bh * bsize).reshape(-1, bsize)
    if fmt == "DXT1":
        px = _dxt_color(raw, False)
    else:
        px = _dxt_color(raw[:, 8:16], True)
        if fmt in ("DXT4", "DXT5"):
            px[..., 3] = _dxt5_alpha(raw[:, 0:8])
        else:  # DXT2/3 explicit 4-bit alpha
            a = raw[:, 0:8]
            nib = np.stack([a & 15, a >> 4], -1).reshape(-1, 16)
            px[..., 3] = nib * 17
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w]


def decode_raw(data, w, h, fmt):
    if fmt == "ARGB8888":
        a = np.frombuffer(data, np.uint8, w * h * 4).reshape(h, w, 4)
        return a[..., [2, 1, 0, 3]].copy()                                # BGRA -> RGBA
    if fmt == "AI88":
        a = np.frombuffer(data, np.uint8, w * h * 2).reshape(h, w, 2)
        return np.stack([a[..., 0]] * 3 + [a[..., 1]], -1)
    v = np.frombuffer(data, "<u2", w * h).reshape(h, w).astype(np.uint32)
    if fmt == "ARGB4444":
        ch = [(v >> 8) & 15, (v >> 4) & 15, v & 15, (v >> 12) & 15]
        return (np.stack(ch, -1) * 17).astype(np.uint8)
    if fmt == "ARGB1555":
        ch = [(v >> 10) & 31, (v >> 5) & 31, v & 31]
        rgb = (np.stack(ch, -1) * 255 // 31).astype(np.uint8)
        alpha = np.where(v >> 15, 255, 0).astype(np.uint8)[..., None]
        return np.concatenate([rgb, alpha], -1)
    raise ValueError("unsupported PAA format " + fmt)


def read_paa(path, max_size=0):
    """Returns (rgba uint8 HxWx4 top-down, info dict). Picks the largest mip <= max_size (0 = full)."""
    with open(path, "rb") as f:
        buf = f.read()
    typ = struct.unpack_from("<H", buf, 0)[0]
    fmt = PAA_TYPES.get(typ)
    if fmt is None:
        raise ValueError("not a PAA/PAC file (type 0x%04X)" % typ)
    p = 2
    tags = {}
    while buf[p:p + 4] == b"GGAT":
        name = buf[p + 4:p + 8][::-1].decode("ascii", "replace")
        ln = struct.unpack_from("<I", buf, p + 8)[0]
        tags[name] = buf[p + 12:p + 12 + ln]
        p += 12 + ln
    pal_n = struct.unpack_from("<H", buf, p)[0]
    p += 2 + pal_n * 3

    mips = []
    while p + 4 <= len(buf):
        w, h = struct.unpack_from("<HH", buf, p)
        if w == 0 or h == 0:
            break
        size = buf[p + 4] | (buf[p + 5] << 8) | (buf[p + 6] << 16)
        mips.append((w, h, p + 7, size))
        p += 7 + size

    if not mips:
        raise ValueError("PAA has no mipmaps")
    chosen = mips[0]
    if max_size:
        for m in mips:
            if max(m[0] & 0x7FFF, m[1]) <= max_size:
                chosen = m
                break
        else:
            chosen = mips[-1]
    w, h, off, size = chosen
    data = buf[off:off + size]
    if fmt.startswith("DXT"):
        lzo = bool(w & 0x8000)
        w &= 0x7FFF
        need = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * (8 if fmt == "DXT1" else 16)
        if lzo:
            data, _ = lzo1x_decompress(data, need)
        img = decode_dxt(data, w, h, fmt)
    else:
        bpp = 4 if fmt == "ARGB8888" else 2
        need = w * h * bpp
        if len(data) < need:
            data = lzss_decompress(data, need)
        img = decode_raw(data, w, h, fmt)

    flags = struct.unpack_from("<I", tags["FLAG"], 0)[0] if "FLAG" in tags else 0
    info = {"format": fmt, "width": w, "height": h, "full": (mips[0][0] & 0x7FFF, mips[0][1]),
            "has_alpha": bool(flags & 1) or fmt in ("DXT5", "DXT3", "ARGB4444", "ARGB8888", "AI88"),
            "tags": sorted(tags)}
    return img, info


# =========================================================================== 3
def _cfg_strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def parse_text_config(text):
    """Very small config.cpp/rvmat parser -> nested dicts (lower-case keys). Values: str/float/list."""
    text = _cfg_strip_comments(text)
    tok = re.findall(r'"(?:[^"]|"")*"|[A-Za-z_][\w.]*|-?\d+\.?\d*(?:[eE][-+]?\d+)?|\[\]|\+=|[{}=;:,]', text)
    pos = 0

    def val(t):
        if t.startswith('"'):
            return t[1:-1].replace('""', '"')
        try:
            return float(t)
        except ValueError:
            return t

    def parse_array():
        nonlocal pos
        out = []
        pos += 1  # {
        while pos < len(tok) and tok[pos] != "}":
            if tok[pos] == "{":
                out.append(parse_array())
            elif tok[pos] != ",":
                out.append(val(tok[pos]))
                pos += 1
                continue
            else:
                pos += 1
                continue
        pos += 1
        return out

    def parse_body():
        nonlocal pos
        d = {}
        while pos < len(tok) and tok[pos] != "}":
            t = tok[pos]
            if t == "class":
                name = tok[pos + 1]
                pos += 2
                if pos < len(tok) and tok[pos] == ":":
                    pos += 2
                if pos < len(tok) and tok[pos] == "{":
                    pos += 1
                    d[name.lower()] = parse_body()
                    pos += 1  # }
            elif pos + 1 < len(tok) and tok[pos + 1] == "[]":
                pos += 3      # name [] =|+=
                d[t.lower()] = parse_array() if tok[pos] == "{" else []
            elif pos + 1 < len(tok) and tok[pos + 1] == "=":
                pos += 2
                vals = []
                while pos < len(tok) and tok[pos] not in (";", "}"):
                    vals.append(tok[pos]); pos += 1
                d[t.lower()] = val(vals[0]) if len(vals) == 1 else " ".join(vals)
                continue
            pos += 1
        return d

    return parse_body()


def parse_rap(buf):
    """Binarized config (\\0raP) -> nested dicts."""
    def asciiz(p):
        e = buf.index(b"\0", p)
        return buf[p:e].decode("latin-1"), e + 1

    def cint(p):
        v, s = 0, 0
        while True:
            b = buf[p]; p += 1
            v |= (b & 0x7F) << s
            s += 7
            if not b & 0x80:
                return v, p

    def array(p):
        n, p = cint(p)
        out = []
        for _ in range(n):
            t = buf[p]; p += 1
            if t == 0:
                s, p = asciiz(p); out.append(s)
            elif t == 1:
                out.append(struct.unpack_from("<f", buf, p)[0]); p += 4
            elif t == 2:
                out.append(struct.unpack_from("<i", buf, p)[0]); p += 4
            elif t == 3:
                a, p = array(p); out.append(a)
            elif t == 4:
                s, p = asciiz(p); out.append(s)
            else:
                raise ValueError("raP: bad array element %d" % t)
        return out, p

    def body(p):
        _, p = asciiz(p)           # parent class name
        n, p = cint(p)
        d = {}
        for _ in range(n):
            t = buf[p]; p += 1
            if t == 0:
                name, p = asciiz(p)
                off = struct.unpack_from("<I", buf, p)[0]; p += 4
                d[name.lower()] = body(off)
            elif t == 1:
                sub = buf[p]; p += 1
                name, p = asciiz(p)
                if sub in (0, 4):
                    v, p = asciiz(p)
                elif sub == 1:
                    v = struct.unpack_from("<f", buf, p)[0]; p += 4
                else:
                    v = struct.unpack_from("<i", buf, p)[0]; p += 4
                d[name.lower()] = v
            elif t == 2:
                name, p = asciiz(p)
                d[name.lower()], p = array(p)
            elif t in (3, 4):
                _, p = asciiz(p)
            elif t == 5:
                p += 4
                name, p = asciiz(p)
                d[name.lower()], p = array(p)
            else:
                raise ValueError("raP: bad entry %d" % t)
        return d

    if buf[:4] != b"\0raP":
        raise ValueError("not raP")
    return body(16)


def read_rvmat(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] == b"\0raP":
        return parse_rap(buf)
    return parse_text_config(buf.decode("utf-8", "replace"))


def rvmat_textures(cfg):
    """[(stage_name, texture_path)] for all StageN classes that have a texture."""
    out = []
    for k, v in cfg.items():
        if k.startswith("stage") and isinstance(v, dict):
            tex = v.get("texture")
            if isinstance(tex, str) and tex.strip():
                out.append((k, tex.strip()))
    out.sort(key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0))
    return out


# =========================================================================== 4
TEX_EXT = (".paa", ".pac", ".tga", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".dds", ".exr")
SOURCE_EXT = (".png", ".tga", ".tif", ".tiff")

# suffix -> role
ROLE_BY_SUFFIX = {
    "co": "color", "ca": "color", "lco": "color", "sky": "color", "mco": "color",
    "nohq": "normal", "no": "normal", "nshq": "normal", "nopx": "normal", "normalmap": "normal",
    "ns": "normal", "nof": "normal", "non": "normal", "novhq": "normal",
    "smdi": "smdi", "sm": "smdi", "spec": "smdi",
    "as": "ao", "ads": "ao",
    "mc": "macro", "dt": "detail", "cdt": "detail", "mask": "mask", "ti": "ti", "em": "emissive",
}


def texture_role(path):
    base = os.path.splitext(os.path.basename(path.replace("\\", "/")))[0].lower()
    if "_" in base:
        return ROLE_BY_SUFFIX.get(base.rsplit("_", 1)[1], "unknown")
    return "unknown"


PROC_RE = re.compile(r"#\(\s*(\w+)\s*,[^)]*\)\s*(\w+)\s*\(([^)]*)\)", re.I)


def parse_procedural(s):
    """'#(argb,8,8,3)color(0.5,0.5,0.5,1,co)' -> ('color', (r,g,b,a), 'co') or None."""
    m = PROC_RE.match(s.strip())
    if not m or m.group(2).lower() != "color":
        return None
    parts = [x.strip() for x in m.group(3).split(",")]
    nums = []
    for x in parts:
        try:
            nums.append(float(x))
        except ValueError:
            break
    while len(nums) < 4:
        nums.append(1.0)
    tag = parts[-1].lower() if parts and not re.match(r"^[\d.]+$", parts[-1]) else "co"
    return nums[:4], tag


def resolve_arma_path(ref, roots, prefer_source=True):
    """Arma path ('a3\\data_f\\x_co.paa', '\\gaw\\x.paa', absolute) -> existing file or None."""
    if not ref:
        return None
    ref = ref.strip().strip('"')
    if ref.startswith("#"):
        return None
    norm = ref.replace("\\", "/")
    candidates = []
    if os.path.isabs(ref) or re.match(r"^[A-Za-z]:", ref):
        candidates.append(norm)
    rel = norm.lstrip("/")
    for r in roots:
        if r:
            candidates.append(os.path.join(r, rel))
    for c in candidates:
        stem, ext = os.path.splitext(c)
        tries = []
        if prefer_source:
            tries += [stem + e for e in SOURCE_EXT]
        tries.append(c)
        if not ext:
            tries += [stem + e for e in (".paa",) + SOURCE_EXT]
        for t in tries:
            hit = _exists_ci(t)
            if hit:
                return hit
    return None


def _exists_ci(path):
    if os.path.isfile(path):
        return path
    if os.name == "nt":
        return None
    # case-insensitive fallback for Linux mounts of P:
    parts = os.path.normpath(path).split(os.sep)
    cur = os.sep if path.startswith(os.sep) else "."
    for part in parts:
        if not part:
            continue
        try:
            names = os.listdir(cur)
        except OSError:
            return None
        low = part.lower()
        hit = next((n for n in names if n.lower() == low), None)
        if hit is None:
            return None
        cur = os.path.join(cur, hit)
    return cur if os.path.isfile(cur) else None


def sibling(path_ref, suffix):
    """'x\\y\\name_co.paa' + 'nohq' -> 'x\\y\\name_nohq.paa'."""
    stem, ext = os.path.splitext(path_ref)
    if "_" not in os.path.basename(stem):
        return None
    return stem.rsplit("_", 1)[0] + "_" + suffix + (ext or ".paa")


# =========================================================================== 5
if bpy is not None:

    ADDON_ID = __name__

    def prefs():
        try:
            return bpy.context.preferences.addons[ADDON_ID].preferences
        except (KeyError, AttributeError):
            return None

    def _p(name, default):
        pr = prefs()
        return getattr(pr, name, default) if pr else default

    def search_roots(context_obj=None):
        roots = []
        for r in (_p("p_drive", "P:\\"), *(_p("extra_roots", "").split(";"))):
            r = r.strip()
            if r and r not in roots:
                roots.append(r)
        if os.name != "nt":
            roots += [r for r in ("/mnt/p", "/p") if os.path.isdir(r)]
        if bpy.data.filepath:
            roots.append(os.path.dirname(bpy.data.filepath))
        return roots

    def cache_dir():
        d = _p("cache_dir", "") or os.path.join(tempfile.gettempdir(), "arma_tex_cache")
        os.makedirs(d, exist_ok=True)
        return d

    # ------------------------------------------------------------- images
    def load_image(path, non_color):
        """Load any supported texture into bpy.data.images (PAA via cached PNG)."""
        max_size = _p("max_size", 0)
        ext = os.path.splitext(path)[1].lower()
        if ext in (".paa", ".pac"):
            st = os.stat(path)
            key = hashlib.md5(("%s|%d|%d|%d" % (path.lower(), st.st_mtime_ns, st.st_size, max_size)).encode()).hexdigest()[:10]
            png = os.path.join(cache_dir(), "%s_%s.png" % (os.path.splitext(os.path.basename(path))[0], key))
            if not os.path.isfile(png):
                rgba, _info = read_paa(path, max_size)
                h, w = rgba.shape[:2]
                tmp = bpy.data.images.new("__arma_tmp", w, h, alpha=True)
                px = (np.flipud(rgba).astype(np.float32) / 255.0).reshape(-1)
                tmp.pixels.foreach_set(px)
                tmp.filepath_raw = png
                tmp.file_format = "PNG"
                tmp.save()
                bpy.data.images.remove(tmp)
            file_to_load, name = png, os.path.basename(path)
        else:
            file_to_load, name = path, os.path.basename(path)

        for img in bpy.data.images:
            if img.filepath and os.path.normcase(bpy.path.abspath(img.filepath)) == os.path.normcase(file_to_load):
                img.reload()
                break
        else:
            img = bpy.data.images.load(file_to_load, check_existing=True)
        img.name = name
        img["arma_source"] = path
        try:
            img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        except TypeError:
            pass
        if non_color:
            img.alpha_mode = "CHANNEL_PACKED"
        return img

    # ------------------------------------------------- reading importer data
    PATH_LIKE = re.compile(r"\.(paa|pac|tga|png|tif|rvmat)\s*$|^#\(", re.I)

    def material_arma_refs(mat):
        """Find (texture_ref, rvmat_ref) stored on a material by any P3D importer."""
        tex, rvm = None, None

        # A3OB (Arma 3 Object Builder for Blender)
        pg = getattr(mat, "a3ob_properties_material", None)
        if pg is not None:
            ttype = getattr(pg, "texture_type", "TEX")
            rvm = getattr(pg, "material_path", "") or None
            if ttype == "COLOR" and hasattr(pg, "color_value"):
                c = list(pg.color_value)          # COLOR_GAMMA = values exactly as written in the P3D
                tex = "#(argb,8,8,3)color(%g,%g,%g,%g,%s)" % (*c[:4], getattr(pg, "color_type", "co").lower())
            elif ttype == "CUSTOM":
                tex = (getattr(pg, "color_raw", "") or "").strip() or None
            else:
                tex = getattr(pg, "texture_path", "") or None
        # ArmaToolbox (Alwarren)
        pg = getattr(mat, "armaMatProps", None)
        if pg is not None:
            ttype = getattr(pg, "texType", "Texture")
            if ttype == "Color" and hasattr(pg, "colorValue"):
                c = list(pg.colorValue)
                t2 = "#(argb,8,8,3)color(%g,%g,%g,1,%s)" % (c[0], c[1], c[2], getattr(pg, "colorType", "co").lower())
            elif ttype == "Custom":
                t2 = (getattr(pg, "colorString", "") or "").strip()
            else:
                t2 = getattr(pg, "texture", "")
            tex = tex or t2 or None
            rvm = rvm or getattr(pg, "rvMat", "") or None

        # Generic: any string property on any PropertyGroup or ID-prop of the material
        if not tex or not rvm:
            strings = []
            for k in mat.keys():
                if k.startswith("arma_tex_"):
                    continue
                v = mat.get(k)
                if isinstance(v, str):
                    strings.append((k, v))
            for prop in mat.bl_rna.properties:
                if prop.type == "POINTER" and prop.identifier not in ("node_tree", "grease_pencil", "preview",
                                                                     "library", "original", "override_library",
                                                                     "library_weak_reference", "animation_data",
                                                                     "asset_data", "paint_active_slot", "lineart"):
                    sub = getattr(mat, prop.identifier, None)
                    if sub is None or not hasattr(sub, "bl_rna") or isinstance(sub, bpy.types.ID):
                        continue
                    for sp in sub.bl_rna.properties:
                        if sp.type == "STRING":
                            strings.append((sp.identifier, getattr(sub, sp.identifier, "")))
            for k, v in strings:
                if k in ("color_raw", "colorString"):
                    continue                      # handled above according to texture type
                if not isinstance(v, str) or not PATH_LIKE.search(v.strip()):
                    continue
                if v.lower().strip().endswith(".rvmat"):
                    rvm = rvm or v
                else:
                    tex = tex or v
        # Material name as last resort (some importers name materials after the texture path)
        if not tex and PATH_LIKE.search(mat.name) and ("\\" in mat.name or mat.name.startswith("#(")):
            if mat.name.lower().endswith(".rvmat"):
                rvm = rvm or mat.name
            else:
                tex = mat.name
        if mat.get("arma_texture"):
            tex = mat["arma_texture"]
        if mat.get("arma_rvmat"):
            rvm = mat["arma_rvmat"]
        return tex, rvm

    _alpha_cache = {}

    def srgb_to_linear(c):
        c = max(0.0, min(1.0, float(c)))
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    def image_has_alpha(img):
        """Does the texture actually use alpha (any pixel < ~0.98)? Cached on the image."""
        if img is None:
            return False
        fp = bpy.path.abspath(img.filepath)
        try:
            key = (os.path.normcase(fp), os.stat(fp).st_mtime_ns)
        except OSError:
            key = (img.name, 0)
        if key in _alpha_cache:
            return _alpha_cache[key]
        res = False
        try:
            if img.channels >= 4:
                w, h = img.size
                if w and h:
                    px = np.empty(w * h * img.channels, np.float32)
                    img.pixels.foreach_get(px)
                    res = bool((px[3::img.channels] < 0.98).any())
        except Exception:  # noqa
            res = False
        _alpha_cache[key] = res
        return res

    # ----------------------------------------------------------- node build
    OUT_NAME, PLAIN_OUT_NAME = "ARMATEX_OUT", "ARMATEX_PLAIN_OUT"

    def set_material_enabled(mat, on):
        nt = mat.node_tree
        if nt is None:
            return False
        a, b = nt.nodes.get(OUT_NAME), nt.nodes.get(PLAIN_OUT_NAME)
        if a is None or b is None:
            return False
        (b if on else a).is_active_output = False
        (a if on else b).is_active_output = True
        return True

    def apply_switch_all(on):
        n = 0
        for m in bpy.data.materials:
            if m.library is None and set_material_enabled(m, on):
                n += 1
        return n

    def _input(node, *names):
        for n in names:
            if n in node.inputs:
                return node.inputs[n]
        return None

    def build_material(mat, report=None):
        tex_ref, rvm_ref = material_arma_refs(mat)
        if not tex_ref and not rvm_ref:
            return False, "no Arma texture/rvmat paths"
        roots = search_roots()
        prefer = _p("prefer_source", True)

        slots = {}            # role -> ('file', path) | ('color', rgba)
        refs = {}             # role -> original arma reference
        missing = []

        def add(role, ref):
            if role in slots or not ref:
                return
            proc = parse_procedural(ref) if ref.startswith("#") else None
            if proc:
                slots[role] = ("color", proc[0])
                refs[role] = ref
                return
            path = resolve_arma_path(ref, roots, prefer)
            if path:
                slots[role] = ("file", path)
                refs[role] = ref
            else:
                missing.append(ref)

        if tex_ref:
            r = texture_role(tex_ref)
            add("color" if r in ("color", "unknown") else r, tex_ref)

        rv_cfg = None
        if rvm_ref:
            rv_path = resolve_arma_path(rvm_ref, roots, False)
            if rv_path:
                try:
                    rv_cfg = read_rvmat(rv_path)
                except Exception as e:  # noqa
                    missing.append("%s (%s)" % (rvm_ref, e))
            else:
                missing.append(rvm_ref)
        if rv_cfg:
            for _stage, t in rvmat_textures(rv_cfg):
                role = texture_role(t)
                if t.startswith("#"):
                    pr = parse_procedural(t)
                    role = ROLE_BY_SUFFIX.get(pr[1], "unknown") if pr else "unknown"
                if role in ("normal", "smdi", "ao", "color", "emissive"):
                    add(role, t)

        if _p("guess_siblings", True) and tex_ref and not tex_ref.startswith("#"):
            for role, suf in (("normal", "nohq"), ("smdi", "smdi"), ("ao", "as")):
                if role not in slots:
                    s = sibling(tex_ref, suf)
                    p = resolve_arma_path(s, roots, prefer) if s else None
                    if p:
                        slots[role] = ("file", p)

        def rv_color(key):
            v = rv_cfg.get(key) if rv_cfg else None
            if isinstance(v, list) and len(v) >= 3:
                try:
                    c = [float(x) for x in v[:4]]
                except (TypeError, ValueError):
                    return None
                return c + [1.0] * (4 - len(c))
            return None

        diffuse = rv_color("diffuse")
        forced = rv_color("forceddiffuse")
        emissive = rv_color("emmisive") or rv_color("emissive")
        if emissive and max(emissive[:3]) <= 0.0:
            emissive = None

        if not slots and not diffuse and not emissive:
            return False, "nothing resolved: " + ", ".join(missing)

        # ---- nodes
        if hasattr(mat, "use_nodes") and not mat.use_nodes:
            mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (600, 0)
        out.name = out.label = OUT_NAME
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (250, 0)
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
        plain = nt.nodes.new("ShaderNodeBsdfPrincipled"); plain.location = (250, -900)
        plain.name = plain.label = "ARMATEX_PLAIN"
        plain.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1.0)
        plain.inputs["Roughness"].default_value = 0.7
        pout = nt.nodes.new("ShaderNodeOutputMaterial"); pout.location = (600, -900)
        pout.name = pout.label = PLAIN_OUT_NAME
        nt.links.new(plain.outputs[0], pout.inputs["Surface"])
        y = 300

        def tex_node(role, non_color):
            nonlocal y
            kind, val = slots[role]
            if kind == "color":
                n = nt.nodes.new("ShaderNodeRGB")
                rgb = [srgb_to_linear(c) for c in val[:3]] if not non_color else list(val[:3])
                n.outputs[0].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                n.label = "%s (procedural)" % role
                n.location = (-500, y); y -= 220
                return n, None, val[3]
            img = load_image(val, non_color)
            n = nt.nodes.new("ShaderNodeTexImage")
            n.image = img
            n.label = role.upper() + "  " + os.path.basename(val)
            n.location = (-500, y); y -= 300
            return n, n.outputs.get("Alpha"), None

        # color (+ rvmat diffuse tint, optional AO multiply, alpha)
        alpha_sock, alpha_val = None, 1.0
        col = None
        if "color" in slots:
            n, a_out, a_val = tex_node("color", False)
            col = n.outputs[0]
            ref_l = refs.get("color", "").lower()
            is_ca = bool(re.search(r"_ca(\.\w+)?$", ref_l)) or ref_l.rstrip(") ").endswith(",ca")
            if a_out is not None:
                if is_ca or image_has_alpha(n.image):
                    alpha_sock = a_out
            elif a_val is not None:
                alpha_val = a_val
        if diffuse and any(abs(x - 1.0) > 1e-3 for x in diffuse[:3]):
            tint = nt.nodes.new("ShaderNodeRGB"); tint.label = "rvmat diffuse[]"
            tint.outputs[0].default_value = (*diffuse[:3], 1.0)
            tint.location = (-500, y); y -= 200
            if col is None:
                col = tint.outputs[0]
            else:
                mix = nt.nodes.new("ShaderNodeMixRGB"); mix.blend_type = "MULTIPLY"; mix.label = "x diffuse"
                mix.inputs[0].default_value = 1.0; mix.location = (-150, 500)
                nt.links.new(col, mix.inputs[1]); nt.links.new(tint.outputs[0], mix.inputs[2])
                col = mix.outputs[0]
        if diffuse and diffuse[3] < 1.0:
            alpha_val *= diffuse[3]
        if col is not None:
            if "ao" in slots and _p("use_ao", False):
                ao, _, _ = tex_node("ao", True)
                mix = nt.nodes.new("ShaderNodeMixRGB"); mix.blend_type = "MULTIPLY"; mix.label = "x _as"
                mix.inputs[0].default_value = 1.0; mix.location = (-150, 350)
                nt.links.new(col, mix.inputs[1]); nt.links.new(ao.outputs[0], mix.inputs[2])
                col = mix.outputs[0]
            nt.links.new(col, bsdf.inputs["Base Color"])

        if _p("use_alpha", True) and (alpha_sock is not None or alpha_val < 0.999):
            a_in = bsdf.inputs["Alpha"]
            if alpha_sock is not None and alpha_val < 0.999:
                m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"; m.location = (-150, 200)
                nt.links.new(alpha_sock, m.inputs[0]); m.inputs[1].default_value = alpha_val
                nt.links.new(m.outputs[0], a_in)
            elif alpha_sock is not None:
                nt.links.new(alpha_sock, a_in)
            else:
                a_in.default_value = alpha_val
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"
            if hasattr(mat, "blend_method"):
                try:
                    mat.blend_method = "HASHED"
                except (TypeError, AttributeError):
                    pass
            if hasattr(mat, "use_backface_culling"):
                mat.use_backface_culling = False

        if emissive and "emissive" not in slots:
            ei = _input(bsdf, "Emission Color", "Emission")
            if ei:
                ei.default_value = (*emissive[:3], 1.0)
                es = _input(bsdf, "Emission Strength")
                if es: es.default_value = 1.0

        # smdi: G = specular, B = glossiness
        if "smdi" in slots:
            n, _, _ = tex_node("smdi", True)
            if slots["smdi"][0] == "color":
                v = slots["smdi"][1]
                spec, gloss = v[1], v[2]
                si = _input(bsdf, "Specular IOR Level", "Specular")
                if si: si.default_value = spec
                bsdf.inputs["Roughness"].default_value = 1.0 - gloss
                nt.nodes.remove(n)
            else:
                sep = nt.nodes.new("ShaderNodeSeparateColor") if hasattr(bpy.types, "ShaderNodeSeparateColor") \
                    else nt.nodes.new("ShaderNodeSeparateRGB")
                sep.location = (-180, n.location.y)
                nt.links.new(n.outputs[0], sep.inputs[0])
                inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"
                inv.inputs[0].default_value = 1.0; inv.location = (0, n.location.y - 40)
                nt.links.new(sep.outputs[2], inv.inputs[1])
                nt.links.new(inv.outputs[0], bsdf.inputs["Roughness"])
                si = _input(bsdf, "Specular IOR Level", "Specular")
                if si:
                    nt.links.new(sep.outputs[1], si)
        else:
            bsdf.inputs["Roughness"].default_value = 0.8

        # normal
        if "normal" in slots and slots["normal"][0] == "file":
            n, _, _ = tex_node("normal", True)
            src = n.outputs[0]
            if _p("flip_green", False):
                sep = nt.nodes.new("ShaderNodeSeparateColor"); sep.location = (-200, n.location.y)
                inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"
                inv.inputs[0].default_value = 1.0; inv.location = (-40, n.location.y - 60)
                com = nt.nodes.new("ShaderNodeCombineColor"); com.location = (100, n.location.y)
                nt.links.new(src, sep.inputs[0])
                nt.links.new(sep.outputs[0], com.inputs[0])
                nt.links.new(sep.outputs[1], inv.inputs[1]); nt.links.new(inv.outputs[0], com.inputs[1])
                nt.links.new(sep.outputs[2], com.inputs[2])
                src = com.outputs[0]
            nm = nt.nodes.new("ShaderNodeNormalMap"); nm.location = (60, n.location.y - 160)
            nm.inputs["Strength"].default_value = _p("normal_strength", 1.0)
            nt.links.new(src, nm.inputs["Color"])
            nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])

        # emissive (_em / emmisive rvmat value)
        if "emissive" in slots and slots["emissive"][0] == "file":
            n, _, _ = tex_node("emissive", False)
            ei = _input(bsdf, "Emission Color", "Emission")
            if ei:
                nt.links.new(n.outputs[0], ei)
                es = _input(bsdf, "Emission Strength")
                if es: es.default_value = 1.0

        set_material_enabled(mat, _p("enabled", True))
        mat["arma_tex_state"] = "ok"
        mat["arma_tex_resolved"] = ";".join("%s=%s" % (k, v[1] if v[0] == "file" else "procedural")
                                            for k, v in slots.items())
        msg = "%d texture(s)" % len(slots)
        if missing:
            msg += ", missing: " + ", ".join(missing)
        return True, msg

    def process_materials(mats, report=None, force=False):
        ok = fail = 0
        for mat in mats:
            if mat is None or mat.library is not None:
                continue
            if not force and mat.get("arma_tex_state"):
                continue
            try:
                done, msg = build_material(mat, report)
            except Exception as e:  # noqa
                done, msg = False, "error: %s" % e
            if report is None and msg and not msg.startswith("no Arma"):
                print("[ArmaTex] %s: %s" % (mat.name, msg))
            if done:
                ok += 1
            else:
                mat["arma_tex_state"] = "skip"
                if msg.startswith("no Arma"):
                    continue
                fail += 1
            if report and msg and not msg.startswith("no Arma"):
                report({"INFO" if done else "WARNING"}, "%s: %s" % (mat.name, msg))
        return ok, fail

    def mats_of(objs):
        seen = []
        for o in objs:
            for s in getattr(o, "material_slots", []):
                if s.material and s.material not in seen:
                    seen.append(s.material)
        return seen

    def show_material_preview(context):
        for area in context.screen.areas if context.screen else []:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D" and sp.shading.type == "SOLID":
                        sp.shading.type = "MATERIAL"

    # ------------------------------------------------------------- prefs
    def _set_normal_strength(v):
        for m in bpy.data.materials:
            if m.library is None and m.get("arma_tex_state") == "ok" and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.bl_idname == "ShaderNodeNormalMap":
                        n.inputs["Strength"].default_value = v

    def _upd_enabled(self, context):
        apply_switch_all(self.enabled)
        _known["force"] = True

    def _upd_rebuild(self, context):
        built = [m for m in bpy.data.materials if m.library is None and m.get("arma_tex_state") == "ok"]
        if built:
            process_materials(built, None, force=True)

    class ARMATEX_Prefs(bpy.types.AddonPreferences):
        bl_idname = ADDON_ID
        enabled: BoolProperty(name="Arma textures ON", default=True, update=_upd_enabled,
                              description="Show Arma textures (ON) or a plain grey material (OFF). Also pauses Auto")
        p_drive: StringProperty(name="P drive / data root", default="P:\\", subtype="DIR_PATH")
        extra_roots: StringProperty(name="Extra roots (; separated)", default="")
        cache_dir: StringProperty(name="PNG cache folder", default="", subtype="DIR_PATH",
                                  description="Where decoded PAA are kept. Empty = system temp")
        prefer_source: BoolProperty(name="Prefer source TGA/PNG next to PAA", default=True)
        guess_siblings: BoolProperty(name="Guess _nohq/_smdi/_as if no rvmat", default=True)
        max_size: IntProperty(name="Max texture size (0 = full)", default=2048, min=0, max=16384, update=_upd_rebuild)
        auto: BoolProperty(name="Auto-apply to newly imported materials", default=True)
        auto_safe: BoolProperty(name="Auto: skip hand-made node trees", default=True,
                                description="Auto mode only rebuilds materials whose nodes are empty or default "
                                            "(Principled/Output/unloaded image). Buttons always rebuild")
        auto_preview: BoolProperty(name="Switch viewport to Material Preview", default=True)
        use_alpha: BoolProperty(name="Use texture / rvmat alpha", default=True, update=_upd_rebuild)
        use_ao: BoolProperty(name="Multiply _as into color", default=False, update=_upd_rebuild)
        flip_green: BoolProperty(name="Flip normal green (DirectX)", default=False, update=_upd_rebuild)
        normal_strength: bpy.props.FloatProperty(name="Normal strength", default=1.0, min=0, max=5,
                                                  update=lambda self, ctx: _set_normal_strength(self.normal_strength))

        def draw(self, context):
            l = self.layout
            for p in ("enabled", "p_drive", "extra_roots", "cache_dir", "max_size", "prefer_source", "guess_siblings",
                      "auto", "auto_safe", "auto_preview", "use_alpha", "use_ao", "flip_green", "normal_strength"):
                l.prop(self, p)

    # ---------------------------------------------------------- operators
    class ARMATEX_OT_apply(bpy.types.Operator):
        bl_idname = "armatex.apply"
        bl_label = "Load Arma Textures"
        bl_description = "Build shader nodes from P3D texture / rvmat paths (PAA decoded automatically)"
        bl_options = {"REGISTER", "UNDO"}
        scope: EnumProperty(items=[("SELECTED", "Selected", ""), ("ALL", "All", "")], default="SELECTED")

        def execute(self, context):
            objs = context.selected_objects if self.scope == "SELECTED" else context.scene.objects
            pr = prefs()
            if pr and not pr.enabled:
                pr.enabled = True
            ok, fail = process_materials(mats_of(objs), self.report, force=True)
            if ok and _p("auto_preview", True):
                show_material_preview(context)
            self.report({"INFO"}, "Arma textures: %d material(s) built, %d with problems" % (ok, fail))
            return {"FINISHED"}

    class ARMATEX_OT_clear_cache(bpy.types.Operator):
        bl_idname = "armatex.clear_cache"
        bl_label = "Clear PAA cache"

        def execute(self, context):
            d = cache_dir(); n = 0
            for f in os.listdir(d):
                if f.endswith(".png"):
                    try:
                        os.remove(os.path.join(d, f)); n += 1
                    except OSError:
                        pass
            self.report({"INFO"}, "removed %d cached file(s)" % n)
            return {"FINISHED"}

    class ARMATEX_OT_import_paa(bpy.types.Operator, ImportHelper):
        bl_idname = "armatex.import_paa"
        bl_label = "Open PAA"
        bl_description = "Open a .paa/.pac as a Blender image (view in Image Editor)"
        filename_ext = ".paa"
        filter_glob: StringProperty(default="*.paa;*.pac", options={"HIDDEN"})
        files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)
        directory: StringProperty(subtype="DIR_PATH")

        def execute(self, context):
            names = [f.name for f in self.files] or [os.path.basename(self.filepath)]
            last = None
            for n in names:
                p = os.path.join(self.directory or os.path.dirname(self.filepath), n)
                try:
                    last = load_image(p, texture_role(p) in ("normal", "smdi", "ao", "mask"))
                except Exception as e:  # noqa
                    self.report({"ERROR"}, "%s: %s" % (n, e))
            if last:
                for area in context.screen.areas:
                    if area.type == "IMAGE_EDITOR":
                        area.spaces.active.image = last
                        break
            return {"FINISHED"}

    class ARMATEX_PT_panel(bpy.types.Panel):
        """Popover opened from the 3D viewport header button."""
        bl_label = "Arma Textures"
        bl_space_type = "VIEW_3D"
        bl_region_type = "HEADER"
        bl_ui_units_x = 16

        def draw(self, context):
            l = self.layout
            pr = prefs()
            if pr:
                l.prop(pr, "enabled", text="Arma textures ON" if pr.enabled else "Arma textures OFF",
                       toggle=True, icon="HIDE_OFF" if pr.enabled else "HIDE_ON")
            col = l.column(align=True)
            col.operator("armatex.apply", text="Load for selected", icon="MATERIAL").scope = "SELECTED"
            col.operator("armatex.apply", text="Load for all", icon="SCENE_DATA").scope = "ALL"
            if pr:
                l.prop(pr, "p_drive", text="P:")
                row = l.row(align=True)
                row.prop(pr, "auto", text="Auto")
                sub = row.row(align=True); sub.active = pr.auto
                sub.prop(pr, "auto_safe", text="Safe")
                l.prop(pr, "max_size")
                row = l.row(align=True)
                row.prop(pr, "flip_green", text="Flip green", toggle=True)
                row.prop(pr, "use_ao", text="_as → color", toggle=True)
                row.prop(pr, "use_alpha", text="_ca alpha", toggle=True)
                l.prop(pr, "normal_strength")
            l.operator("armatex.clear_cache", icon="TRASH")
            ob = context.active_object
            mat = ob.active_material if ob else None
            if mat:
                box = l.box()
                tex, rvm = material_arma_refs(mat)
                box.label(text=mat.name, icon="MATERIAL")
                box.label(text="tex: " + (tex or "-"))
                box.label(text="rvmat: " + (rvm or "-"))
                for part in str(mat.get("arma_tex_resolved", "")).split(";"):
                    if part:
                        box.label(text=part, icon="CHECKMARK")

    def header_button(self, context):
        pr = prefs()
        row = self.layout.row(align=True)
        if pr:
            row.prop(pr, "enabled", text="", toggle=True, icon="HIDE_OFF" if pr.enabled else "HIDE_ON")
        row.popover(panel="ARMATEX_PT_panel", text="Arma Tex", icon="TEXTURE")

    def menu_import(self, context):
        self.layout.operator(ARMATEX_OT_import_paa.bl_idname, text="Arma PAA (.paa, .pac)")

    # ------------------------------------------------------- auto handling
    _known = {"force": False}

    SAFE_NODES = {"ShaderNodeBsdfPrincipled", "ShaderNodeOutputMaterial", "ShaderNodeTexImage"}

    def is_untouched(mat):
        """True if the material has no hand-made shading (only default/importer nodes)."""
        nt = mat.node_tree
        if nt is None or (hasattr(mat, "use_nodes") and not mat.use_nodes):
            return True
        for n in nt.nodes:
            if n.bl_idname not in SAFE_NODES:
                return False
            if n.bl_idname == "ShaderNodeTexImage" and n.image is not None and n.image.has_data:
                return False          # a real, loaded texture -> someone set this up
        return True

    def _auto_tick():
        try:
            if not _p("auto", True) or not _p("enabled", True):
                return 1.0
            safe = _p("auto_safe", True)
            todo = []
            for m in bpy.data.materials:
                if m.library is not None:
                    continue
                st = m.get("arma_tex_state")
                if st is None or (st == "kept" and not safe):
                    todo.append(m)
            if not todo:
                return 1.0
            if safe:
                for m in [m for m in todo if not is_untouched(m)]:
                    m["arma_tex_state"] = "kept"
                    todo.remove(m)
            if todo:
                ok, _ = process_materials(todo, None, force=True)
                if ok:
                    if _p("auto_preview", True) and bpy.context.screen:
                        show_material_preview(bpy.context)
                    try:
                        bpy.ops.ed.undo_push(message="Arma textures (auto)")
                    except Exception:  # noqa
                        pass
        except Exception as e:  # noqa
            print("[ArmaTex] auto:", e)
        return 1.0

    @bpy.app.handlers.persistent
    def _on_load(_):
        _known["force"] = True

    classes = (ARMATEX_Prefs, ARMATEX_OT_apply, ARMATEX_OT_clear_cache, ARMATEX_OT_import_paa, ARMATEX_PT_panel)

    def register():
        for c in classes:
            bpy.utils.register_class(c)
        bpy.types.TOPBAR_MT_file_import.append(menu_import)
        bpy.types.VIEW3D_HT_header.append(header_button)
        bpy.app.handlers.load_post.append(_on_load)
        if not bpy.app.timers.is_registered(_auto_tick):
            bpy.app.timers.register(_auto_tick, first_interval=2.0, persistent=True)

    def unregister():
        if bpy.app.timers.is_registered(_auto_tick):
            bpy.app.timers.unregister(_auto_tick)
        if _on_load in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.remove(_on_load)
        bpy.types.TOPBAR_MT_file_import.remove(menu_import)
        bpy.types.VIEW3D_HT_header.remove(header_button)
        for c in reversed(classes):
            bpy.utils.unregister_class(c)
