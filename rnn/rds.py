"""A small reader for R's .rds files (XDR serialization, versions 2 and 3), enough for lists of numbers, strings and
matrices, so fitted parameters can be read without R. Vectors come back as numpy arrays (or lists of str), lists as
python lists, attributes in a dict under .attrs where present (names are applied to lists as dicts)."""
import gzip
import struct

import numpy as np


class RObj(list):
    pass


def read(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        import bz2
        raw = bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        import lzma
        raw = lzma.decompress(raw)
    assert raw[:2] == b"X\n", "only XDR serialization is read"
    pos = [2]
    refs = []

    def i32():
        v = struct.unpack(">i", raw[pos[0]:pos[0] + 4])[0]
        pos[0] += 4
        return v

    def length():
        n = i32()
        if n == -1:
            hi, lo = i32(), i32()
            n = (hi << 32) + lo
        return n

    version = i32()
    i32(), i32()
    if version == 3:
        n = i32()
        pos[0] += n

    def attrs_to_dict(pl):
        d = {}
        for tag, val in pl or []:
            d[tag] = val
        return d

    def item():
        flags = i32()
        t = flags & 0xFF
        has_attr, has_tag = flags & (1 << 9), flags & (1 << 10)
        if t == 254:
            return None
        if t in (242, 241, 253, 252, 251, 250):
            return None
        if t == 255:
            idx = flags >> 8
            if idx == 0:
                idx = i32()
            return refs[idx - 1]
        if t == 1:
            name = item()
            refs.append(name)
            return name
        if t in (2, 6, 17, 3, 5):        # pairlist-like: (tag, value) pairs
            out = []
            while True:
                at = item() if has_attr else None
                tag = item() if has_tag else None
                car = item()
                out.append((tag, car))
                flags = i32()
                t = flags & 0xFF
                has_attr, has_tag = flags & (1 << 9), flags & (1 << 10)
                if t == 254:
                    break
                if t not in (2, 6, 17, 3, 5):
                    pos[0] -= 4
                    out.append((None, item()))
                    break
            return out
        if t == 4:                        # environment
            env = {}
            refs.append(env)
            i32()
            item(); item(); item(); item()
            return env
        if t == 9:
            n = i32()
            if n == -1:
                return None
            s = raw[pos[0]:pos[0] + n].decode("utf-8", "replace")
            pos[0] += n
            return s
        if t in (10, 13):
            n = length()
            v = np.frombuffer(raw, ">i4", n, pos[0]).astype(float if t == 13 else float)
            pos[0] += 4 * n
            v = np.where(v == -2147483648, np.nan, v)
            out = v
        elif t == 14:
            n = length()
            out = np.frombuffer(raw, ">f8", n, pos[0]).astype(float)
            pos[0] += 8 * n
        elif t == 15:
            n = length()
            out = np.frombuffer(raw, ">f8", 2 * n, pos[0]).astype(float).view(complex)
            pos[0] += 16 * n
        elif t == 16:
            n = length()
            out = [item() for _ in range(n)]
        elif t in (19, 20):
            n = length()
            out = RObj(item() for _ in range(n))
        elif t == 24:
            n = length()
            out = raw[pos[0]:pos[0] + n]
            pos[0] += n
        elif t == 238:                   # ALTREP
            info = item()
            state = item()
            attr = item()
            cls = info[0][1] if info else None
            if cls == "compact_intseq" or cls == "compact_realseq":
                n, start, step = state
                out = start + step * np.arange(int(n))
            elif cls in ("wrap_real", "wrap_integer", "wrap_logical", "wrap_string", "wrap_list"):
                out = state[0][1] if isinstance(state, list) and state and isinstance(state[0], tuple) else state
                out = out[0] if isinstance(out, RObj) else out
            elif cls == "deferred_string":
                out = [str(v) for v in (state[0][1] if isinstance(state, list) else state)]
            else:
                raise ValueError(f"ALTREP class {cls} not handled")
            if attr:
                out = _attach(out, attrs_to_dict(attr))
            return out
        else:
            raise ValueError(f"SEXP type {t} not handled")
        if has_attr:
            out = _attach(out, attrs_to_dict(item()))
        return out

    return item()


def _attach(out, a):
    if isinstance(out, RObj):
        out.attrs = a
        names = a.get("names")
        if names is not None and len(names) == len(out):
            d = dict(zip(names, out))
            return d
        return out
    if isinstance(out, np.ndarray):
        dim = a.get("dim")
        if dim is not None:
            out = out.reshape(tuple(int(v) for v in dim[::-1])).T
        dn = a.get("dimnames")
        res = Arr(out)
        res.attrs = a
        if dn is not None:
            res.dimnames = list(dn)
        names = a.get("names")
        if names is not None:
            res.names = names
        return res
    return out


class Arr(np.ndarray):
    def __new__(cls, a):
        return np.asarray(a).view(cls)
