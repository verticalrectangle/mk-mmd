"""Indented JSON at the C encoder's speed (SpeedKeep's): the compact text, then newlines and indents put in with numpy;
byte for byte `json.dumps(obj, indent=indent, ensure_ascii=False)` (checked on the bench's whole scene.json)."""
import json
import numpy as np


def dumps_indented(obj, indent=1):
    """json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent), byte for byte, as UTF-8 bytes: the C
    encoder's compact text, then the newlines and indents put in with numpy."""
    b = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return reindent(b, indent)


def reindent(b, indent=1):
    a = np.frombuffer(b, np.uint8)
    isq = a == 34
    bp = np.flatnonzero(a == 92)
    if len(bp):                        # a backslash escapes the next byte unless itself escaped (even place in a run)
        first = np.ones(len(bp), bool)
        first[1:] = bp[1:] != bp[:-1] + 1
        k = np.arange(len(bp))
        place = k - np.maximum.accumulate(np.where(first, k, 0))
        isq[bp[place % 2 == 0] + 1] = False
    inside = np.cumsum(isq, dtype=np.uint8) & 1        # odd quotes before: in a string (closing quote: out)
    # structural bytes: those outside strings ({ } [ ] , :)
    cand = np.flatnonzero((a == 123) | (a == 125) | (a == 91) | (a == 93) | (a == 44) | (a == 58))
    s = cand[inside[cand] == 0]
    c = a[s]
    op = (c == 123) | (c == 91)
    cl = (c == 125) | (c == 93)
    d = np.cumsum(op.astype(np.int32) - cl, dtype=np.int32)    # depth after each structural byte
    adj = s[1:] == s[:-1] + 1
    nxt = np.zeros(len(s), bool)
    nxt[:-1] = cl[1:] & adj
    prv = np.zeros(len(s), bool)
    prv[1:] = op[:-1] & adj
    ins_close = cl & ~prv
    nl = (op & ~nxt) | (c == 44) | ins_close
    L = np.where(nl, 1 + d * indent, 0) + (c == 58)
    keep = L > 0
    at = np.where(ins_close, s - 1, s)[keep]           # the insertion follows byte `at` (one at most after a byte)
    L, nl = L[keep], nl[keep]
    cum = np.cumsum(L)
    total = int(cum[-1]) if len(cum) else 0
    pos = at + 1 + cum - L                             # where each insertion starts in the output
    out = np.empty(len(a) + total, np.uint8)
    ins = np.zeros(len(out) + 1, np.int8)
    ins[pos] = 1                                       # insertions are apart: an input byte at least between
    ins[pos + L] = -1
    ins = np.cumsum(ins[:-1], dtype=np.int8).view(bool)
    out[~ins] = a
    out[ins] = 32
    out[pos[nl]] = 10
    return out.tobytes()


