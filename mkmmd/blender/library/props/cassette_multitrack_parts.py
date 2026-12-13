"""Meshes of the cassette multitrack (`card = "library:cassette_multitrack"`; the layout and the motion are
mkmmd.core.cassette_multitrack): numpy only, no bpy. A helper module: it registers no builder. Material indices are
mkmmd.core.cassette_multitrack.MI."""
import numpy as np

from ....core import cassette_multitrack as C
from ....core import shell as S

MI = C.MI


def _cyl(x, y, z0, z1, r, mat, sides=20):
    return S.tube(np.array([[x, y, z0], [x, y, z1]]), r, sides=sides, mat=MI[mat])


def body():
    """The box, its deck, feet, the cassette well, the meter's face, the knobs and the faders."""
    w, d, h = C.SIZE
    out = [S.rounded_box((w, d, h - 0.012), (0.0, 0.0, 0.006 + 0.5 * (h - 0.012)), r=0.008, mat=MI["body"]),
           S.rounded_box((w - 0.012, d - 0.012, 0.006), (0.0, 0.0, h - 0.003), r=0.003, mat=MI["deck"])]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            out.append(_cyl(sx * (0.5 * w - 0.03), sy * (0.5 * d - 0.03), 0.0, 0.007, 0.012, "foot", 12))
    out.append(well())
    mx, my = C.METER
    out.append(S.rounded_box((0.07, 0.045, 0.012), (mx, my, h + 0.006), r=0.004, mat=MI["body"]))
    out.append(S.rounded_box((0.06, 0.036, 0.002), (mx, my, h + 0.0125), r=0.002, mat=MI["meter"]))
    for k in range(C.CHANNELS):
        x = -0.11 + 0.055 * k
        out.append(_cyl(x, -0.005, h, h + 0.014, 0.009, "knob"))
        out.append(S.rounded_box((0.006, 0.07, 0.002), (x, -0.07, h + 0.001), r=0.001, mat=MI["slot"]))
    return S.merge(out)


def well():
    """The cassette well's window: a slab on the deck under both spools, its top where they stand (C.SPOOL_Z)."""
    h = C.SIZE[2]
    (ax, ay), (bx, by) = C.SPOOLS
    return S.rounded_box((bx - ax + 0.07, 0.07, C.SPOOL_Z - h), (0.5 * (ax + bx), ay, 0.5 * (h + C.SPOOL_Z)), r=0.004,
                         mat=MI["well"])


def caps(O):
    h = C.SIZE[2]
    return S.merge([S.rounded_box((0.016, 0.01, 0.012), (-0.11 + 0.055 * k, -0.1 + 0.06 * lvl, h + 0.006), r=0.002,
                                  mat=MI["cap"]) for k, lvl in enumerate(O["faders"])])


def spool(left):
    """A spool about its middle (origin): its hub, three spokes that show it turning, the pack of tape on the left."""
    out = []
    if left:
        out.append(_cyl(0.0, 0.0, 0.0, 0.0025, 0.026, "tape", 28))
    out.append(_cyl(0.0, 0.0, 0.0025, 0.0045, 0.011, "spool", 20))
    for k in range(3):
        a = 2.0 * np.pi * k / 3.0
        out.append(S.rounded_box((0.0035, 0.009, 0.0015), (0.0, 0.0, 0.0), r=0.0006, mat=MI["slot"])
                   .rot(rz=np.degrees(a)).moved((0.0062 * np.sin(a), -0.0062 * np.cos(a), 0.0052)))
    return S.merge(out)


def needle_mesh():
    """The needle about its pivot (origin) at the meter's lower middle, pointing up the face (+Y) at rest... turned by
    the builder about Z."""
    return S.merge([S.rounded_box((0.0016, 0.028, 0.0012), (0.0, 0.014, 0.0), r=0.0005, mat=MI["needle"]),
                    _cyl(0.0, 0.0, -0.0006, 0.0012, 0.003, "needle", 10)])


def light(on):
    return _cyl(0.0, 0.0, 0.0, 0.006, 0.006, "light" if on else "light_off", 16)
