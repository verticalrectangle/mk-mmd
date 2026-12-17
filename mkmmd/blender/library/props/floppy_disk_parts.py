"""Meshes of the floppy disk (`card = "library:floppy_disk"`; the layout, the doodle and the motion are
mkmmd.core.floppy_disk): numpy only, no bpy. A helper module: it registers no builder. The desk computer and the box of
disks build their disks from these too, each with its own material indices (`mi`: {role: index} over
mkmmd.core.floppy_disk.ROLES's names)."""
import numpy as np

from ....core import floppy_disk as F
from ....core import shell as S


def _plate(outline, thick, z, mat, r=0.0001):
    """A thin plate of `outline` from z to z + thick (its rim rolled by r)."""
    return S.rounded_panel(outline, thick, r_edge=r, r_back=min(r, 0.5 * thick), n=1, mat=mat).moved((0.0, 0.0, z))


def _flip(m):
    """The mesh turned over onto the disk's underside (about Y: x and z change sign)."""
    return m.rot(ry=180.0)


def body(mi):
    """The shell (its cut corner, rolled rims), the media under the shutter's window, the hub underneath, the two
    corner windows on both faces."""
    w, L, th = F.SIZE
    out = [S.rounded_panel(F.outline(), th, r_edge=0.0006, r_back=0.0006, n=2, mat=mi["body"]).moved((0, 0, -th / 2))]
    win = S.rrect(F.WINDOW[0], F.WINDOW[1], 0.0015, 3)
    for side in (1.0, -1.0):
        m = _plate(win + [F.MEDIA_X * side, F.WINDOW_Y], 0.00006, th / 2 - 0.00002, mi["media"])
        out.append(m if side > 0 else _flip(m))
        for x, y in F.CORNER_HOLES:
            m = _plate(S.rrect(0.004, 0.004, 0.0006, 2) + [x * side, y], 0.00006, th / 2 - 0.00002, mi["hub"])
            out.append(m if side > 0 else _flip(m))
    hx, hy, hr = F.HUB
    hub = S.rounded_panel(S.ellipse(hr, hr, 32), 0.0004, r_edge=0.0002, n=2, mat=mi["hub"])
    out.append(_flip(hub.moved((-hx, hy, th / 2 - 0.0001))))
    return S.merge(out)


def shutter(mi):
    """The metal shutter at rest (shut): two plates over the faces with the head's window through each, joined over
    the leading edge. It slides toward -x by F.SHUTTER_OPEN to open."""
    w, L, th = F.SIZE
    sx, sw, sl = F.SHUTTER
    outer = S.rrect(sw, sl, 0.001, 3) + [sx, L / 2 - sl / 2]
    inner = S.rrect(F.WINDOW[0], F.WINDOW[1], 0.0015, 3) + [sx, F.WINDOW_Y]
    plate = S.rounded_frame(outer, inner, 0.0003, r_out=0.0001, r_in=0.0001, n=1, mat=mi["metal"])
    edge = S.rounded_box((sw, 0.0004, th + 0.0006), (sx, L / 2 + 0.0002, 0.0), r=0.00015, mat=mi["metal"])
    top = plate.moved((0.0, 0.0, th / 2))
    bottom = plate.rot(ry=180.0).moved((2.0 * sx, 0.0, -th / 2))
    return S.merge([top, bottom, edge])


def label(mi, doodle=True):
    """The label on the top face's trailing half, and the doodle drawn on it in pen."""
    w, L, th = F.SIZE
    lx, ly, lw, ll = F.LABEL
    out = [_plate(S.rrect(lw, ll, 0.002, 3) + [lx, ly], 0.00012, th / 2 - 0.00002, mi["label"], r=0.00005)]
    if doodle:
        z = th / 2 + 0.0001 + 0.00002
        for pts, closed in F.doodle():
            P = np.column_stack([pts[:, 0] + lx, pts[:, 1] + ly, np.full(len(pts), z)])
            out.append(S.ribbon(P, F.PEN, (0.0, 0.0, 1.0), thick=0.00004, mat=mi["ink"], closed=closed))
    return S.merge(out)


def whole(mi, doodle=True, open_by=0.0):
    """The disk in one mesh (the row in the box, the drive's), its shutter slid `open_by` (0 .. 1)."""
    return S.merge([body(mi), shutter(mi).moved((-F.SHUTTER_OPEN * open_by, 0.0, 0.0)), label(mi, doodle)])
