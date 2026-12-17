"""Meshes of the desktop computer (`card = "library:desktop_computer"`; the layout and the motion are
mkmmd.core.desktop_computer): numpy only, no bpy. A helper module: it registers no builder. Material indices are
mkmmd.core.desktop_computer.MI. Everything is built in the prop's frame (the monitor and the keyboard already moved by
their own frames, C.monitor_xf and C.keyboard_xf), but the parts that move, which are built about their own origins."""
import math

import numpy as np

from ....core import desktop_computer as C
from ....core import floppy_disk as F
from ....core import shell as S
from . import floppy_disk_parts as FP

MI = C.MI
DISK_MI = {k: MI[v] for k, v in C.DISK_ROLES.items()}


def _front(outline, thick, y, xz, mat, r=0.002, back=0.0, dome=0.0):
    """A rounded plate of `outline` (x, z) standing on the front: its back at y, its face `thick` toward -Y."""
    m = S.rounded_panel(outline, thick, r_edge=min(r, 0.45 * thick), r_back=back, n=2, dome=dome, mat=mat)
    return m.rot(rx=90.0).moved((xz[0], y, xz[1]))


def bowed(P, top=0.0, side=0.0):
    """A closed outline (x, z) whose top edge is crowned up by `top` at its middle and whose sides bow out by `side`
    (sheet metal and moulded plastic are never dead flat), its corners where they were."""
    P = np.array(P, float)
    lo, hi = P.min(0), P.max(0)
    c, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    u, v = (P[:, 0] - c[0]) / half[0], (P[:, 1] - c[1]) / half[1]
    P[:, 1] += top * np.clip(v, 0.0, 1.0) * (1.0 - u * u)
    P[:, 0] += side * u * (1.0 - v * v)
    return P


def _xf(m, xf):
    return m.apply(xf[0], xf[1])


# ------------------------------------------------------------------------------------------------------------ the case
def case():
    """The cover (a long rounded slab), the front panel with its vents, the bay cover, the drive's bezel and slot, the
    lights' bezels, the back's card bracket and telephone socket, four feet."""
    w, d, h = C.CASE
    out = []
    body_h = h - C.FEET
    mid = (0.0, C.FEET + body_h / 2)
    out.append(_front(bowed(S.rrect(w, body_h, 0.009, 4), 0.0035, 0.0015), d - 0.002, C.BACK, mid, MI["case"], r=0.006,
                      back=0.004))
    fy = C.FRONT + 0.006                                                    # the front panel's back
    out.append(_front(bowed(S.rrect(w - 0.002, body_h - 0.002, 0.008, 4), 0.003, 0.0012), 0.006, fy + 0.0005, mid,
                      MI["panel"], r=0.003, dome=0.0015))
    x0, x1, z0, z1, n = C.VENTS
    for k in range(n):                                                      # the grille: slots pressed into the panel
        z = z0 + (z1 - z0) * (k + 0.5) / n
        out.append(_front(S.stadium(x1 - x0, C.VENT_H, 3), 0.0016, C.FRONT + 0.0008, ((x0 + x1) / 2, z), MI["vent"],
                          r=0.0006))
    bx, bz, bw, bh = C.BAY
    out.append(_front(S.rrect(bw, bh, 0.003, 3), 0.002, C.FRONT + 0.0008, (bx, bz), MI["trim"], r=0.001, dome=0.0006))
    dx, dz, dw, dh = C.DRIVE
    out.append(_front(S.rrect(dw, dh, 0.003, 3), 0.002, C.FRONT + 0.0008, (dx, dz), MI["trim"], r=0.001))
    sx, sz, sw, sh = C.SLOT
    out.append(_front(S.stadium(sw, sh, 3), 0.0015, C.FRONT - 0.0004, (sx, sz), MI["slot"], r=0.0004))
    for (lx, lz) in (C.POWER_LIGHT, C.DRIVE_LIGHT):
        out.append(_front(S.rrect(0.009, 0.0055, 0.0015, 2), 0.0012, C.FRONT + 0.0004, (lx, lz), MI["trim"],
                          r=0.0004))
    px, pz = C.POWER                                                        # the power button's surround
    out.append(_front(S.rrect(C.POWER_SIZE + 0.006, C.POWER_SIZE + 0.006, 0.005, 3), 0.0012, C.FRONT + 0.0004,
                      (px, pz), MI["trim"], r=0.0004))
    ex, ez, ew, eh = C.EJECT
    out.append(_front(S.rrect(ew + 0.003, eh + 0.003, 0.002, 2), 0.0008, C.FRONT + 0.0003, (ex, ez), MI["slot"],
                      r=0.0003))
    back = S.rounded_panel(S.rrect(0.022, 0.1, 0.002, 2), 0.002, r_edge=0.0008, n=2, mat=MI["trim"])
    qx, qz = C.PHONE
    out.append(back.rot(rx=-90.0).moved((qx, C.BACK - 0.0005, 0.065)))         # the modem card's bracket
    sock = S.rounded_frame(S.rrect(0.014, 0.012, 0.0015, 2), S.rrect(0.0095, 0.007, 0.001, 2), 0.006, r_out=0.0008,
                           r_in=0.0005, n=2, floor=0.005, mat=MI["slot"])
    out.append(sock.rot(rx=-90.0).moved((qx, C.BACK + 0.001, qz)))
    inlet = S.rounded_frame(S.rrect(0.03, 0.022, 0.003, 2), S.rrect(0.022, 0.014, 0.002, 2), 0.004, r_out=0.001,
                            r_in=0.0008, n=2, floor=0.003, mat=MI["slot"])
    out.append(inlet.rot(rx=-90.0).moved((0.15, C.BACK, 0.08)))
    for k in range(5):                                                      # the fan's grille at the back
        out.append(S.rounded_panel(S.stadium(0.07, 0.003, 3), 0.001, r_edge=0.0004, n=1, mat=MI["vent"])
                   .rot(rx=-90.0).moved((0.07, C.BACK + 0.0003, 0.04 + 0.012 * k)))
    for sx_ in (-1.0, 1.0):
        for sy_ in (-1.0, 1.0):
            prof = [(0.0, 0.0), (0.009, 0.0), (0.0105, 0.0015), (0.0105, C.FEET + 0.002), (0.0, C.FEET + 0.002)]
            out.append(S.lathe(prof, seg=16, mat=MI["foot"]).moved((sx_ * (w / 2 - 0.04), sy_ * (d / 2 - 0.04), 0.0)))
    return S.merge(out)


def power_button():
    """The power button about the middle of its face's back (it moves along +y to go in)."""
    return _front(S.rrect(C.POWER_SIZE, C.POWER_SIZE, 0.004, 3), 0.004, 0.0, (0.0, 0.0), MI["trim"], r=0.0015,
                  dome=0.0008)


def eject_button():
    ex, ez, ew, eh = C.EJECT
    return _front(S.stadium(ew, eh, 3), 0.0025, 0.0, (0.0, 0.0), MI["trim"], r=0.0008)


def light(w, h, role):
    return _front(S.rrect(w, h, min(w, h) * 0.45, 2), 0.0012, 0.0, (0.0, 0.0), MI[role], r=0.0004, dome=0.0003)


# --------------------------------------------------------------------------------------------------------- the monitor
def _ring(w, h, r, y, zc, n=4):
    """A rounded-rectangle section at y round (0, zc), counter-clockwise seen from +y, as points (m, 3)."""
    P = S.rrect(w, h, r, n)
    return np.column_stack([-P[:, 0], np.full(len(P), y), P[:, 1] + zc])


def monitor(O):
    """The bezel (a moulded frame with a rolled lip round the glass), the tube's housing tapering back, vents on its top,
    the chin's button, the swivel neck and the foot, in the prop's frame (tilted and swivelled)."""
    bw, bh, by, bz = C.BEZEL
    zc = bz + bh / 2
    out = []
    inner = S.rrect(C.SCREEN[0] + 0.012, C.SCREEN[1] + 0.012, 0.014, 5) + [0.0, C.SCREEN_Z - zc]
    frame = S.rounded_frame(S.rrect(bw, bh, 0.022, 5), inner, 0.032, r_out=0.008, r_in=0.005, n=3, mat=MI["bezel"],
                            draft=0.004)
    out.append(frame.rot(rx=90.0).moved((0.0, by + 0.032, zc)))
    hw, hh, hy = C.HOOD                                                     # the housing: sections skinned back
    ys = np.array([by + 0.03, by + 0.08, by + 0.16, by + 0.25, hy - 0.035, hy - 0.008, hy])
    u = (ys - ys[0]) / (ys[-1] - ys[0])
    ww = bw - 0.012 - (bw - 0.012 - hw) * u ** 1.6
    hh_ = bh - 0.012 - (bh - 0.012 - hh) * u ** 1.6
    zz = zc - 0.012 * u
    ww[-2:] -= [0.012, 0.04]
    hh_[-2:] -= [0.012, 0.04]
    rings = np.stack([_ring(a, b, 0.03 + 0.02 * t, y, z) for a, b, t, y, z in zip(ww, hh_, u, ys, zz)])
    out.append(S.cage(rings, closed=True, caps=(None, "fan"), cap_axes=(None, (0, 1, 0)), mat=MI["case"]))
    for k in range(6):                                                      # vents across the housing's top
        y = by + 0.17 + 0.022 * k
        t = (y - ys[0]) / (ys[-1] - ys[0])
        top = float(np.interp(y, ys, zz + hh_ / 2))
        wv = float(np.interp(y, ys, ww)) * 0.55
        out.append(S.rounded_panel(S.stadium(wv, 0.0025, 3), 0.0012, r_edge=0.0005, n=1, mat=MI["vent"])
                   .moved((0.0, y, top - 0.0008 - 0.002 * t)))
    mx, mz = C.MON_BUTTON
    out.append(_front(S.rrect(0.012, 0.007, 0.0025, 2), 0.002, by, (mx, mz), MI["trim"], r=0.0007))
    lx, lz = C.MON_LIGHT
    out.append(_front(S.rrect(0.008, 0.005, 0.0018, 2), 0.0008, by + 0.0002, (lx, lz), MI["trim"], r=0.0003))
    px, py, pz = C.PIVOT                                                    # the swivel neck under the housing
    neck = S.lathe([(0.0, pz - 0.012), (0.05, pz - 0.012), (0.056, pz - 0.006), (0.045, bz + 0.008), (0.0, bz + 0.008)],
                   seg=40, mat=MI["bezel"])
    out.append(neck.moved((px, py, 0.0)))
    return S.merge([_xf(S.merge(out), C.monitor_xf(O)), foot()])


def foot():
    """The foot's dish on the case's top (it does not tilt; it swivels round but is round)."""
    fx, fy, fr, fh = C.FOOT
    z0 = C.CASE[2]
    prof = [(0.0, z0), (fr - 0.004, z0), (fr, z0 + 0.004), (fr - 0.006, z0 + fh - 0.006), (fr - 0.018, z0 + fh),
            (0.0, z0 + fh)]
    return S.lathe(prof, seg=56, mat=MI["bezel"]).moved((fx, fy, 0.0))


def screen(O, role):
    """The glass face: a patch of a sphere of C.SCREEN_R, its crown at the screen's middle, 6 mm bigger all round than
    what shows (its edges under the bezel's lip), in the prop's frame. One-sided, facing out."""
    gw, gh = C.SCREEN[0] + 0.012, C.SCREEN[1] + 0.012
    nu, nv = 24, 18
    x = np.linspace(-gw / 2, gw / 2, nu + 1)
    z = np.linspace(-gh / 2, gh / 2, nv + 1)
    X, Z = np.meshgrid(x, z, indexing="ij")
    R = C.SCREEN_R
    Y = C.SCREEN_Y + (R - np.sqrt(R * R - X * X - Z * Z))
    V = np.column_stack([X.ravel(), Y.ravel(), Z.ravel() + C.SCREEN_Z])
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    Q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    m = S.Mesh(V, Q, mat=MI[role])
    nq, _ = m.face_vectors()
    if nq[0][1] > 0:
        m = m.flip()
    UV = np.column_stack([(X.ravel() + gw / 2) / gw, (Z.ravel() + gh / 2) / gh])
    m.UV = UV
    return _xf(m, C.monitor_xf(O))


# -------------------------------------------------------------------------------------------------------- the keyboard
def keyboard_body():
    """The keyboard's case: a side profile (thin at the front, rising to the back, the front and back edges rolled)
    pulled across with rounded ends; the key field's floor is its top. Three status lights over the number pad
    (unlit: the props draw none lit)."""
    w, d = C.KBD
    y0, y1 = -d / 2, d / 2
    f = lambda y: float(C.floor_z(y))
    bottom = [(y0, 0.004), (y1, 0.004)]
    top = [(y0, 0.010), (y0 + 0.003, 0.016), (y0 + 0.010, f(y0 + 0.010)), (C.FIELD_Y0, f(C.FIELD_Y0)),
           (y1 - 0.010, f(y1 - 0.010)), (y1 - 0.002, f(y1 - 0.002) - 0.006), (y1, f(y1) - 0.014)]
    out = [S.extrude_profile(bottom, top, -w / 2, w / 2, r0=0.008, r1=0.008, k0=3, k1=3, flush=(False, False),
                             mat=MI["case"], taper=0.004)]
    for sx in (-1.0, 1.0):                                                  # its feet: two rubber pads
        for sy in (-1.0, 1.0):
            out.append(S.rounded_panel(S.ellipse(0.009, 0.006, 16), 0.0045, r_edge=0.001, n=2, mat=MI["foot"])
                       .moved((sx * (w / 2 - 0.04), sy * (d / 2 - 0.025), 0.0)))
    lx = (18.5 + 2.0 - 0.5 * C.FIELD_W) * C.U
    ly = C.KEYS["kp_sub"][1] + 0.034
    for k in (-1, 0, 1):
        x = lx + k * 0.014
        out.append(S.rounded_panel(S.rrect(0.004, 0.0025, 0.0009, 2), 0.0006, r_edge=0.0002, n=1, mat=MI["light_off"])
                   .rot(rx=C.SLOPE).moved((x, ly, f(ly) + 0.0001)))
    return S.merge(out)


def cap(w, h, role):
    """One key cap about the middle of its skirt's bottom, z up its key: a skin of rounded squares narrowing to a
    slightly dished top (a sculpted 1994 cap), w x h its pitch footprint in metres."""
    bw, bh = w - 0.0012, h - 0.0012
    tw, th = bw - 0.0052, bh - 0.0052
    secs = []
    for z, a, b, p in ((0.0, bw, bh, 9.0), (0.55 * C.CAP_H, bw - 0.0022, bh - 0.0022, 8.0),
                       (C.CAP_H - 0.0007, tw, th, 7.0), (C.CAP_H, tw - 0.0012, th - 0.0012, 6.0)):
        P = S.superellipse(a, b, p, 40)
        secs.append(np.column_stack([P, np.full(len(P), z)]))
    m = S.skin(np.stack(secs), caps=(True, True), mat=MI[role])
    if m.volume() < 0:
        m = m.flip()
    return m


def key_mesh(nm):
    """The cap of key `nm` about its own rest point (C.key_rest), turned square to the sloping field."""
    x, y, w, h = C.KEYS[nm]
    role, tile = "keys_dark" if nm in C.DARK else "keys", C.TILES[nm]
    return cap(w, h, f"{role}_{tile}" if tile else role).rot(rx=C.SLOPE)


def keys(O, live=False):
    """Every cap but the live ones (merged, in the prop's frame), or {name: (mesh about its rest point, rest point,
    the key's up)} for the live keys (in the prop's frame: the keyboard's yaw applied)."""
    xf = C.keyboard_xf(O)
    R = np.asarray(xf[0])
    if live:
        out = {}
        for nm in C.LIVE:
            base, up = C.key_rest(nm)
            out[nm] = (_xf(key_mesh(nm), (R, np.zeros(3))), R @ base + xf[1], R @ up)
        return out
    caps = []
    for nm in C.KEYS:
        if nm in C.LIVE:
            continue
        base, _ = C.key_rest(nm)
        caps.append(key_mesh(nm).moved(tuple(base)))
    return _xf(S.merge(caps), xf)


def keyboard(O):
    return _xf(keyboard_body(), C.keyboard_xf(O))


def cable(O):
    """The keyboard's coiled cable: out of the keyboard's back edge, coiled for its first half across the desk, then
    plain along the case's left side to the back."""
    kb = C.keyboard_xf(O)
    d = C.KBD[1]
    start = C._apply(kb, [-0.12, d / 2 + 0.002, 0.012])
    mid = C._apply(kb, [-0.14, d / 2 + 0.03, 0.006])
    w, cd, _ = C.CASE
    ctrl = np.array([start, mid, [-w / 2 - 0.008, C.FRONT - 0.03, 0.006], [-w / 2 - 0.016, C.FRONT + 0.06, 0.006],
                     [-w / 2 - 0.016, 0.1, 0.006], [-w / 2 - 0.012, C.BACK + 0.012, 0.01], [-0.17, C.BACK + 0.01, 0.03],
                     [-0.17, C.BACK - 0.002, 0.03]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1))])
    n = 360
    ss = np.linspace(0.0, s[-1], n)
    base = S.pchip(s, ctrl, ss)
    T = np.gradient(base, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    side = np.cross([0.0, 0.0, 1.0], T)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    upv = np.cross(T, side)
    coil_end = 0.55 * s[-1]
    rc = 0.0042 * np.clip((coil_end - ss) / 0.01, 0.0, 1.0) * np.clip(ss / 0.01, 0.0, 1.0)
    turns = ss / 0.0032                                                     # a turn every 3.2 mm of the coiled run
    a = 2.0 * math.pi * turns
    P = base + rc[:, None] * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * upv)
    P[:, 2] = np.maximum(P[:, 2], 0.0018 + 0.0)
    return S.tube(P, 0.0016, sides=8, mat=MI["cable"])


def drive_disk():
    """The disk the drive takes (`insert`), about its middle, in the prop's axes (its shutter's edge toward +Y)."""
    return FP.whole(DISK_MI, doodle=True)

