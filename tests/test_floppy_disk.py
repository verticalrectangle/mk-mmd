"""The floppy disk and its box, bpy-free: the shutter's window comes over the media only when open, the doodle stays on
the label, and every disk in the box stands inside its walls and under its lid, the named one where its anchor says."""
import numpy as np
import pytest

from mkmmd.blender.library.props import floppy_disk_parts as FP
from mkmmd.core import floppy_disk as F


def test_the_shutter_opens_over_the_media_on_its_step_and_the_doodle_stays_on_the_label():
    O = F.options({"shutter": [[1.03, 1.5]], "step": 12})
    t = np.array([0.99, 1.0, 1.4, 1.5, 2.0])
    assert list(F.opened(O, t)) == [0.0, 1.0, 1.0, 0.0, 0.0]
    sx = F.SHUTTER[0]
    assert abs(sx - F.MEDIA_X) > F.WINDOW[0]                            # shut: the window is off the media
    assert sx - F.SHUTTER_OPEN == pytest.approx(F.MEDIA_X)               # open: over it
    lx, ly, lw, ll = F.LABEL
    for pts, _ in F.doodle():
        assert np.all(np.abs(pts[:, 0]) < lw / 2 - 0.003) and np.all(np.abs(pts[:, 1]) < ll / 2 - 0.003)
    m = FP.whole(F.MI)
    w, L, th = F.SIZE
    assert m.V[:, 0].min() >= -w / 2 - 1e-6 and m.V[:, 1].max() <= L / 2 + 0.001 and np.abs(m.V[:, 2]).max() < th
    for bad in ({"shutter": [[2.0, 1.0]]}, {"doodle": "yes"}, {"spin": True}):
        with pytest.raises(F.DiskError):
            F.options(bad)


def test_every_disk_stands_inside_the_box_and_the_named_one_where_its_anchor_says():
    O = F.box_options({"count": 24, "pick": 9, "rise": [[1.0, 0.0], [1.1, 0.05]], "lid": [[0.5, 0.0], [0.6, 1.0]]})
    L, W, H = F.BOX
    disk = FP.whole(F.MI, doodle=False)
    for i in range(O["count"]):
        R, t = F.disk_at(i, O["count"])
        V = disk.V @ R.T + t
        assert np.all(np.abs(V[:, 0]) < L / 2 - F.BOX_WALL) and np.all(np.abs(V[:, 1]) < W / 2 - F.BOX_WALL)
        assert V[:, 2].min() > F.BOX_WALL - 0.001 and V[:, 2].max() < H
    for i in range(O["count"] - 1):                                     # neighbours in a row never cross
        Ra, ta = F.disk_at(i, O["count"])
        Rb, tb = F.disk_at(i + 1, O["count"])
        if ta[0] == tb[0]:
            gap = (tb - ta) @ (Ra @ np.array([0.0, 0.0, -1.0]))
            assert gap > F.SIZE[2] + 0.002
    R, t = F.disk_at(9, 24)
    top = (disk.V @ R.T + t)[:, 2].max()
    assert F.box_anchors(O)["pick"][0][2] == pytest.approx(top, abs=0.002)
    assert list(F.risen(O, [11 / 12, 1.0, 13 / 12, 2.0])) == pytest.approx([0.0, 0.0, 0.05, 0.05])   # at step starts
    assert list(F.lid_up(O, [0.5, 7 / 12])) == [0.0, 1.0]
    for bad in ({"count": 40}, {"pick": 30}, {"lid": [[1.0, 2.0]]}, {"rise": [[2.0, 0.0], [1.0, 0.1]]}):
        with pytest.raises(F.BoxError):
            F.box_options(bad)
