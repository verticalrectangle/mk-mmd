"""mk post's encoder command (mkmmd.cli.post.encode): VAAPI is given whole macroblocks, the padding filled with the
picture's own edge, and the stream cropped back, on the clip and on each excerpt; a size of whole macroblocks, and
x264, are left alone."""
import subprocess

import pytest

from mkmmd.cli import post as PO


def _cmd(monkeypatch, size, encoder, tmp_path):
    seen = {}
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.setdefault("cmd", cmd))
    monkeypatch.setattr(PO.CFG, "load", lambda: {"vaapi_device": "/dev/dri/renderD128"})
    ex = [{"out": tmp_path / "ex.mp4", "first": 10, "frames": 20, "loop": False}]
    PO.encode(None, size, 60, tmp_path / "clip.mp4", encoder=encoder, excerpts=ex)
    return " ".join(map(str, seen["cmd"]))


def test_vaapi_pads_to_macroblocks_with_the_edge_and_crops_back_on_every_output(monkeypatch, tmp_path):
    c = _cmd(monkeypatch, (540, 960), "vaapi", tmp_path)
    assert c.count("pad=544:960,fillborders=right=4:bottom=0:mode=smear,format=nv12") == 2
    assert c.count("h264_metadata=crop_right=4:crop_bottom=0") == 2
    for size, enc in (((1088, 1920), "vaapi"), ((540, 960), "x264")):
        c = _cmd(monkeypatch, size, enc, tmp_path)
        assert "pad=" not in c and "h264_metadata" not in c


def test_vaapi_refuses_an_odd_side(monkeypatch, tmp_path):
    with pytest.raises(PO.UsageError):
        _cmd(monkeypatch, (541, 960), "vaapi", tmp_path)
