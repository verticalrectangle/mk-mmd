"""A build's scene.glb, written when the build did not write it (docs/native_build.md: "The Blender backend's bake
through the assembler"). The bake folder holds what mkr and mk render's plan read; scene.glb (every mesh the clip
shows as Blender's glTF exporter writes it, read by the site's scene viewer, `mk export web` and mk render's engine
"mk") is written by `mk build --baker blender` only. `scene_glb(bake_dir)` answers its path, writing it first when it
is missing: Blender opens the saved .blend the bake is beside and exports it as the bake did (op `bake_glb`,
mkmmd/blender/ops_bake.py)."""
import os
from pathlib import Path


class SceneGlbError(RuntimeError):
    """scene.glb is missing and cannot be written."""


def scene_glb(bake_dir):
    """The bake's scene.glb (a Path), written from the saved .blend beside the bake when it is missing."""
    bake_dir = Path(bake_dir)
    glb = bake_dir / "scene.glb"
    if glb.is_file():
        return glb
    if not (bake_dir / "bake.json").is_file():
        raise SceneGlbError(f"no bake at {bake_dir}: `mk build` bakes it")
    blend = bake_dir.with_suffix(".blend")
    if not blend.is_file():
        raise SceneGlbError(f"{glb} is missing and there is no saved .blend at {blend} to export it from (a native "
                            "build saves a scene file, not a .blend: its glb from the parts' glTF pieces is not "
                            "written yet)")
    if blend.stat().st_mtime > (bake_dir / "bake.json").stat().st_mtime:
        raise SceneGlbError(f"{blend} is newer than its bake: `mk build --bake` bakes it again first")
    from . import bridge
    tmp = bake_dir / f"scene.{os.getpid()}.tmp.glb"
    try:
        bridge.run("bake_glb", {"bake": str(bake_dir), "out": str(tmp)}, blend=blend, timeout=3600)
        os.replace(tmp, glb)
    finally:
        tmp.unlink(missing_ok=True)
    return glb
