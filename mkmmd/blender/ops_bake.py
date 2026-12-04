"""Blender ops on a built scene's bake: its scene.glb written when the build did not (mkmmd/scene_glb.py asks)."""
from .runtime import op


@op("bake_glb")
def bake_glb(args):
    """scene.glb of the bake `args["bake"]` into `args["out"]`, from the saved .blend Blender opened (the build's)."""
    from .build import bake_native
    return bake_native.write_glb(args["bake"], args["out"])
