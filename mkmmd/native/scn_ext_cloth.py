"""Group 7's extension, native twin (mkmmd/blender/scn_ext_cloth.py is Blender's; the contracts are there). `skin_walk`
answers with one native `sample` and numpy. The Blender-only functions (Blender's cloth simulation and the garment
modelling around it) refuse by name (NotModelled), so a build with a `[cloth.<cast>]` table falls back to Blender's
backend: the cloth stage's scene is not only the simulation's frames (which a self-contained job could make in one
Blender) but the model's garment faces moved to objects of their own (`separate`: edit-mode surgery on the cast
model's meshes) and BOUND to the cloth by Surface Deform (`bind`: Blender's binding data, evaluated by Blender's
modifier on every frame, which neither the native model nor the bake's evaluator holds), and trims parented to the
cloth's triangles (`ride`: VERTEX_3 parents with a parent inverse from an evaluation)."""
import numpy as np

from .model_rna import NotModelled

REFUSED = ("the cloth stage needs Blender: its garment is bound to the cloth by Surface Deform (Blender's binding, "
           "evaluated by Blender's modifier) and its simulation is Blender's cloth (docs/native_build.md: What stays "
           "in Blender)")


def _refuse(name):
    def fn(sc, *args, **kw):
        raise NotModelled(f"sc.ext('cloth').{name}", REFUSED)
    fn.__name__ = name
    return fn


skinned_mesh, plain_mesh, open_shape, group, version, simulate, separate, ride, bind = (
    _refuse(n) for n in ("skinned_mesh", "plain_mesh", "open_shape", "group", "version", "simulate", "separate",
                         "ride", "bind"))


def skin_walk(sc, req, frames, skins):
    """Blender's twin: one walk reading `req` (and each skin's armature world matrix) and, for each skin (armature
    object, points (n, 3) in its rest space, bone names, weights (n, len bones)), where the armature takes the points
    on every frame: the evaluator's skinning of a helper mesh of those points (`rig.Scene.skin_points`: Blender's
    Armature modifier on vertex groups), float32 in the armature's space, then to the world with the armature's matrix
    as Blender's stage does it (numpy's own matmul loop: `scene_shapes.mm`). Returns (the Sample, [(F, n, 3) float64
    world points])."""
    from ..blender.scene_shapes import mm
    for arm, *_ in skins:
        req.world(arm)
    got = sc.sample(req, frames, then="last")
    rs = sc.sync.scene()
    fr = np.asarray(frames, np.float64)
    out = []
    for arm, points, bones, weights in skins:
        V = rs.skin_points(arm.name, np.asarray(points, np.float32), list(bones), np.asarray(weights, np.float32), fr)
        M = got.matrix_world(arm).astype(np.float64)                 # the probe's: the armature's, no parent inverse
        out.append(mm(V.astype(np.float64), M[:, :3, :3].transpose(0, 2, 1)) + M[:, None, :3, 3])
    return got, out
