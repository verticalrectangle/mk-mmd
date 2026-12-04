"""The sim stage's extension (Blender's backend; `sc.ext("sim")`): numbers made from what the stage sampled, by the
stage's own numpy (`mkmmd.blender.build.sim`). The native twin `mkmmd/native/scn_ext_sim.py` makes the same numbers in
one call of mkr-rig on all cores."""


def world_frames(sc, mats, world, pick, cols, pos, rot):
    """Sampled matrices as the sim stage's sources (`sim.world_frames`): of `mats` (F, B, 4, 4) the matrices `pick`,
    each after `world` (F, 4, 4, the armature's world matrix; None: as they are), the translation into `pos[:, cols]`
    and the unscaled 3x3 part into `rot[:, cols]`, in place."""
    from .build import sim as SIM
    SIM.world_frames(mats, world, pick, cols, pos, rot)


def quats(sc, rot, cols):
    """The quaternions of the columns `cols` of `rot` (F, U, 3, 3), sign-continuous along the frames (`sim._quats`):
    (k, F, 4)."""
    import numpy as np
    from .build import sim as SIM
    return np.moveaxis(SIM._quats(rot[:, list(cols)]), 1, 0)


def far(sc, pos, rot, cols, points, rad, mid, span, at, reach, cut, sure_cut):
    """The collider items a sim pass's chains never reach (`sim.far_items`): (n,) bool."""
    from .build import sim as SIM
    return SIM.far_items(pos, rot, cols, points, rad, mid, span, at, reach, cut, sure_cut)
