"""The sim stage's extension, native twin (mkmmd/blender/scn_ext_sim.py is Blender's; the contracts are there): each
function one call of mkr-rig on all cores, the same operations in the same order as the stage's numpy (the same
bits)."""
from . import rig


def world_frames(sc, mats, world, pick, cols, pos, rot):
    rig.world_frames(mats, world, pick, cols, pos, rot)


def quats(sc, rot, cols):
    return rig.sim_quats(rot, cols)


def far(sc, pos, rot, cols, points, rad, mid, span, at, reach, cut, sure_cut):
    return rig.sim_far(pos, rot, cols, points, rad, mid, span, at, reach, cut, sure_cut)
