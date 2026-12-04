"""The build's stage package imports without Blender (docs/native_build.md, "Layer 3"): `mkmmd.blender.build` and every
module ported to the scene interface (mkmmd.scn) import in a Python where `bpy`, `bmesh` and `mathutils` cannot be
imported. A stage not ported yet still imports Blender at its top; the stage loop imports each stage only when it runs
it, so those are listed here as not yet ported (a port moves its module from NOT_YET to PORTED)."""
import os
import subprocess
import sys

import mkmmd

_BUILD = ["blocktype", "breathe", "calltype", "cast", "cloth", "flight", "folds", "form_warn", "ink", "keys",
          "lights", "marionette", "marionette_free", "motion", "moves", "perform", "place", "pmxprop", "pose", "props",
          "reads", "recamera", "relook", "scene", "sets", "shots", "sim", "stepped", "sticks", "strings", "targets",
          "text", "textring", "vehicles", "wear", "wire", "wordtype", "yarn", "bake_native"]
PORTED = [
    "mkmmd.scn", "mkmmd.scn.xf",
    "mkmmd.blender.runtime", "mkmmd.blender.scene", "mkmmd.blender.keys",
    "mkmmd.blender.build",
] + [f"mkmmd.blender.build.{m}" for m in _BUILD]
NOT_YET = {   # build/ modules that still import Blender: the bake's own (Blender's bake, its lit export, the member
    #           build, the clip search) and the Blender-side tools of the build (stagedump, walkmemo); ribbons not yet
    "bake", "bake_lit", "partial", "clip", "stagedump", "walkmemo", "ribbons", "ribbon_nodes",
}

_PROBE = """
import importlib, sys
class _NoBlender:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("bpy", "bmesh", "mathutils", "addon_utils"):
            raise ImportError(f"no Blender here: {name}")
sys.meta_path.insert(0, _NoBlender())
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {e}")
        sys.exit(1)
"""


def test_every_build_module_is_classified():
    folder = os.path.join(os.path.dirname(mkmmd.__file__), "blender", "build")
    have = {f[:-3] for f in os.listdir(folder) if f.endswith(".py") and f != "__init__.py"}
    ported = {m.rsplit(".", 1)[1] for m in PORTED if m.startswith("mkmmd.blender.build.")}
    assert have - ported - NOT_YET == set(), "build modules in neither PORTED nor NOT_YET"
    assert ported & NOT_YET == set()


def test_ported_modules_import_without_blender():
    root = os.path.dirname(os.path.dirname(mkmmd.__file__))
    env = dict(os.environ, PYTHONPATH=root)
    r = subprocess.run([sys.executable, "-c", _PROBE, *PORTED], capture_output=True, text=True, env=env, cwd=root)
    assert r.returncode == 0, f"imports Blender (the first that fails): {r.stdout.strip() or r.stderr.strip()}"
