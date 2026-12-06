"""Shared CLI helpers: JSON output, exit codes, project and frame resolution."""
import sys
from pathlib import Path

from .. import post as P
from ..core import breathe as BR
from ..core import frames as FR
from ..core import jsonx
from ..core import palette as PAL
from ..core import transition as TR
from ..project import Project, ProjectError

OK, CHECK_FAILED, USAGE, RUNTIME = 0, 1, 2, 3


class UsageError(Exception):
    pass


def emit(obj, precision=6):
    sys.stdout.write(jsonx.dumps(obj, precision=precision) + "\n")
    sys.stdout.flush()


def add_project_arg(p):
    p.add_argument("--project", metavar="DIR", help="project folder (default: nearest mk.toml above the cwd)")


def get_project(args, required=False):
    try:
        proj = Project.load(args.project) if getattr(args, "project", None) else Project.find()
    except ProjectError as e:
        raise UsageError(str(e))
    if required and proj is None:
        raise UsageError("no mk.toml found here or above (pass --project DIR)")
    return proj


def cut_plan(proj):
    """The project's [[transition]], [[insert]] and [[glitch]] entries checked against its shots
    (mkmmd.core.transition.plan); a UsageError says what is wrong with one that does not fit."""
    look = proj.data.get("look", {})
    try:
        return TR.plan(proj.data, proj.fps, proj.frame0, PAL.get(look.get("palette", "rose-pine-moon"), look.get("slots")))
    except TR.TransitionError as e:
        raise UsageError(str(e))


def cut_breath(proj, plan):
    """The project's `[look] breathe` as mk post and mk look take it (mkmmd.post.Breath: the cut's `plan`, None without
    effects, made with the other palette too), or None when the project does not breathe; a UsageError says what is
    wrong with it, or names the entry that is not the same thing with both palettes."""
    look = proj.data.get("look", {})
    try:
        pals = BR.palettes(look)
        if pals[1] is None:
            return None
        other = None if plan is None else TR.plan(proj.data, proj.fps, proj.frame0, pals[1])
        return P.Breath(BR.spec(look), proj.fps, proj.frame0, pals, plan, other)
    except BR.BreatheError as e:
        raise UsageError(str(e)) from None
    except TR.TransitionError as e:
        raise UsageError(f"[look] breathe: with the other palette: {e}") from None


def scene_path(arg, proj, blender=None):
    """An explicit .blend path, else the project's scene. `blender`: what is about to open it in Blender (a command,
    an option): the project's scene is then refused when its last build is the native one
    (`mkmmd.native.build.last_build`), whose .blend is older than what was built, or not there."""
    if arg:
        return Path(arg).expanduser().resolve()
    if proj and proj.blend:
        if blender:
            from ..native import build as NB
            last = NB.last_build(str(proj.blend))
            if last is not None and last[0] == "native":
                raise UsageError(f"{blender} opens the scene in Blender, which reads a .blend: this scene was built "
                                 f"natively (`mk build --blender` builds the .blend)")
        return proj.blend
    raise UsageError("no scene: pass a .blend or run inside a project whose mk.toml sets [project] blend")


def parse_frames(spec, proj, default=None):
    if spec is None:
        if default is not None:
            return default
        raise UsageError("pass --frames")
    try:
        if proj:
            return FR.parse(spec, proj.fps, proj.frame0, proj.duration)
        return FR.parse(spec)
    except FR.FrameSpecError as e:
        raise UsageError(str(e))
