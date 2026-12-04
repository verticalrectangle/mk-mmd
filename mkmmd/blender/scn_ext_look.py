"""Group 3's extension of Blender's backend (mkmmd/scn: "When a verb is missing"): what the look and camera stages do
that is Blender's own tooling, not a verb of the scene interface. Plain functions taking `sc` first; a stage calls
`ctx.sc.ext("look").fn(ctx.sc, ...)`."""
import contextlib

from . import scope as SCOPE


def pointers(sc, struct):
    """The objects a constraint's or modifier's (`struct`) object pointers name, the Armature constraint's targets
    among them (Blender's RNA reflection: mkmmd.blender.scope._pointers). A native twin answers the same from its
    constraint and modifier records: every object they name."""
    return SCOPE._pointers(struct)


def only(sc, objects):
    """A context in which a walk that is not yet a `sample` evaluates `objects` and what they depend on and nothing else
    (mkmmd.blender.scope.only: the camera change's clip search, until clip is ported). Native: a null context."""
    return SCOPE.only(objects) if objects is not None else contextlib.nullcontext()
