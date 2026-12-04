"""pmxprop: an MMD accessory or prop model (PMX / PMD) as a prop (docs/design.md: PMX props).

The model is imported with mmd_tools (scale 0.08, rigid bodies included), measured, and turned into a plain prop under
the prop's root: static when the model has no moving parts (the armature, rigid body and joint objects and the mmd root
are removed, the meshes keep their own materials and shape keys), otherwise with its armature kept (named
`<prop>_arm`, parented to the root) so the project can pose the parts. The origin is moved to the bottom centre of the
bounds (`origin = "floor_center"`; `"center"` and `"keep"` also work), `scale` resizes the model first. The card comes
from mkmmd.core.propcard: size and bounds, a `look` point at the centre, a `rest` plane `top` when the top is flat,
colliders from the model's static rigid bodies (spheres and capsules ride on the prop root, boxes become hidden box
objects `<prop>_col<i>`) or one box over the bounds. The project's `card_extra` is merged over it by the props stage.

The making is Blender's (mmd_tools): mkmmd.blender.scn_ext_parts.pmx_prop, inside the prop's part (props.py); this
module holds what the props stage reads of a PMX reference."""
import os

from . import BuildError
EXTENSIONS = (".pmx", ".pmd")
KEYS = {"scale", "origin"}                     # [[prop]] keys of a PMX prop (besides name, card, at, yaw, parent, place...)


def resolve_path(ctx, ref):
    """The model file of a `pmx:PATH` reference (relative paths and ~ as everywhere in the project)."""
    path = ctx.path(ref)
    if os.path.isdir(path):
        found = sorted(f for f in os.listdir(path) if f.lower().endswith(EXTENSIONS))
        if len(found) != 1:
            raise BuildError(f"pmx prop {ref!r}: a folder needs exactly one {'/'.join(EXTENSIONS)} file, "
                             f"found {found or 'none'}")
        path = os.path.join(path, found[0])
    if not os.path.isfile(path) or not path.lower().endswith(EXTENSIONS):
        raise BuildError(f"pmx prop {ref!r}: {path} is not a {'/'.join(EXTENSIONS)} file")
    return path
