"""The native build's scene: plain data in this process, by Blender's names, computing with `mkr-rig`
(docs/native_build.md, "Layer 3"). `Scene.read(dir)` / `scene.write(dir)`: the scene file's model (model.py)."""

from .model import Foreign, Scene
from .model_rna import Computed, ModelError, NotInScene, NotModelled

__all__ = ["Scene", "Foreign", "ModelError", "Computed", "NotModelled", "NotInScene"]
