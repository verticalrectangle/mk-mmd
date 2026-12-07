"""cutout on the GPU (mkr-post fx/vsticker.rs): mkmmd.gpufx.videosticker works it out."""
from .videosticker import cpu_frames  # noqa: F401  (mkmmd.postgpu.cpu_alone)
from .videosticker import cutout as ops  # noqa: F401
