"""thread on the GPU (mkr-post fx/thread.rs): what mkmmd.thread.draw lays, as mkmmd.thread.lays works it out (the
thread's points from its tie where the sheet lays the sticker, its shadow's and its own box and the cv2.polylines call
mkmmd.thread.coverage makes there, their colours, alpha and blur) and the strength; mkr-post draws the polylines as
OpenCV draws them, shrinks them by area, blurs and lays them."""
from .. import thread as THF
from .numbers import f32, f32s

CAPS, CAP_END = 3, 2        # cv2.polylines' round caps (fx/lines.rs Segment): the first segment's both, each after's end
#                            (not FIRST: mkmmd.postgpu.first reads a kind's FIRST as "drawn first on its frame")


def ops(ffx, fx, frame):
    s, laid = THF.lays(ffx, fx, frame)
    if s <= 0.0:
        return []
    lays = []
    for got, color, alpha, blur in laid:
        if got is None:
            continue
        box, q, thick = got
        q = q.tolist()
        segs = [[*q[i - 1], *q[i], 255, thick, CAPS if i == 1 else CAP_END] for i in range(1, len(q))]
        lays.append({"box": list(box), "segments": segs, "blur": blur if blur > 0.3 else 0.0, "color": f32s(color),
                     "alpha": f32(alpha)})
    return [{"op": "thread", "lays": lays, "strength": s}]
