"""Whether two moments of footage show the same view, so that a cut never lands where the camera
simply carried on.

Two bits of one straight flight, a few seconds apart, put one after the other, don't look like two
shots: they look like the video skipped ahead (a "jump cut"), and a dissolve between them only
draws attention to it. A drone clip of one long, slow move was once cut into three such bits. So
two moments count as the same view when the camera carried on between them, and Reelcut never
puts two of those next to each other: a clip gives a second shot only when it shows something
new, and shots don't grow towards each other until they meet (see edit.py).

What "carried on" means:
  - Moments under SOON seconds apart always show the same view.
  - With a DJI drone's own record of every frame (camera.py), the camera has to have turned by
    TURN degrees or tilted by TILT, or the drone flown MOVE metres on, for the view to be new. In
    the clip that started this, the skips were 5 s apart with the camera turned 4 degrees and the
    drone 15 m further on; the cuts that looked right had turned 76 degrees, or flown 360-420 m.
  - Without such a record, moments APART seconds apart count as different. And with a camera that
    isn't a drone, a new clip is a new shot: someone stopped filming and started again on purpose.
  - Moments more than FAR apart are never "carried on": if they show the same thing, that is a
    repeat, which the AI judges (picker.py).
Clips filmed one after the other count too: a drone that stopped recording and started again a
few seconds later, still flying the same way, carried on just the same. Clips from two different
cameras (or two filmed at the same time, which one camera can't do) never do.
"""
from __future__ import annotations

import math

from .media import Clip

SOON = 10.0       # seconds: closer than this is always the same view
APART = 30.0      # seconds: without the camera's record, this far apart counts as different
FAR = 120.0       # seconds: further apart than this is never "carried on"
TURN = 30.0       # degrees the camera turned...
TILT = 15.0       # ...or tilted...
MOVE = 250.0      # ...or metres the drone flew on, for a new view
EARTH = 6371000.0


def real_time(clip: Clip, t: float) -> float:
    """When a moment was filmed, in seconds (comparable between clips)."""
    return clip.recorded.timestamp() + t


def _overlap(a: Clip, b: Clip) -> bool:
    """Whether two clips were being filmed at the same time (so by two cameras)."""
    a0, b0 = real_time(a, 0), real_time(b, 0)
    return a0 < b0 + b.duration and b0 < a0 + a.duration


class Views:
    """The same-view test, with the camera records known so far (by clip key; None = no record)."""

    def __init__(self, cameras: dict | None = None):
        self.cameras = cameras if cameras is not None else {}

    def same(self, a: Clip, ta: float, b: Clip, tb: float) -> bool:
        """Whether the picture at `ta` seconds into clip `a` and at `tb` into `b` show the same view
        (the camera carried on from one to the other)."""
        if a is not b and (a.camera != b.camera or _overlap(a, b)):
            return False
        gap = abs(real_time(b, tb) - real_time(a, ta))
        if gap < SOON:
            return True
        if gap > FAR:
            return False
        ca, cb = self.cameras.get(a.key), self.cameras.get(b.key)
        pa = ca.pose(ta) if ca is not None else None
        pb = cb.pose(tb) if cb is not None else None
        if pa is None or pb is None:
            return gap < APART and (a is b or a.is_drone)
        turned = abs((pa[0] - pb[0] + 180) % 360 - 180)
        tilted = abs(pa[1] - pb[1])
        moved = EARTH * math.hypot(pb[2] - pa[2], (pb[3] - pa[3]) * math.cos((pa[2] + pb[2]) / 2))
        return turned < TURN and tilted < TILT and moved < MOVE
