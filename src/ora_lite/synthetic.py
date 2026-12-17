"""Exercise the actual geometry front end with a generated RGB and state sequence."""

from __future__ import annotations
from time import perf_counter_ns
import platform
from .metrics import stats


def generated():
    import numpy as np

    for i in range(24):
        rgb = np.full((3, 270, 480, 3), 218, dtype=np.uint8)
        x = 140 + 4 * i
        rgb[0, 100:158, x : x + 50] = [27, 72, 213]
        rgb[2, 84:179, 200 - i : 285 - i] = [17, 55, 208]
        state = np.array([0.43, 0.08, 0.86, 1, 0, 0, 0, 1, 0, 0] * 2, dtype="f")
        state[10] += i * 0.002
        state[19] = int(9 <= i < 20)
        yield rgb, state, "pick up the blue cup with the right hand"


def benchmark():
    import cv2
    import numpy as np
    from .geometry import History

    samples = list(generated())
    ms = []
    cv2.setNumThreads(1)
    for run in range(6):
        history = History()
        for i, obs in enumerate(samples):
            t = perf_counter_ns()
            row = history.make(*obs)
            dt = (perf_counter_ns() - t) / 1e6
            if run:
                ms.append(dt)
            if int(row["hand"][0]) != 1 or not all(np.isfinite(v).all() for v in row.values()):
                raise ValueError(f"Invalid synthetic geometry at frame {i}")
    return dict(
        scope="Synthetic geometry only / no student inference",
        platform=platform.machine(),
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        observations=24,
        warmup_passes=1,
        timed_passes=5,
        ms={k: v for k, v in stats(ms, True).items() if k != "within_167_ms"},
    )
