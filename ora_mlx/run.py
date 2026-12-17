"""Run the Ora 9B policy on one synthetic example or a sequence of RGB triplets."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def observations(path):
    if path is None:
        # A synthetic plumbing check only. Two identity rot6d poses and open space.
        rgb = np.full((1, 3, 216, 384, 3), [207, 203, 193], dtype=np.uint8)
        for i, x in enumerate([144, 95, 195]):
            rgb[0, i, 90:156, x : x + 46] = [24, 76, 220]
        state = np.array(
            [[0.3, y, 0.25, 1, 0, 0, 0, 1, 0, 0] for y in (-0.1, 0.1)], np.float32
        ).reshape(1, 20)
    else:
        with np.load(path, allow_pickle=False) as z:
            rgb, state = z["rgb"], z["state"]
    if (
        rgb.ndim != 5
        or rgb.shape[1] != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or min(rgb.shape) < 1
    ):
        raise ValueError("rgb must be non-empty uint8 [T,3,H,W,3]")
    if state.shape != (len(rgb), 20) or state.dtype.kind != "f":
        raise ValueError("state must be floating point [T,20]")
    state = state.astype(np.float32, copy=False)
    if not np.isfinite(state).all():
        raise ValueError("Non-finite state")
    return rgb, state


def infer(session, rgb, state, prompt, max_turns):
    for i, (images, pose) in enumerate(zip(rgb, state, strict=True)):
        turns = []
        start = perf_counter()
        for step in range(max_turns):
            result = session.turn(images, pose, prompt if i == step == 0 else "")
            turns.append(result)
            if result["route"] != "text":
                break
        route = result["route"] if result["route"] != "text" else "turn_limit"
        yield {
            "frame": i,
            "elapsed_ms": round((perf_counter() - start) * 1000, 3),
            "route": route,
            "turns": turns,
        }
        if route != "action":
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--demo", action="store_true", help="Synthetic input for an installation check"
    )
    src.add_argument("--npz", type=Path, help="Offline recording with rgb and state arrays")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/ora-mlx")
    parser.add_argument("--profile", choices=["original", "tail", "late28"], default="original")
    parser.add_argument("--prompt", default="Pick up the blue cup with the right arm.")
    parser.add_argument(
        "--max-turns", type=int, default=4, help="Turns per input including plans"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate the input without inference"
    )
    args = parser.parse_args()
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    rgb, state = observations(args.npz)
    if args.dry_run:
        print(json.dumps({"inference": False, "rgb": rgb.shape, "state": state.shape}))
        return
    from policy import Policy
    from optimize import configure

    p = Policy(args.cache.expanduser())
    configure(p, args.profile)
    for row in infer(p.session(), rgb, state, args.prompt, args.max_turns):
        print(
            json.dumps(
                {"profile": args.profile, "synthetic": args.demo, **row}, allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
