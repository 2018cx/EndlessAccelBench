"""Check the pilot's input transformations on public cases, without timing private solvers."""

from pathlib import Path
import runpy

import numpy as np


TASKS = Path(__file__).resolve().parents[1] / "tasks"
TOEPLITZ = "multichannel-block-toeplitz-solve"
EIT = "eit-adjoint-tomography"


def mix_sources(original, extras):
    """A convex combination preserves positive definiteness and block Toeplitz structure."""
    weight = 0.01 / len(extras)
    return {**original, "R": 0.99 * original["R"] + weight * sum(x["R"] for x in extras)}


def renumber(original):
    """Keep the physical grid fixed. Move even cells first in all cell-indexed arrays."""
    colors = np.indices((original["nx"], original["ny"])).sum(axis=0).ravel() % 2
    order = np.argsort(colors, kind="stable")
    return {
        **original,
        "D": original["D"][:, order].tocsc(),
        "M": original["M"][:, order].tocsc(),
        "B": original["B"][order].copy(),
        "g_bnd": original["g_bnd"][order].copy(),
    }


def check(task_id, seed=42):
    path = TASKS / task_id
    task = runpy.run_path(str(path / "tests" / "task.py"))
    generate, verify = task["generate_group"], task["verify"]
    baseline = runpy.run_path(str(path / "environment" / "baseline.py"))["solve"]
    count = 0
    for group in task["TIMING_GROUPS"]:
        for scale in range(3):
            original = generate(seed, group, scale)
            if task_id == TOEPLITZ:
                extras = [generate(seed + i, group, scale) for i in (1, 2, 3)]
                cases = {"three sources": mix_sources(original, extras[:2]),
                         "four sources": mix_sources(original, extras)}
            else:
                cases = {"red-black": renumber(original)}
            for name, changed in cases.items():
                out = baseline(changed)
                if not verify(changed, out, None) or (task_id == EIT and not verify(original, out, None)):
                    raise ValueError(f"Certificate failed for {task_id}, {group}, {scale}, {name}")
                count += 1
    return count


if __name__ == "__main__":
    for task_id in (TOEPLITZ, EIT):
        print(f"{task_id} · {check(task_id)} transformed public cases passed")
