"""Parsing NTU-style ``.skeleton`` files.

The file format is:

* line 1: number of frames
* for each frame: number of bodies
* for each body: a body-info line, the number of joints, then one line per
  joint with at least ``x y z``.

The parser selects the body with the most joints in each frame and pads or
truncates it to 25 joints.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

NUM_JOINTS = 25
_SUBJECT_RE = re.compile(r"S(\d+)", re.IGNORECASE)
_ACTION_RE = re.compile(r"A(\d+)", re.IGNORECASE)


def extract_subject_id(path: str | Path) -> str:
    """Return the subject id from a file name like ``S018C001P008R001A061``."""
    match = _SUBJECT_RE.search(Path(path).stem)
    if not match:
        raise ValueError(f"No subject id in {path}")
    return match.group(1)


def extract_action_code(path: str | Path) -> str:
    """Return the action code from a file name like ``S018C001P008R001A061``."""
    match = _ACTION_RE.search(Path(path).stem)
    if not match:
        raise ValueError(f"No action code in {path}")
    return match.group(1)


def count_frames(path: str | Path) -> int:
    """Read the frame count from the first line of a ``.skeleton`` file."""
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline().strip()
    return int(first)


def parse_skeleton_file(
    path: str | Path, num_joints: int = NUM_JOINTS
) -> np.ndarray:
    """Parse a ``.skeleton`` file into ``(frames, num_joints, 3)`` float32."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"Empty skeleton file: {path}")

    num_frames = int(lines[0].strip())
    cursor = 1
    sequence: list[np.ndarray] = []

    for _ in range(num_frames):
        if cursor >= len(lines):
            break
        num_bodies = int(lines[cursor].strip())
        cursor += 1

        bodies: list[list[list[float]]] = []
        for _ in range(num_bodies):
            cursor += 1  # body-info line
            if cursor >= len(lines):
                break
            body_joints = int(lines[cursor].strip())
            cursor += 1

            joints: list[list[float]] = []
            for _ in range(body_joints):
                if cursor >= len(lines):
                    break
                parts = lines[cursor].split()
                cursor += 1
                if len(parts) >= 3:
                    joints.append([float(parts[0]), float(parts[1]), float(parts[2])])
                else:
                    joints.append([0.0, 0.0, 0.0])
            bodies.append(joints)

        if bodies:
            primary = max(bodies, key=len)
            if len(primary) < num_joints:
                primary = primary + [[0.0, 0.0, 0.0]] * (num_joints - len(primary))
            else:
                primary = primary[:num_joints]
            sequence.append(np.asarray(primary, dtype=np.float32))
        else:
            sequence.append(np.zeros((num_joints, 3), dtype=np.float32))

    if not sequence:
        raise ValueError(f"No frames parsed from {path}")
    return np.stack(sequence, axis=0)
