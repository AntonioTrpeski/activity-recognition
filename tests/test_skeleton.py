"""Tests for .skeleton parsing and file-name utilities."""

from __future__ import annotations

import numpy as np

from skeleton_actions.data.skeleton import (
    count_frames,
    extract_action_code,
    extract_subject_id,
    parse_skeleton_file,
)


def _write_skeleton(path, frames: int = 2, joints: int = 25) -> None:
    lines = [str(frames)]
    for _ in range(frames):
        lines.append("1")
        lines.append("body_info")
        lines.append(str(joints))
        for j in range(joints):
            lines.append(f"{j} {j + 1} {j + 2}")
    path.write_text("\n".join(lines))


def test_extract_ids():
    assert extract_subject_id("S018C001P008R001A061.skeleton") == "018"
    assert extract_action_code("S018C001P008R001A061.skeleton") == "061"


def test_count_frames(tmp_path):
    path = tmp_path / "S001C001P001R001A001.skeleton"
    _write_skeleton(path, frames=3)
    assert count_frames(path) == 3


def test_parse_skeleton_file(tmp_path):
    path = tmp_path / "S001C001P001R001A001.skeleton"
    _write_skeleton(path, frames=2, joints=25)
    arr = parse_skeleton_file(path)
    assert arr.shape == (2, 25, 3)
    assert arr.dtype == np.float32
    assert np.allclose(arr[0, 0], [0.0, 1.0, 2.0])
