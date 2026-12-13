"""Tests for manifest building, including the per-class cap."""

from __future__ import annotations

from pathlib import Path

from skeleton_actions.data.manifest import _cap_across_subjects


def _fake_files(tmp_path: Path, n_subjects: int, per_subject: int) -> list[Path]:
    files = []
    for s in range(1, n_subjects + 1):
        for i in range(per_subject):
            path = tmp_path / f"S{s:03d}C001P001R001A001_{i}.skeleton"
            path.write_text("70\n", encoding="utf-8")
            files.append(path)
    return files


def test_cap_across_subjects_keeps_all_subjects(tmp_path):
    files = _fake_files(tmp_path, n_subjects=15, per_subject=100)
    capped = _cap_across_subjects(files, max_total=300, seed=0)

    assert len(capped) == 300
    subjects = {path.stem[:4] for path in capped}
    assert len(subjects) == 15, "every subject must survive the cap"


def test_cap_across_subjects_noop_when_under_cap(tmp_path):
    files = _fake_files(tmp_path, n_subjects=3, per_subject=10)
    capped = _cap_across_subjects(files, max_total=100, seed=0)
    assert capped == files


def test_cap_across_subjects_deterministic(tmp_path):
    files = _fake_files(tmp_path, n_subjects=15, per_subject=100)
    a = _cap_across_subjects(files, max_total=300, seed=7)
    b = _cap_across_subjects(files, max_total=300, seed=7)
    assert [p.name for p in a] == [p.name for p in b]
