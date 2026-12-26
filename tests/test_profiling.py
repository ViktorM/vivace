"""The profiler of a training run: a trace that cannot be written must never stop the run.

The trainer exports the trace before it saves the trained model. So an error in the export
used to cost the run its model.
"""

import glob
from datetime import datetime

import pytest

import vivace.utils.profiling as profiling
from vivace.config import TrainerConfig
from vivace.train.trainer import Trainer
from vivace.utils.profiling import ProfilingConfig, create_profiler, export_and_summarize


class FixedTime:
    @staticmethod
    def now():
        return datetime(2026, 12, 21, 12, 0, 0)


def _run(folder, steps, start_step=1, end_step=4):
    """A run of `steps` steps. Returns what the export returned, and the traces in the folder."""
    cfg = ProfilingConfig(enabled=True, start_step=start_step, end_step=end_step,
                          output_dir=str(folder))
    prof = create_profiler(cfg)
    with prof:
        for _ in range(steps):
            prof.step()
    return export_and_summarize(prof, cfg, run_dir="unused"), sorted(glob.glob(f"{folder}/trace_*"))


@pytest.mark.parametrize("steps", [3, 6], ids=["the run ends in the window", "window complete"])
def test_a_run_that_reaches_the_window_writes_a_trace(tmp_path, steps):
    trace, files = _run(tmp_path, steps)
    assert files == [trace]


def test_a_run_that_ends_before_the_window_goes_on_without_a_trace(tmp_path, capsys):
    trace, files = _run(tmp_path, steps=6, start_step=20, end_step=23)
    assert trace is None and files == []
    assert "no trace of steps 20-23" in capsys.readouterr().out


def test_a_folder_that_cannot_be_written_does_not_stop_the_run(tmp_path, capsys):
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("")
    trace, _ = _run(not_a_folder, steps=6)
    assert trace is None
    assert "no trace of steps 1-4" in capsys.readouterr().out


def test_every_gpu_process_writes_its_own_trace(tmp_path, monkeypatch):
    # All processes finish the window in the same second.
    # With the same name they would remove each other's file.
    monkeypatch.setattr(profiling, "datetime", FixedTime)
    for rank in (0, 1):
        monkeypatch.setattr(profiling, "get_rank", lambda rank=rank: rank)
        _, files = _run(tmp_path, steps=6)
    assert [name.split("_")[-1] for name in files] == ["120000.json", "rank1.json"]


@pytest.mark.parametrize("settings, named", [
    ({"enabeld": True}, "enabeld"),
    ({"enabled": "false"}, "enabled"),          # every text counts as true
    ({"start_step": None}, "start_step"),
    ({"end_step": "soon"}, "end_step"),
    ({"enabled": True, "start_step": -1}, "start_step"),
    ({"enabled": True, "start_step": 3, "end_step": 3}, "end_step"),
])
def test_a_wrong_setting_stops_the_run_before_anything_loads(settings, named):
    """The trace begins only in step 5, minutes after the start."""
    cfg = TrainerConfig(model_name="there is no such model", profiling=settings)
    with pytest.raises((TypeError, ValueError), match=named):
        Trainer(cfg)


def test_the_steps_of_a_profiler_that_is_off_are_not_compared():
    assert ProfilingConfig(start_step=10).end_step == 8, "nothing is recorded, so this is no mistake"
