"""Quiet console output, real completion counts and verbose file logging."""
import contextlib
import io
from types import SimpleNamespace

from diagnostics.observation_interference.progress import ConsoleProgress, emit, heartbeat, result_units
from diagnostics.observation_interference.run import Tee, main


class Terminal(io.StringIO):
    def isatty(self):
        return True


def spec(tmp_path, stage="all"):
    return {"output_dir": str(tmp_path), "stage": stage, "selected_models": ["initial"], "replicates": 1}


def test_units_count_only_complete_results_and_selected_stage(tmp_path):
    config = spec(tmp_path)
    units = result_units(config)
    assert len(units) == 4 + 2 + 8
    assert len(result_units(spec(tmp_path, "collect"))) == 4
    assert len(result_units(spec(tmp_path, "gradients"))) == 2
    assert len(result_units(spec(tmp_path, "interventions"))) == 8
    for path in units[0]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    terminal = Terminal()
    progress = ConsoleProgress(terminal, config)
    progress.draw(force=True)
    assert "1/14" in terminal.getvalue()
    units[1][0].touch()  # A pickle without its completion marker is unfinished.
    progress.draw(force=True)
    assert "1/14" in terminal.getvalue().split("\r")[-1]


def test_ray_lines_update_one_line_and_raw_output_stays_in_log(tmp_path, monkeypatch):
    monkeypatch.setattr("diagnostics.observation_interference.progress.shutil.get_terminal_size",
                        lambda **kwargs: SimpleNamespace(columns=120))
    terminal, log = Terminal(), io.StringIO()
    progress = ConsoleProgress(terminal, spec(tmp_path))
    stream = Tee(terminal, log, progress)
    stream.write("verbose vendor log\n")
    stream.write("(WorkerDict pid=123) [2026-10-21T16:06:05+08:00] worker/micro")
    stream.write("batch label=initial/repeat2/score/own/webshop rows_per_rank=8/816\n")
    assert "每卡行数 8/816" in terminal.getvalue()
    assert "verbose vendor log" not in terminal.getvalue()
    assert "verbose vendor log" in log.getvalue()
    assert "\x1b" not in log.getvalue()
    assert "\n" not in terminal.getvalue()
    assert not stream.isatty()
    progress.finish("已完成")
    assert terminal.getvalue().count("\n") == 1
    log.close()
    stream.write("atexit\n")
    stream.flush()


def test_nonterminal_output_has_only_final_summary(tmp_path):
    terminal, log = io.StringIO(), io.StringIO()
    progress = ConsoleProgress(terminal, spec(tmp_path))
    stream = Tee(terminal, log, progress)
    with contextlib.redirect_stdout(stream):
        with heartbeat("work", seconds=.001):
            emit("worker/microbatch", rows_per_rank="1/2")
    assert terminal.getvalue() == ""
    assert "/waiting" not in log.getvalue()
    assert "work/start" in log.getvalue() and "work/done" in log.getvalue()
    progress.finish("完成")
    assert terminal.getvalue() == "完成\n"


def test_cli_keeps_traceback_visible_without_vendor_spam(tmp_path, monkeypatch, capsys):
    from diagnostics.observation_interference import run
    monkeypatch.setattr(run, "workspace_runtime", contextlib.nullcontext)

    def fail(config):
        print("many vendor details")
        raise RuntimeError("test visible failure")

    monkeypatch.setattr(run, "execute", fail)
    assert main(["all", "--output-dir", str(tmp_path)]) == 1
    terminal = capsys.readouterr()
    assert "many vendor details" not in terminal.out + terminal.err
    assert "运行失败" in terminal.err and "RuntimeError: test visible failure" in terminal.err
    log = next((tmp_path / "logs").glob("*.log")).read_text()
    assert "many vendor details" in log and "RuntimeError: test visible failure" in log
