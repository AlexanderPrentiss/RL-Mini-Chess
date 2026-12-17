import pytest

pytest.importorskip("pyarrow")

from types import SimpleNamespace
import tomllib
from pathlib import Path

from neural_mcts.data.pilot import generate, journal, score, states
from neural_mcts.game.state import GameState


class Teacher:
    version = "fixture"
    calls = 0

    def evaluate(self, state, nodes, move=None):
        self.calls += 1
        return SimpleNamespace(bestmove=move or state.legal_moves()[0], kind="mate", raw=-3,
                               nodes=nodes, value=lambda tau: -1.0, bound=None)


def test_split_replay_and_resume(tmp_path):
    cfg = tomllib.loads(Path("configs/pilot.toml").read_text())["data"]
    cfg.update(train=5, validation=3, test=3, development=1, benchmark=1)
    teacher = Teacher()
    rows, info = generate(cfg, teacher)
    assert (rows, info) == generate(cfg, teacher)
    assert len({tuple(r["fen"].split()[:2]) for r in rows}) == len(rows) == 13
    assert len({(r["split"], r["game_id"]) for r in rows}) == len({r["game_id"] for r in rows})
    assert all(s.fen == r["fen"] for r, s in states(rows))
    path = tmp_path / "labels.jsonl"
    first = journal(path, rows[:4], teacher, 500, 400)
    calls = teacher.calls
    with path.open("ab") as stream:
        stream.write(b'{"partial')
    assert journal(path, rows, teacher, 500, 400)[:4] == first
    assert teacher.calls - calls == sum(not r["is_terminal"] for r in rows[4:])
    assert first[0]["value_target"] == -1 and first[0]["mate_distance"] == -3


def test_exact_terminal_priority_and_root_sign():
    teacher = Teacher()
    state = GameState("k4/5/1QK2/5/5 w - - 0 1")
    assert score(state, teacher, 500, 400, "b3b4")["value_target"] == 1
    assert score(state.apply_move("b3b4"), teacher, 500, 400)["value_target"] == -1
    assert teacher.calls == 0


def test_balanced_reference_sampling():
    cfg = tomllib.loads(Path("configs/pilot.toml").read_text())["data"]
    cfg.update(train=2, validation=2, test=2, development=2, benchmark=2, balance_reference_turns=True)
    rows, _ = generate(cfg, Teacher())
    for split in ("development","benchmark"):
        assert [r["side_to_move"] for r in rows if r["split"]==split] == ["w","b"]


def test_parallel_matches_serial(tmp_path, monkeypatch):
    """Engine worker count may affect time, never logical targets or ordering."""
    from neural_mcts.data.pilot import prepare, records
    from neural_mcts.game.engine import engine_path
    if not engine_path():
        pytest.skip("Fairy-Stockfish required")
    cfg = tomllib.loads(Path("configs/desktop.toml").read_text())["data"]
    cfg.update(train=9, validation=4, test=3, development=1, benchmark=1,
               max_plies=12, quality_count=2, label_nodes=80, quality_nodes=160)
    outputs = []
    for n in (1, 2):
        monkeypatch.setenv("GARDNER_WORKERS", str(n))
        dest = tmp_path / str(n)
        prepare(cfg, dest)
        outputs.append([{k:v for k,v in row.items() if k != "label_seconds"}
                        for name in ("positions", "labels", "quality")
                        for row in records(dest / f"{name}.jsonl")])
    assert outputs[0] == outputs[1]
