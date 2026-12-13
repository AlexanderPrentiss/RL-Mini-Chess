import math
import os
import re
import subprocess

import pytest

from neural_mcts.game.engine import EngineError, ReferenceEngine, Score, engine_path, parse_info
from neural_mcts.game.state import GameState


@pytest.mark.parametrize("kind,raw,value", [
    ("cp", -400, math.tanh(-1)), ("mate", 2, 1), ("mate", -3, -1), ("mate", 0, -1)])
def test_raw_score(kind, raw, value):
    info = parse_info(f"info depth 3 score {kind} {raw} nodes 255 pv e2e3")
    assert info == (kind, raw, 255)
    assert Score(*info, "e2e3").value() == value


def test_malformed_info():
    with pytest.raises(EngineError):
        parse_info("info score cp twelve nodes 7")


@pytest.fixture
def binary():
    path = engine_path()
    if not path:
        if os.environ.get("FAIRY_STOCKFISH_PATH"):
            pytest.fail("Configured FAIRY_STOCKFISH_PATH is invalid")
        pytest.skip("Live test requires FAIRY_STOCKFISH_PATH or fairy-stockfish on PATH")
    return path


def test_live_restriction_history_and_reset(binary):
    root = GameState()
    with ReferenceEngine(binary) as engine:
        first = engine.evaluate(root, 256)
        for move in root.legal_moves():
            assert engine.evaluate(root, 64, move).bestmove == move
        child = root.apply_move(first.bestmove)
        assert engine.evaluate(child, 128).bestmove in child.legal_moves()
        assert engine.evaluate(root, 256) == first
        for fen in ("k4/5/1QK2/5/5 w - - 0 1", "K4/5/1qk2/5/5 b - - 0 1"):
            tactic = GameState(fen)
            score = engine.evaluate(tactic, 256, "b3b4")
            assert score.kind == "mate" and score.value() == 1
            assert tactic.apply_move(score.bestmove).terminal_value() == -1
    assert engine.proc.returncode == 0


@pytest.mark.parametrize("state", [
    GameState(), GameState().apply_move("a2a3"),
    GameState("k4/1Q3/2K2/5/5 b - - 0 1"), GameState("k4/2Q2/2K2/5/5 b - - 0 1"),
])
def test_live_perft_agreement(binary, state):
    commands = f"uci\nsetoption name UCI_Variant value gardner\nposition fen {state.fen}\ngo perft 1\nquit\n"
    out = subprocess.run([binary], input=commands, text=True, capture_output=True,
                         check=True, timeout=10).stdout
    assert set(re.findall(r"^(\w+): 1$", out, re.M)) == set(state.legal_moves())
    assert f"Nodes searched: {len(state.legal_moves())}" in out


@pytest.mark.parametrize("behavior,expected", [
    ("import time; time.sleep(5)", "Timed out"),
    ("raise SystemExit(1)", "exited"),
    ("print('uciok', flush=True)", "advertise Gardner"),
])
def test_failed_handshake(tmp_path, behavior, expected):
    import sys
    worker = tmp_path / "worker"
    worker.write_text(f"#!{sys.executable}\ninput()\n{behavior}\n")
    worker.chmod(0o700)
    with pytest.raises(EngineError, match=expected):
        ReferenceEngine(str(worker), timeout=.5)


def test_secondary_pv_cannot_replace_primary_score():
    assert parse_info("info multipv 2 score cp -80 nodes 120 pv a2a3") is None
    assert parse_info("info multipv 1 score cp 9 nodes 120 pv b2b3") == ("cp", 9, 120)


@pytest.mark.parametrize("fen,sign", [
    ("rnb1k/ppppp/5/PPPPP/RNBQK w - - 0 1", 1),
    ("rnbqk/ppppp/5/PPPPP/RNB1K b - - 0 1", 1),
    ("rnbqk/ppppp/5/PPPPP/RNB1K w - - 0 1", -1),
    ("rnb1k/ppppp/5/PPPPP/RNBQK b - - 0 1", -1),
])
def test_live_cp_perspective(binary, fen, sign):
    with ReferenceEngine(binary) as engine:
        score = engine.evaluate(GameState(fen), 256)
    assert score.kind == "cp" and score.raw * sign > 0 and score.value() * sign > 0
