"""Generate disjoint Gardner trajectories and resume fixed-budget teacher labeling."""
import argparse
import fcntl
from itertools import chain
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
import tomllib

import pyarrow as pa
import pyarrow.parquet as pq

from . import workers
from ..game.engine import ReferenceEngine, engine_path
from ..game.state import GameState

SPLITS = ("train", "validation", "test", "development", "benchmark")


def digest(path: Path) -> str:
    """SHA-256 of the exact artifact bytes."""
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    """Atomically publish one metadata artifact."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def read_json(path: Path) -> dict:
    """Read a complete manifest or cached result."""
    return json.loads(path.read_text())


def records(path: Path) -> list[dict]:
    """Read newline-delimited position or label records."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def states(rows: list[dict]) -> Iterator[tuple[dict, GameState]]:
    """Reconstruct verified legal histories, reusing a shared prefix within a game."""
    state = GameState()
    for row in rows:
        moves = tuple(row["move_history"])
        if state.initial_fen != row["initial_fen"] or moves[:len(state.moves)] != state.moves:
            state = GameState(row["initial_fen"])
        for move in moves[len(state.moves):]:
            state = state.apply_move(move)
        if state.fen != row["fen"]:
            raise ValueError("Stored FEN differs from replay")
        yield row, state


def generate(cfg: dict, engine: ReferenceEngine, jobs=None) -> tuple[list[dict], dict]:
    """Assign each new game its split and policy before drawing any moves."""
    output, games, seen = [], [], set()
    if cfg.get("exclude_positions"):
        seen.update(" ".join(r["fen"].split()[:2]) for r in records(Path(cfg["exclude_positions"])))
    duplicates = candidates = 0
    for split in SPLITS:
        independent = split in ("development", "benchmark")
        remaining = cfg[split]
        pending = {}
        game = 0
        while remaining > 0:
            seed = cfg["seed"] + SPLITS.index(split) * 10**9 + game
            if jobs:
                if not pending:
                    for j in range(game, game + 4):
                        args = cfg, seed + j - game, j % len(cfg["policies"])
                        pending[j] = jobs.submit(workers.trajectory, args)
                path = pending.pop(game).result()
            rng = random.Random(seed)
            policy = game % len(cfg["policies"])
            game_id = f"{split}-{game}"
            # Cross phase and policy rather than pairing a policy with the same phase.
            target_ply = (4, 16, 32)[(game // len(cfg["policies"]) + policy) % 3]
            # Preserve the frozen pilot; optionally alternate accepted roots by turn.
            target_parity = (cfg[split] - remaining) % 2
            balance_turn = independent and cfg.get("balance_reference_turns", False)
            state = GameState()
            for ply in range(cfg["max_plies"] + 1):
                terminal = state.is_terminal()
                sample = (ply % cfg["stride"] == 0 or terminal)
                if independent:
                    sample = (ply >= target_ply and (not balance_turn or ply % 2 == target_parity)
                              and not terminal and len(state.legal_moves()) >= 2)
                if sample:
                    candidates += 1
                    key = " ".join(state.fen.split()[:2])
                    if key in seen:
                        duplicates += 1
                    else:
                        seen.add(key)
                        pid = sha256((state.initial_fen + " " + " ".join(state.moves)).encode()).hexdigest()
                        output.append(dict(position_id=pid, game_id=game_id, variant="gardner",
                            initial_fen=state.initial_fen, fen=state.fen, move_history=list(state.moves),
                            ply=ply, side_to_move=state.fen.split()[1], generation_policy=cfg["policies"][policy],
                            generation_seed=seed, split=split, is_terminal=terminal,
                            terminal_value=state.terminal_value() if terminal else None))
                        remaining -= 1
                        if remaining == 0 or independent:
                            break
                if terminal or ply == cfg["max_plies"]:
                    break
                if jobs:
                    state = path[ply + 1]
                    continue
                elif rng.random() < cfg["random_probability"][policy]:
                    move = rng.choice(sorted(state.legal_moves()))
                else:
                    move = engine.evaluate(state, cfg["generation_nodes"][policy]).bestmove
                state = state.apply_move(move)
            games.append(dict(game_id=game_id, split=split, seed=seed, ply=ply, terminal=state.is_terminal()))
            game += 1
    return output, dict(games=games, candidate_samples=candidates, duplicate_samples=duplicates)


def score(state: GameState, engine: ReferenceEngine, nodes: int, tau: float,
          move: str | None = None) -> dict:
    """Label a state or restricted root action. Exact successor outcomes change sign."""
    child = state.apply_move(move) if move is not None else state
    if child.is_terminal():
        value = child.terminal_value() * (-1 if move is not None else 1)
        return dict(score_type="terminal", value_target=value, raw_cp=None, mate_distance=None,
                    bound=None, label_nodes_actual=0, label_nodes_requested=0)
    result = engine.evaluate(state, nodes, move)
    return dict(score_type=result.kind, value_target=result.value(tau),
                raw_cp=result.raw if result.kind == "cp" else None,
                mate_distance=result.raw if result.kind == "mate" else None, bound=result.bound,
                label_nodes_actual=result.nodes, label_nodes_requested=nodes)


def journal(path: Path, rows: list[dict], engine: ReferenceEngine, nodes: int, tau: float, jobs=None) -> list[dict]:
    """Flush each label and resume by stable ID, discarding an incomplete final line."""
    if path.exists():
        with path.open("rb+") as stream:
            for line in iter(stream.readline, b""):
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
    prior = records(path) if path.exists() else []
    done = {r["position_id"] for r in prior}
    with path.open("a") as stream:
        todo = [r for r in rows if r["position_id"] not in done]
        if jobs:
            for i in range(0, len(todo), 128):
                chunk = todo[i:i+128]
                batches = ((chunk[j:j+12], nodes, tau) for j in range(0, len(chunk), 12))
                for item in chain.from_iterable(jobs.map(workers.label_batch, batches)):
                    stream.write(json.dumps(item) + "\n")
                    stream.flush()
                    prior.append(item)
            return prior
        for row, state in states(todo):
            start = perf_counter()
            label = score(state, engine, nodes, tau)
            item = row | label | dict(engine_version=engine.version, label_seconds=perf_counter()-start)
            stream.write(json.dumps(item) + "\n")
            stream.flush()
            prior.append(item)
    return prior


@contextmanager
def directory_lock(out: Path) -> Iterator[None]:
    """Serialize publication of a config-bound artifact in a local run directory."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare(cfg: dict, out: Path) -> None:
    """Create or resume one single-writer data directory under an immutable protocol."""
    with directory_lock(out), ReferenceEngine() as engine, workers.pool() as jobs:
        _prepare(cfg, out, engine, jobs)


def _prepare(cfg: dict, out: Path, engine: ReferenceEngine, jobs=None) -> None:
    protocol = dict(schema=1, config=cfg, engine=engine.version,
                    engine_sha256=digest(Path(engine_path())), hash_mb=16, threads=1,
                    nnue=False, reset="ucinewgame per search")
    if cfg.get("exclude_positions"):
        protocol["excluded_sha256"] = digest(Path(cfg["exclude_positions"]))
    guard = out / "protocol.json"
    if guard.exists() and protocol != read_json(guard):
        raise ValueError("Incompatible data protocol. Choose a new directory.")
    write_json(guard, protocol)
    raw = out / "positions.jsonl"
    generation = out / "generation.json"
    if not generation.exists():
        start = perf_counter()
        rows, summary = generate(cfg, engine, jobs)
        temp = raw.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temp.replace(raw)
        write_json(generation, dict(**summary, seconds=perf_counter()-start, sha256=digest(raw)))
    if digest(raw) != read_json(generation)["sha256"]:
        raise ValueError("Raw trajectory fingerprint mismatch")
    rows = records(raw)
    labeled = journal(out / "labels.jsonl", [r for r in rows if r["split"] in SPLITS[:3]],
                      engine, cfg["label_nodes"], cfg["tau"], jobs)
    sample = [r for r in labeled if r["split"] == "train" and not r["is_terminal"]]
    random.Random(cfg["seed"]).shuffle(sample)
    journal(out / "quality.jsonl", sample[:cfg["quality_count"]], engine, cfg["quality_nodes"], cfg["tau"], jobs)
    table = out / "labels.parquet"
    temp = table.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(labeled), temp)
    temp.replace(table)
    keys = {" ".join(r["fen"].split()[:2]) for r in rows}
    if len(keys) != len(rows) or any(not -1 <= r["value_target"] <= 1 for r in labeled):
        raise ValueError("Duplicate encoding or out-of-range target")
    manifest = dict(**protocol, raw_sha256=digest(raw), dataset_id=digest(table),
                    splits=dict(Counter(r["split"] for r in rows)),
                    label_seconds=sum(r["label_seconds"] for r in labeled))
    write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())["data"]
    if args.smoke:
        config.update(train=40, validation=8, test=8, development=1, benchmark=1, quality_count=3)
    prepare(config, args.out)
