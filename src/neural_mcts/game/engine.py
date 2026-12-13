"""Persistent synchronous Fairy-Stockfish worker using UCI."""
import math
import os
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
import re
from shutil import which
from subprocess import PIPE, Popen, STDOUT, TimeoutExpired
from threading import Thread
from time import monotonic
from typing import Self

from .state import GameState, VARIANT


class EngineError(RuntimeError):
    """The engine failed its protocol, deadline or process contract."""


def engine_path(path: str | None = None) -> str | None:
    """Resolve an explicit executable, environment override or PATH entry."""
    name = path or os.environ.get("FAIRY_STOCKFISH_PATH", "fairy-stockfish")
    found = which(name)
    return str(Path(found).resolve()) if found else None


@dataclass(frozen=True)
class Score:
    """Raw root-side UCI score at the final reported search iteration."""

    kind: str
    raw: int
    nodes: int
    bestmove: str
    bound: str | None = None

    def value(self, tau: float = 400) -> float:
        """Convert CP or signed mate distance to root-side utility."""
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        if self.kind == "mate":
            return 1.0 if self.raw > 0 else -1.0
        return math.tanh(self.raw / tau)


def parse_info(line: str) -> tuple[str, int, int] | None:
    """Read one scored primary UCI information record."""
    tokens = line.split()
    if tokens[:1] != ["info"] or "score" not in tokens or tokens[1:2] == ["string"]:
        return None
    try:
        if "multipv" in tokens and int(tokens[tokens.index("multipv") + 1]) != 1:
            return None
        index = tokens.index("score")
        kind, raw = tokens[index + 1:index + 3]
        nodes = int(tokens[tokens.index("nodes") + 1])
        if kind not in {"cp", "mate"} or nodes < 0:
            raise ValueError
        return kind, int(raw), nodes
    except (IndexError, ValueError) as error:
        raise EngineError(f"Malformed search info: {line}") from error


class ReferenceEngine:
    """One context-managed subprocess per sequential labeling worker."""

    def __init__(self, path: str | None = None, hash_mb: int = 16, timeout: float = 10):
        executable = engine_path(path)
        if not executable:
            raise FileNotFoundError("Set FAIRY_STOCKFISH_PATH to a Fairy-Stockfish executable")
        if hash_mb < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid hash size or timeout")
        self.timeout = timeout
        self.proc = Popen([executable], stdin=PIPE, stdout=PIPE, stderr=STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.lines: Queue[str | None] = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self._send("uci")
            handshake = self._until("uciok")
            self.version = next((s[8:] for s in handshake if s.startswith("id name ")), "")
            options = {s.split(" type ", 1)[0][12:]: s for s in handshake if s.startswith("option name ")}
            if not self.version or VARIANT not in options.get("UCI_Variant", "").split(" var ")[1:]:
                raise EngineError("Engine did not advertise Gardner")
            for name, value in (("UCI_Variant", VARIANT), ("Threads", 1), ("Hash", hash_mb)):
                if name not in options:
                    raise EngineError(f"Missing UCI option {name}")
                if name == "Hash":
                    bounds = re.search(r" min (\d+) max (\d+)", options[name])
                    if not bounds or not int(bounds[1]) <= hash_mb <= int(bounds[2]):
                        raise EngineError("Unsupported hash size")
                self._send(f"setoption name {name} value {value}")
            if "Use NNUE" in options:
                self._send("setoption name Use NNUE value false")
            self._ready()
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        try:
            for line in self.proc.stdout:
                self.lines.put(line.strip())
        finally:
            self.lines.put(None)

    def _send(self, line: str) -> None:
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError) as error:
            raise EngineError("Engine input closed") from error

    def _until(self, token: str) -> list[str]:
        deadline = monotonic() + self.timeout
        lines = []
        while monotonic() < deadline:
            try:
                line = self.lines.get(timeout=max(0, deadline - monotonic()))
            except Empty:
                break
            if line is None:
                raise EngineError(f"Engine exited before {token}")
            lines.append(line)
            if line.split()[:1] == [token]:
                return lines
        raise EngineError(f"Timed out waiting for {token}")

    def _ready(self) -> None:
        self._send("isready")
        self._until("readyok")

    def evaluate(self, state: GameState, nodes: int, move: str | None = None) -> Score:
        """Search a nonterminal root, optionally restricted to one root action."""
        legal = state.legal_moves()
        if type(nodes) is not int or nodes <= 0 or not legal or (move is not None and move not in legal):
            raise ValueError("Expected positive nodes, a nonterminal root and a legal restriction")
        try:
            self._send("ucinewgame")
            self._ready()
            history = " moves " + " ".join(state.moves) if state.moves else ""
            self._send(f"position fen {state.initial_fen}{history}")
            self._send(f"go nodes {nodes}" + (f" searchmoves {move}" if move else ""))
            lines = self._until("bestmove")
            best = lines[-1].split()
            if len(best) < 2 or best[1] not in legal or (move and best[1] != move):
                raise EngineError(f"Unexpected bestmove: {best}")
            for line in reversed(lines[:-1]):
                info = parse_info(line)
                if info is not None:
                    bound = next((b for b in ("lowerbound", "upperbound") if b in line.split()), None)
                    return Score(*info, best[1], bound)
            raise EngineError("Missing scored search info")
        except EngineError:
            self.close()
            raise

    def close(self) -> None:
        """Quit and reap the worker, killing it on a shutdown timeout."""
        if not self.proc.stdin.closed:
            try:
                self._send("quit")
            except EngineError:
                pass
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.proc.wait(timeout=min(self.timeout, 1))
        except TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join()
        self.proc.stdout.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
