"""Fixed, White-oriented Gardner input representation."""
import numpy as np

PIECES = "PNBRQKpnbrqk"


def encode(fen: str) -> np.ndarray:
    """Encode a Gardner FEN as float32 planes, with a5 at [0, 0]."""
    board, side, *_ = fen.split()
    planes = np.zeros((13, 5, 5), dtype=np.float32)
    ranks = board.split("/")
    if len(ranks) != 5 or side not in {"w", "b"}:
        raise ValueError("Expected five ranks and a side to move")
    for row, rank in enumerate(ranks):
        col = 0
        for token in rank:
            if token in "12345":
                col += int(token)
            elif token in PIECES and col < 5:
                planes[PIECES.index(token), row, col] = 1
                col += 1
            else:
                raise ValueError(f"Invalid rank: {rank}")
        if col != 5:
            raise ValueError(f"Invalid rank: {rank}")
    planes[12].fill(side == "w")
    return planes
