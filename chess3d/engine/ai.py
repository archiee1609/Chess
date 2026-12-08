"""Alpha-Beta chess AI engine with quiescence search and tapered evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
import threading
import time
import chess
import chess.polyglot

MATE_SCORE = 30000
INF = 50000

PIECE_CENTIPAWNS: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Piece-Square Tables written visually from Rank 8 (top, index 0..7) to Rank 1 (bottom, 56..63).
# For White: index = sq ^ 56. For Black: index = sq.
PAWN_PST = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 27, 27, 10,  5,  5,
    0,  0,  0, 24, 24,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-22,-22, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 12, 16, 16, 12,  0,-30,
    -30,  5, 16, 22, 22, 16,  5,-30,
    -30,  0, 16, 22, 22, 16,  0,-30,
    -30,  5, 12, 16, 16, 12,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  8, 12, 12,  8,  0,-10,
    -10,  6,  6, 12, 12,  6,  6,-10,
    -10,  0, 12, 12, 12, 12,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  6,  0,  0,  0,  0,  6,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_PST = [
    0,  0,  0,  0,  0,  0,  0,  0,
    6, 12, 12, 12, 12, 12, 12,  6,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    0,  0,  0,  6,  6,  0,  0,  0,
]

QUEEN_PST = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
    0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

KING_MID_PST = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 32, 10,  0,  0, 10, 32, 20,
]

KING_END_PST = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
]

PST_MAP: dict[chess.PieceType, list[int]] = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
}

# Small opening book keyed by position Zobrist hash for natural opening variety.
_BOOK_LINES: list[list[str]] = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],  # Ruy Lopez
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],  # Giuoco Piano
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],  # Sicilian
    ["e2e4", "e7e6", "d2d4", "d7d5"],                  # French
    ["e2e4", "c7c6", "d2d4", "d7d5"],                  # Caro-Kann
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],  # Queen's Gambit Declined
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],  # King's Indian
    ["c2c4", "e7e5", "b1c3", "g8f6"],                  # English
]


def _build_opening_book() -> dict[int, list[chess.Move]]:
    book: dict[int, list[chess.Move]] = {}
    for line in _BOOK_LINES:
        b = chess.Board()
        for uci in line:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                break
            h = chess.polyglot.zobrist_hash(b)
            moves = book.setdefault(h, [])
            if mv not in moves:
                moves.append(mv)
            b.push(mv)
    return book


OPENING_BOOK = _build_opening_book()


class Difficulty(str, Enum):
    """AI difficulty presets balancing tactical strength and speed."""

    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


@dataclass(frozen=True, slots=True)
class _DifficultyConfig:
    max_depth: int
    time_limit: float
    use_quiescence: bool
    use_book: bool
    noise_cp: int


DIFFICULTY_CONFIGS: dict[Difficulty, _DifficultyConfig] = {
    Difficulty.EASY: _DifficultyConfig(
        max_depth=2,
        time_limit=0.35,
        use_quiescence=False,
        use_book=False,
        noise_cp=70,
    ),
    Difficulty.MEDIUM: _DifficultyConfig(
        max_depth=3,
        time_limit=0.90,
        use_quiescence=True,
        use_book=True,
        noise_cp=0,
    ),
    Difficulty.HARD: _DifficultyConfig(
        max_depth=4,
        time_limit=2.00,
        use_quiescence=True,
        use_book=True,
        noise_cp=0,
    ),
}


class _SearchAborted(Exception):
    """Internal signal raised when search time expires or search is cancelled."""


@dataclass(slots=True)
class _TTEntry:
    depth: int
    flag: int  # 0 = EXACT, 1 = LOWERBOUND, 2 = UPPERBOUND
    score: int
    best_move: chess.Move | None


class ChessAI:
    """Negamax Alpha-Beta chess AI with iterative deepening and transposition table."""

    EXACT = 0
    LOWER = 1
    UPPER = 2

    def __init__(self, difficulty: Difficulty = Difficulty.MEDIUM, seed: int | None = None) -> None:
        self.difficulty = difficulty
        self._rng = random.Random(seed)
        self._tt: dict[int, _TTEntry] = {}
        self._killers: dict[int, list[chess.Move]] = {}
        self._deadline: float = 0.0
        self._nodes: int = 0
        self._cancel_event: threading.Event | None = None

    @staticmethod
    def evaluate(board: chess.Board) -> int:
        """Return static evaluation in centipawns from the side-to-move's perspective."""
        if board.is_checkmate():
            return -MATE_SCORE
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
        ):
            return 0

        white_score = 0
        black_score = 0
        non_pawn_material = 0

        # Material and Piece-Square Table evaluation over bitboards.
        for piece_type, value in PIECE_CENTIPAWNS.items():
            if piece_type == chess.KING:
                continue
            pst = PST_MAP[piece_type]

            w_mask = board.occupied_co[chess.WHITE] & board.pieces_mask(piece_type, chess.WHITE)
            for sq in chess.scan_forward(w_mask):
                white_score += value + pst[sq ^ 56]
                if piece_type != chess.PAWN:
                    non_pawn_material += value

            b_mask = board.occupied_co[chess.BLACK] & board.pieces_mask(piece_type, chess.BLACK)
            for sq in chess.scan_forward(b_mask):
                black_score += value + pst[sq]
                if piece_type != chess.PAWN:
                    non_pawn_material += value

        # Bishop pair bonus.
        if chess.popcount(board.pieces_mask(chess.BISHOP, chess.WHITE)) >= 2:
            white_score += 32
        if chess.popcount(board.pieces_mask(chess.BISHOP, chess.BLACK)) >= 2:
            black_score += 32

        # Tapered king PST between middlegame and endgame.
        # Max non-pawn material on start board = 2*(2*320 + 2*330 + 2*500 + 900) = 6400.
        endgame_weight = 1.0 - min(1.0, non_pawn_material / 4400.0)
        w_king = board.king(chess.WHITE)
        if w_king is not None:
            idx = w_king ^ 56
            white_score += int(
                KING_MID_PST[idx] * (1.0 - endgame_weight) + KING_END_PST[idx] * endgame_weight
            )
        b_king = board.king(chess.BLACK)
        if b_king is not None:
            black_score += int(
                KING_MID_PST[b_king] * (1.0 - endgame_weight) + KING_END_PST[b_king] * endgame_weight
            )

        diff = white_score - black_score
        return diff if board.turn == chess.WHITE else -diff

    def choose_move(
        self,
        board: chess.Board,
        cancel_event: threading.Event | None = None,
        time_override: float | None = None,
    ) -> chess.Move | None:
        """Select the best move for `board.turn`, respecting difficulty and time limits."""
        legal = list(board.legal_moves)
        if not legal:
            return None
        if len(legal) == 1:
            return legal[0]

        cfg = DIFFICULTY_CONFIGS[self.difficulty]
        if cfg.use_book:
            h = chess.polyglot.zobrist_hash(board)
            book_moves = OPENING_BOOK.get(h)
            if book_moves:
                valid_book = [m for m in book_moves if m in board.legal_moves]
                if valid_book:
                    return self._rng.choice(valid_book)

        work_board = board.copy(stack=True)
        self._cancel_event = cancel_event
        time_limit = time_override if time_override is not None else cfg.time_limit
        self._deadline = time.perf_counter() + time_limit
        self._nodes = 0
        self._killers.clear()
        if len(self._tt) > 100000:
            self._tt.clear()

        best_move = legal[0]
        best_scores: list[tuple[chess.Move, int]] = []

        # Allow slightly deeper search in sparse endgames on Hard.
        piece_count = chess.popcount(work_board.occupied)
        target_depth = cfg.max_depth + (1 if self.difficulty == Difficulty.HARD and piece_count <= 10 else 0)

        for depth in range(1, target_depth + 1):
            try:
                move, scored = self._search_root(
                    work_board,
                    depth,
                    cfg.use_quiescence,
                    best_move,
                    full_root_scores=(cfg.noise_cp > 0),
                )
                if move is not None:
                    best_move = move
                    best_scores = scored
                if abs(scored[0][1]) >= MATE_SCORE - 100:
                    break
            except _SearchAborted:
                break

        if cfg.noise_cp > 0 and len(best_scores) > 1:
            top_score = best_scores[0][1]
            # Avoid throwing away an obvious forced mate.
            if top_score < MATE_SCORE - 500:
                candidates = [m for m, sc in best_scores if sc >= top_score - cfg.noise_cp]
                if candidates:
                    return self._rng.choice(candidates)

        return best_move

    def _check_abort(self) -> None:
        self._nodes += 1
        if (self._nodes & 255) == 0:
            if self._cancel_event is not None and self._cancel_event.is_set():
                raise _SearchAborted
            if time.perf_counter() >= self._deadline:
                raise _SearchAborted

    def _order_moves(
        self,
        board: chess.Board,
        moves: list[chess.Move],
        ply: int,
        tt_move: chess.Move | None = None,
    ) -> list[chess.Move]:
        killers = self._killers.get(ply, [])

        def score_move(mv: chess.Move) -> int:
            if mv == tt_move:
                return 1_000_000
            if board.is_capture(mv):
                victim = board.piece_at(mv.to_square)
                attacker = board.piece_at(mv.from_square)
                v_val = PIECE_CENTIPAWNS[victim.piece_type] if victim else 100
                a_val = PIECE_CENTIPAWNS[attacker.piece_type] if attacker else 100
                return 100_000 + v_val * 10 - a_val
            if mv.promotion is not None:
                return 90_000 + PIECE_CENTIPAWNS[mv.promotion]
            if mv in killers:
                return 50_000
            return 0

        moves.sort(key=score_move, reverse=True)
        return moves

    def _search_root(
        self,
        board: chess.Board,
        depth: int,
        use_quiescence: bool,
        pv_hint: chess.Move | None,
        full_root_scores: bool = False,
    ) -> tuple[chess.Move | None, list[tuple[chess.Move, int]]]:
        moves = self._order_moves(board, list(board.legal_moves), ply=0, tt_move=pv_hint)
        alpha = -INF
        beta = INF
        best_move: chess.Move | None = None
        scored: list[tuple[chess.Move, int]] = []

        for idx, mv in enumerate(moves):
            self._check_abort()
            board.push(mv)
            if full_root_scores:
                score = -self._negamax(board, depth - 1, -INF, INF, 1, use_quiescence)
            elif idx == 0:
                score = -self._negamax(board, depth - 1, -beta, -alpha, 1, use_quiescence)
            else:
                # Principal Variation Search null-window probe.
                score = -self._negamax(board, depth - 1, -alpha - 1, -alpha, 1, use_quiescence)
                if alpha < score < beta:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, 1, use_quiescence)
            board.pop()

            scored.append((mv, score))
            if score > alpha:
                alpha = score
                best_move = mv

        scored.sort(key=lambda item: item[1], reverse=True)
        return best_move, scored

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        use_quiescence: bool,
    ) -> int:
        self._check_abort()

        if board.is_repetition(2) or board.can_claim_fifty_moves() or board.is_insufficient_material():
            return 0

        alpha_orig = alpha
        zhash = chess.polyglot.zobrist_hash(board)
        entry = self._tt.get(zhash)
        tt_move: chess.Move | None = None
        if entry is not None:
            tt_move = entry.best_move
            if entry.depth >= depth:
                if entry.flag == self.EXACT:
                    return entry.score
                if entry.flag == self.LOWER:
                    alpha = max(alpha, entry.score)
                elif entry.flag == self.UPPER:
                    beta = min(beta, entry.score)
                if alpha >= beta:
                    return entry.score

        if depth <= 0:
            if use_quiescence:
                return self._quiescence(board, alpha, beta, 0)
            return self.evaluate(board)

        moves = list(board.legal_moves)
        if not moves:
            if board.is_check():
                return -MATE_SCORE + ply
            return 0

        self._order_moves(board, moves, ply, tt_move)
        best_score = -INF
        best_move: chess.Move | None = None

        for mv in moves:
            board.push(mv)
            score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, use_quiescence)
            board.pop()

            if score > best_score:
                best_score = score
                best_move = mv
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if not board.is_capture(mv):
                    killers = self._killers.setdefault(ply, [])
                    if mv not in killers:
                        killers.insert(0, mv)
                        if len(killers) > 2:
                            killers.pop()
                break

        if best_score <= alpha_orig:
            flag = self.UPPER
        elif best_score >= beta:
            flag = self.LOWER
        else:
            flag = self.EXACT
        self._tt[zhash] = _TTEntry(depth=depth, flag=flag, score=best_score, best_move=best_move)
        return best_score

    def _quiescence(self, board: chess.Board, alpha: int, beta: int, qply: int) -> int:
        self._check_abort()
        if board.is_checkmate():
            return -MATE_SCORE + 32
        stand_pat = self.evaluate(board)
        if stand_pat >= beta:
            return beta
        if alpha < stand_pat:
            alpha = stand_pat
        if qply >= 4:
            return alpha

        captures = self._order_moves(board, list(board.generate_legal_captures()), ply=100 + qply)
        for mv in captures:
            board.push(mv)
            score = -self._quiescence(board, -beta, -alpha, qply + 1)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha
