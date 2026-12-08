"""Chess game state management built around python-chess."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import chess
import chess.pgn

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


class GameMode(str, Enum):
    """Supported match configurations."""

    PVE = "Human vs AI"
    PVP = "Human vs Human"
    EVE = "AI vs AI"


@dataclass(frozen=True, slots=True)
class LegalTarget:
    """Metadata describing a legal destination square from a selected piece."""

    square: chess.Square
    is_capture: bool
    is_en_passant: bool
    is_castling: bool
    needs_promotion: bool


@dataclass(frozen=True, slots=True)
class MoveRecord:
    """Complete record of an executed half-move for UI, audio, and 3D animation."""

    uci: str
    san: str
    ply: int
    turn_color: chess.Color
    from_square: chess.Square
    to_square: chess.Square
    moved_piece_type: chess.PieceType
    captured_piece: chess.Piece | None
    captured_square: chess.Square | None
    is_castling: bool
    rook_from: chess.Square | None
    rook_to: chess.Square | None
    is_en_passant: bool
    promotion: chess.PieceType | None
    is_check: bool
    is_checkmate: bool


class GameState:
    """Manages board rules, turn state, undo/redo stacks, and captured pieces."""

    def __init__(
        self,
        mode: GameMode = GameMode.PVE,
        human_color: chess.Color = chess.WHITE,
        fen: str | None = None,
    ) -> None:
        self.mode: GameMode = mode
        self.human_color: chess.Color = human_color
        self.initial_fen: str = fen or chess.STARTING_FEN
        self.board: chess.Board = chess.Board(self.initial_fen)
        self.move_history: list[MoveRecord] = []
        self._redo_stack: list[chess.Move] = []
        self.resigned_by: chess.Color | None = None

    def reset(
        self,
        mode: GameMode | None = None,
        human_color: chess.Color | None = None,
        fen: str | None = None,
    ) -> None:
        """Start a fresh game, optionally updating mode or human side."""
        if mode is not None:
            self.mode = mode
        if human_color is not None:
            self.human_color = human_color
        self.initial_fen = fen or chess.STARTING_FEN
        self.board = chess.Board(self.initial_fen)
        self.move_history.clear()
        self._redo_stack.clear()
        self.resigned_by = None

    @property
    def turn(self) -> chess.Color:
        """Return the active side to move."""
        return self.board.turn

    @property
    def is_game_over(self) -> bool:
        """Return True if the match ended by FIDE rules or resignation."""
        return self.resigned_by is not None or self.board.is_game_over(claim_draw=True)

    @property
    def is_human_turn(self) -> bool:
        """Return True if the current player is controlled by a human."""
        if self.is_game_over:
            return False
        if self.mode == GameMode.PVP:
            return True
        if self.mode == GameMode.EVE:
            return False
        return self.board.turn == self.human_color

    @property
    def is_ai_turn(self) -> bool:
        """Return True if the current player is controlled by the AI."""
        if self.is_game_over:
            return False
        if self.mode == GameMode.PVP:
            return False
        if self.mode == GameMode.EVE:
            return True
        return self.board.turn != self.human_color

    @property
    def last_move(self) -> MoveRecord | None:
        """Return the most recent move record, if any."""
        return self.move_history[-1] if self.move_history else None

    @property
    def can_undo(self) -> bool:
        """Return True if at least one half-move can be undone."""
        return len(self.move_history) > 0

    @property
    def can_redo(self) -> bool:
        """Return True if at least one undone move can be replayed."""
        return len(self._redo_stack) > 0

    def checked_king_square(self) -> chess.Square | None:
        """Return the square of the king currently in check, or None."""
        if self.board.is_check():
            return self.board.king(self.board.turn)
        return None

    def legal_targets_from(self, from_square: chess.Square) -> dict[chess.Square, LegalTarget]:
        """Return all legal move targets originating from `from_square`."""
        if self.is_game_over:
            return {}
        targets: dict[chess.Square, LegalTarget] = {}
        for move in self.board.legal_moves:
            if move.from_square != from_square:
                continue
            existing = targets.get(move.to_square)
            needs_promo = move.promotion is not None
            if existing is not None:
                continue
            targets[move.to_square] = LegalTarget(
                square=move.to_square,
                is_capture=self.board.is_capture(move),
                is_en_passant=self.board.is_en_passant(move),
                is_castling=self.board.is_castling(move),
                needs_promotion=needs_promo,
            )
        return targets

    def needs_promotion(self, from_square: chess.Square, to_square: chess.Square) -> bool:
        """Return True if moving between these squares requires choosing a promotion piece."""
        return any(
            m.from_square == from_square
            and m.to_square == to_square
            and m.promotion is not None
            for m in self.board.legal_moves
        )

    def make_move(
        self,
        from_square: chess.Square,
        to_square: chess.Square,
        promotion: chess.PieceType | None = None,
    ) -> MoveRecord | None:
        """Validate and execute a move, returning its MoveRecord or None if illegal."""
        if self.is_game_over:
            return None

        if promotion is None and self.needs_promotion(from_square, to_square):
            promotion = chess.QUEEN

        move = chess.Move(from_square, to_square, promotion=promotion)
        if move not in self.board.legal_moves:
            return None

        return self.push_chess_move(move)

    def push_chess_move(self, move: chess.Move, clear_redo: bool = True) -> MoveRecord | None:
        """Execute a validated `chess.Move` and record rich animation/UI metadata."""
        if self.is_game_over or move not in self.board.legal_moves:
            return None

        moved_piece = self.board.piece_at(move.from_square)
        if moved_piece is None:
            return None

        turn_color = self.board.turn
        is_ep = self.board.is_en_passant(move)
        is_castle = self.board.is_castling(move)
        san = self.board.san(move)

        captured_square: chess.Square | None = None
        captured_piece: chess.Piece | None = None
        if self.board.is_capture(move):
            if is_ep:
                captured_square = chess.square(
                    chess.square_file(move.to_square),
                    chess.square_rank(move.from_square),
                )
            else:
                captured_square = move.to_square
            captured_piece = self.board.piece_at(captured_square)

        rook_from: chess.Square | None = None
        rook_to: chess.Square | None = None
        if is_castle:
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) > chess.square_file(move.from_square):
                rook_from = chess.square(7, rank)
                rook_to = chess.square(5, rank)
            else:
                rook_from = chess.square(0, rank)
                rook_to = chess.square(3, rank)

        self.board.push(move)
        if clear_redo:
            self._redo_stack.clear()

        record = MoveRecord(
            uci=move.uci(),
            san=san,
            ply=len(self.move_history) + 1,
            turn_color=turn_color,
            from_square=move.from_square,
            to_square=move.to_square,
            moved_piece_type=moved_piece.piece_type,
            captured_piece=captured_piece,
            captured_square=captured_square,
            is_castling=is_castle,
            rook_from=rook_from,
            rook_to=rook_to,
            is_en_passant=is_ep,
            promotion=move.promotion,
            is_check=self.board.is_check(),
            is_checkmate=self.board.is_checkmate(),
        )
        self.move_history.append(record)
        return record

    def undo(self, steps: int = 1) -> list[MoveRecord]:
        """Undo `steps` half-moves and push them onto the redo stack."""
        undone: list[MoveRecord] = []
        self.resigned_by = None
        for _ in range(steps):
            if not self.move_history:
                break
            chess_move = self.board.pop()
            self._redo_stack.append(chess_move)
            undone.append(self.move_history.pop())
        return undone

    def undo_turn(self) -> list[MoveRecord]:
        """In PvE mode, undo back to the human's turn; otherwise undo one half-move."""
        if not self.move_history:
            return []
        if self.mode == GameMode.PVE:
            if self.board.turn != self.human_color:
                return self.undo(1)
            if len(self.move_history) >= 2:
                return self.undo(2)
            return []
        return self.undo(1)

    def redo_turn(self) -> list[MoveRecord]:
        """In PvE mode, redo a full turn pair when available; otherwise one half-move."""
        if not self._redo_stack:
            return []
        if self.mode == GameMode.PVE and len(self._redo_stack) >= 2:
            return self.redo(2)
        return self.redo(1)

    def redo(self, steps: int = 1) -> list[MoveRecord]:
        """Replay previously undone moves."""
        redone: list[MoveRecord] = []
        for _ in range(steps):
            if not self._redo_stack:
                break
            move = self._redo_stack.pop()
            rec = self.push_chess_move(move, clear_redo=False)
            if rec is None:
                self._redo_stack.clear()
                break
            redone.append(rec)
        return redone

    def resign(self, color: chess.Color | None = None) -> None:
        """Mark the game as resigned by `color` (defaults to current turn)."""
        if self.is_game_over:
            return
        self.resigned_by = self.board.turn if color is None else color

    def captured_pieces(self, color: chess.Color) -> list[chess.Piece]:
        """Return all captured pieces of `color` in chronological capture order."""
        return [
            rec.captured_piece
            for rec in self.move_history
            if rec.captured_piece is not None and rec.captured_piece.color == color
        ]

    def material_balance(self) -> int:
        """Return material score from White's perspective (>0 means White is ahead)."""
        score = 0
        for piece in self.board.piece_map().values():
            val = PIECE_VALUES[piece.piece_type]
            score += val if piece.color == chess.WHITE else -val
        return score

    def status_summary(self) -> tuple[str, str]:
        """Return `(headline, subtitle)` describing the current board state."""
        if self.resigned_by is not None:
            winner = "Black" if self.resigned_by == chess.WHITE else "White"
            loser = "White" if self.resigned_by == chess.WHITE else "Black"
            return (f"{winner} Wins!", f"{loser} resigned")

        outcome = self.board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.termination == chess.Termination.CHECKMATE:
                winner = "White" if outcome.winner == chess.WHITE else "Black"
                return (f"Checkmate — {winner} Wins!", "1-0" if outcome.winner == chess.WHITE else "0-1")
            if outcome.termination == chess.Termination.STALEMATE:
                return ("Draw — Stalemate", "½ - ½")
            if outcome.termination == chess.Termination.INSUFFICIENT_MATERIAL:
                return ("Draw — Insufficient Material", "½ - ½")
            if outcome.termination in (
                chess.Termination.THREEFOLD_REPETITION,
                chess.Termination.FIVEFOLD_REPETITION,
            ):
                return ("Draw — Repetition", "½ - ½")
            if outcome.termination in (
                chess.Termination.FIFTY_MOVES,
                chess.Termination.SEVENTYFIVE_MOVES,
            ):
                return ("Draw — 50-Move Rule", "½ - ½")
            return ("Game Drawn", "½ - ½")

        side = "White" if self.board.turn == chess.WHITE else "Black"
        if self.board.is_check():
            return (f"{side} to Move", "CHECK!")
        return (f"{side} to Move", f"Move {self.board.fullmove_number}")

    def move_pairs(self) -> list[tuple[int, str, str]]:
        """Return `(fullmove_number, white_san, black_san)` pairs for HUD display."""
        pairs: list[tuple[int, str, str]] = []
        i = 0
        # Handle games initialized from a FEN where Black moves first.
        if self.move_history and self.move_history[0].turn_color == chess.BLACK:
            pairs.append((1, "...", self.move_history[0].san))
            i = 1
        move_num = 2 if i == 1 else 1
        while i < len(self.move_history):
            w_san = self.move_history[i].san
            b_san = self.move_history[i + 1].san if i + 1 < len(self.move_history) else ""
            pairs.append((move_num, w_san, b_san))
            move_num += 1
            i += 2
        return pairs

    def export_pgn(self) -> str:
        """Export current game as a clean PGN string."""
        game = chess.pgn.Game()
        if self.initial_fen != chess.STARTING_FEN:
            game.headers["FEN"] = self.initial_fen
            game.headers["SetUp"] = "1"
        node = game
        temp_board = chess.Board(self.initial_fen)
        for rec in self.move_history:
            mv = chess.Move.from_uci(rec.uci)
            if mv not in temp_board.legal_moves:
                break
            node = node.add_variation(mv)
            temp_board.push(mv)
        return str(game)
