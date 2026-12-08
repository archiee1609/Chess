"""Tests for the Alpha-Beta ChessAI evaluation and move search."""

import threading
import chess

from chess3d.engine.ai import ChessAI, Difficulty


def test_evaluate_symmetry_and_material():
    start = chess.Board()
    assert ChessAI.evaluate(start) == 0

    # Removing Black's queen should yield a strong positive score for White.
    b_up = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert ChessAI.evaluate(b_up) > 800


def test_ai_finds_mate_in_one():
    # White Queen can mate immediately with Qf7#.
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
        ai = ChessAI(difficulty=diff, seed=42)
        mv = ai.choose_move(board)
        assert mv == chess.Move.from_uci("h5f7")


def test_ai_captures_hanging_queen():
    board = chess.Board("4k3/8/8/3q4/8/3R4/8/4K3 w - - 0 1")
    ai = ChessAI(difficulty=Difficulty.MEDIUM, seed=1)
    mv = ai.choose_move(board)
    assert mv == chess.Move.from_uci("d3d5")


def test_ai_respects_cancellation_and_returns_legal_move():
    board = chess.Board()
    ai = ChessAI(difficulty=Difficulty.HARD, seed=7)
    cancel = threading.Event()
    cancel.set()
    mv = ai.choose_move(board, cancel_event=cancel)
    assert mv in board.legal_moves
