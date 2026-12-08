"""Tests for GameState rules, castling, en passant, promotion, undo/redo, and outcomes."""

import chess

from chess3d.engine.game import GameMode, GameState


def test_initial_state_and_turn_alternation():
    gs = GameState(mode=GameMode.PVP)
    assert gs.turn == chess.WHITE
    assert gs.is_human_turn
    assert not gs.is_game_over
    assert gs.material_balance() == 0

    rec = gs.make_move(chess.E2, chess.E4)
    assert rec is not None
    assert rec.san == "e4"
    assert gs.turn == chess.BLACK
    assert gs.last_move == rec


def test_castling_metadata_and_rook_movement():
    gs = GameState(mode=GameMode.PVP, fen="r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    rec_k = gs.make_move(chess.E1, chess.G1)
    assert rec_k is not None
    assert rec_k.is_castling
    assert rec_k.rook_from == chess.H1
    assert rec_k.rook_to == chess.F1
    assert gs.board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)

    rec_q = gs.make_move(chess.E8, chess.C8)
    assert rec_q is not None
    assert rec_q.is_castling
    assert rec_q.rook_from == chess.A8
    assert rec_q.rook_to == chess.D8


def test_en_passant_capture_square_tracking():
    gs = GameState(mode=GameMode.PVP)
    for f, t in [
        (chess.E2, chess.E4),
        (chess.A7, chess.A6),
        (chess.E4, chess.E5),
        (chess.D7, chess.D5),
    ]:
        assert gs.make_move(f, t) is not None

    targets = gs.legal_targets_from(chess.E5)
    assert chess.D6 in targets
    assert targets[chess.D6].is_en_passant
    assert targets[chess.D6].is_capture

    ep_rec = gs.make_move(chess.E5, chess.D6)
    assert ep_rec is not None
    assert ep_rec.is_en_passant
    assert ep_rec.captured_square == chess.D5
    assert ep_rec.captured_piece == chess.Piece(chess.PAWN, chess.BLACK)
    assert len(gs.captured_pieces(chess.BLACK)) == 1


def test_promotion_and_undo_redo():
    gs = GameState(mode=GameMode.PVP, fen="7k/4P3/8/8/8/8/8/4K3 w - - 0 1")
    assert gs.needs_promotion(chess.E7, chess.E8)

    rec = gs.make_move(chess.E7, chess.E8, promotion=chess.KNIGHT)
    assert rec is not None
    assert rec.promotion == chess.KNIGHT
    assert gs.board.piece_at(chess.E8) == chess.Piece(chess.KNIGHT, chess.WHITE)

    gs.undo(1)
    assert gs.board.piece_at(chess.E7) == chess.Piece(chess.PAWN, chess.WHITE)
    assert gs.board.piece_at(chess.E8) is None
    assert gs.can_redo

    gs.redo(1)
    assert gs.board.piece_at(chess.E8) == chess.Piece(chess.KNIGHT, chess.WHITE)


def test_pve_undo_turn_and_redo_turn():
    gs = GameState(mode=GameMode.PVE, human_color=chess.WHITE)
    gs.make_move(chess.E2, chess.E4)
    gs.make_move(chess.E7, chess.E5)
    assert gs.turn == chess.WHITE
    assert len(gs.move_history) == 2

    undone = gs.undo_turn()
    assert len(undone) == 2
    assert gs.turn == chess.WHITE
    assert len(gs.move_history) == 0

    redone = gs.redo_turn()
    assert len(redone) == 2
    assert len(gs.move_history) == 2


def test_scholars_mate_and_pgn():
    gs = GameState(mode=GameMode.PVP)
    moves = [
        (chess.E2, chess.E4),
        (chess.E7, chess.E5),
        (chess.F1, chess.C4),
        (chess.B8, chess.C6),
        (chess.D1, chess.H5),
        (chess.G8, chess.F6),
        (chess.H5, chess.F7),
    ]
    for f, t in moves:
        assert gs.make_move(f, t) is not None

    assert gs.is_game_over
    headline, sub = gs.status_summary()
    assert "Checkmate" in headline
    assert "White" in headline
    assert sub == "1-0"
    assert "Qxf7#" in gs.export_pgn()


def test_stalemate_and_resign():
    gs = GameState(mode=GameMode.PVP, fen="7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert gs.is_game_over
    headline, sub = gs.status_summary()
    assert "Stalemate" in headline
    assert sub == "½ - ½"

    gs2 = GameState(mode=GameMode.PVP)
    gs2.resign(chess.WHITE)
    assert gs2.is_game_over
    h2, s2 = gs2.status_summary()
    assert "Black Wins" in h2
    assert "White resigned" in s2
