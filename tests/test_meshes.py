"""Tests for procedural Staunton piece geometries and board meshes."""

import chess
import numpy as np

from chess3d.graphics.meshes import (
    PIECE_HEIGHTS,
    MeshData,
    build_all_piece_meshes,
    build_board_frame_mesh,
    build_board_surface_mesh,
    build_graveyard_tray_meshes,
    build_square_quad_mesh,
)


def _assert_valid_mesh(mesh: MeshData) -> None:
    assert mesh.vertices.ndim == 2
    assert mesh.vertices.shape[1] == 8
    assert mesh.vertices.dtype == np.float32
    assert np.all(np.isfinite(mesh.vertices))

    assert mesh.indices.ndim == 1
    assert mesh.indices.dtype == np.uint32
    assert len(mesh.indices) >= 3
    assert len(mesh.indices) % 3 == 0
    assert int(mesh.indices.max()) < len(mesh.vertices)

    norms = np.linalg.norm(mesh.vertices[:, 3:6], axis=1)
    assert np.all(np.abs(norms - 1.0) < 1e-3)


def test_all_piece_meshes_valid_and_seated_on_ground():
    meshes = build_all_piece_meshes()
    assert set(meshes.keys()) == {
        chess.PAWN,
        chess.ROOK,
        chess.KNIGHT,
        chess.BISHOP,
        chess.QUEEN,
        chess.KING,
    }
    for ptype, mesh in meshes.items():
        _assert_valid_mesh(mesh)
        min_y = float(mesh.vertices[:, 1].min())
        max_y = float(mesh.vertices[:, 1].max())
        max_r = float(np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 2]).max())
        assert abs(min_y) < 1e-4, f"{ptype} not seated at y=0 (min_y={min_y})"
        assert abs(max_y - PIECE_HEIGHTS[ptype]) < 0.04, f"{ptype} height mismatch: {max_y}"
        # Every piece must fit well within a 1.0x1.0 square.
        assert max_r < 0.48, f"{ptype} radius exceeds square half-width: {max_r}"


def test_board_frame_trays_and_quad():
    board = build_board_surface_mesh()
    _assert_valid_mesh(board)
    assert abs(float(board.vertices[:, 1].max())) < 1e-5

    frame = build_board_frame_mesh()
    _assert_valid_mesh(frame)

    tray_outer, tray_felt = build_graveyard_tray_meshes(-5.55)
    _assert_valid_mesh(tray_outer)
    _assert_valid_mesh(tray_felt)

    hl = build_square_quad_mesh()
    _assert_valid_mesh(hl)
