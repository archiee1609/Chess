"""Main interactive 3D Chess application loop, input raycasting, and animations."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import chess
import moderngl
import pygame

from chess3d.audio import SoundEngine
from chess3d.engine.ai import ChessAI, Difficulty
from chess3d.engine.game import GameMode, GameState, LegalTarget, MoveRecord
from chess3d.graphics.camera import Camera, CameraPreset
from chess3d.graphics.math3d import (
    ease_in_out_cubic,
    intersect_ray_cylinder,
    intersect_ray_plane_y,
    square_to_world,
    unproject_ray,
    world_to_square,
)
from chess3d.graphics.meshes import PIECE_HEIGHTS
from chess3d.graphics.renderer import (
    ChessRenderer,
    PieceVisual,
    RenderState,
    graveyard_slot_position,
)
from chess3d.graphics.themes import THEMES
from chess3d.ui import ChessHUD, UIAction, UIStateSnapshot


@dataclass(slots=True)
class _ActiveAnim:
    kind: str  # "board_move" | "capture"
    piece_type: chess.PieceType
    color: chess.Color
    start_pos: tuple[float, float, float]
    end_pos: tuple[float, float, float]
    rot_y: float
    elapsed: float
    duration: float
    arc_height: float
    start_scale: float = 1.0
    end_scale: float = 1.0
    target_square: chess.Square | None = None
    graveyard_key: tuple[chess.Color, int] | None = None


class Chess3DApp:
    """Coordinates OpenGL 3D rendering, physics/animations, AI threading, audio, and HUD."""

    def __init__(self, width: int = 1320, height: int = 840) -> None:
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)

        self.width = width
        self.height = height
        self._flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        self.screen = pygame.display.set_mode((width, height), self._flags)
        pygame.display.set_caption("3D Chess — Staunton Edition")

        self.ctx = moderngl.create_context()
        self.theme_index = 0
        self.renderer = ChessRenderer(self.ctx, theme=THEMES[self.theme_index])
        self.camera = Camera()
        self.hud = ChessHUD(width, height)
        self.sound = SoundEngine(enabled=True)

        self.game = GameState(mode=GameMode.PVE, human_color=chess.WHITE)
        self.difficulty = Difficulty.MEDIUM
        self.ai = ChessAI(difficulty=self.difficulty)

        self.show_hints = True
        self.auto_flip_pvp = False
        self.sidebar_open = True
        self.show_help = False

        # Interaction & drag state.
        self.selected_square: chess.Square | None = None
        self.hover_square: chess.Square | None = None
        self._legal_targets: dict[chess.Square, LegalTarget] = {}
        self._promotion_pending: tuple[chess.Square, chess.Square, chess.Color] | None = None

        self._orbiting = False
        self._drag_origin: chess.Square | None = None
        self._drag_start_px: tuple[int, int] = (0, 0)
        self._was_selected_on_down = False
        self._is_dragging = False
        self._drag_world_pos: tuple[float, float, float] | None = None

        # Active piece animations.
        self._anims: list[_ActiveAnim] = []
        self._ai_pause_timer = 0.0

        # Background AI thread state.
        self._ai_lock = threading.Lock()
        self._ai_epoch = 0
        self._ai_thinking = False
        self._ai_cancel: threading.Event | None = None
        self._ai_result: tuple[int, chess.Move | None] | None = None
        self._ai_thread: threading.Thread | None = None

        self._clock = pygame.time.Clock()
        self._running = True

    def _ui_snapshot(self) -> UIStateSnapshot:
        return UIStateSnapshot(
            game=self.game,
            difficulty=self.difficulty,
            theme_index=self.theme_index,
            show_hints=self.show_hints,
            sound_enabled=self.sound.enabled,
            auto_flip_pvp=self.auto_flip_pvp,
            ai_thinking=self._ai_thinking,
            sidebar_open=self.sidebar_open,
            show_help=self.show_help,
            promotion_pending=self._promotion_pending,
            hover_square=self.hover_square,
        )

    def _sidebar_width(self) -> int:
        return self.hud.effective_sidebar_width(self.sidebar_open)

    def _cancel_ai(self) -> None:
        with self._ai_lock:
            self._ai_epoch += 1
            if self._ai_cancel is not None:
                self._ai_cancel.set()
            self._ai_cancel = None
            self._ai_result = None
            self._ai_thinking = False

    def _maybe_start_ai(self) -> None:
        if not self.game.is_ai_turn or self._ai_thinking or self._anims:
            return
        if self.game.mode == GameMode.EVE and self._ai_pause_timer > 0.0:
            return

        with self._ai_lock:
            self._ai_epoch += 1
            epoch = self._ai_epoch
            cancel = threading.Event()
            self._ai_cancel = cancel
            self._ai_result = None
            self._ai_thinking = True

        board_copy = self.game.board.copy(stack=True)
        ai_instance = ChessAI(difficulty=self.difficulty)

        def worker() -> None:
            mv = ai_instance.choose_move(board_copy, cancel_event=cancel)
            with self._ai_lock:
                if epoch == self._ai_epoch and not cancel.is_set():
                    self._ai_result = (epoch, mv)
                    self._ai_thinking = False

        self._ai_thread = threading.Thread(target=worker, daemon=True)
        self._ai_thread.start()
        self.hud.mark_dirty()

    def _spawn_move_animations(self, rec: MoveRecord) -> None:
        # Moving piece.
        start_w = square_to_world(rec.from_square)
        end_w = square_to_world(rec.to_square)
        rot_y = 0.0 if rec.turn_color == chess.WHITE else math.pi
        arc = 0.85 if rec.moved_piece_type == chess.KNIGHT else 0.34
        self._anims.append(
            _ActiveAnim(
                kind="board_move",
                piece_type=rec.promotion or rec.moved_piece_type,
                color=rec.turn_color,
                start_pos=start_w,
                end_pos=end_w,
                rot_y=rot_y,
                elapsed=0.0,
                duration=0.26,
                arc_height=arc,
                target_square=rec.to_square,
            )
        )

        # Castling rook simultaneous glide.
        if rec.is_castling and rec.rook_from is not None and rec.rook_to is not None:
            self._anims.append(
                _ActiveAnim(
                    kind="board_move",
                    piece_type=chess.ROOK,
                    color=rec.turn_color,
                    start_pos=square_to_world(rec.rook_from),
                    end_pos=square_to_world(rec.rook_to),
                    rot_y=rot_y,
                    elapsed=0.0,
                    duration=0.30,
                    arc_height=0.25,
                    target_square=rec.rook_to,
                )
            )

        # Captured piece flies to its graveyard tray slot.
        if rec.captured_piece is not None and rec.captured_square is not None:
            cap_list = self.game.captured_pieces(rec.captured_piece.color)
            slot_idx = max(0, len(cap_list) - 1)
            end_tray = graveyard_slot_position(rec.captured_piece.color, slot_idx)
            cap_rot = 0.0 if rec.captured_piece.color == chess.WHITE else math.pi
            self._anims.append(
                _ActiveAnim(
                    kind="capture",
                    piece_type=rec.captured_piece.piece_type,
                    color=rec.captured_piece.color,
                    start_pos=square_to_world(rec.captured_square),
                    end_pos=end_tray,
                    rot_y=cap_rot,
                    elapsed=0.0,
                    duration=0.38,
                    arc_height=0.95,
                    start_scale=1.0,
                    end_scale=0.76,
                    graveyard_key=(rec.captured_piece.color, slot_idx),
                )
            )

    def _on_move_executed(self, rec: MoveRecord) -> None:
        self._spawn_move_animations(rec)
        self.selected_square = None
        self._legal_targets.clear()
        self._promotion_pending = None
        self._drag_origin = None
        self._is_dragging = False
        self._drag_world_pos = None

        if self.game.is_game_over:
            self.sound.play("gameover")
        elif rec.is_check:
            self.sound.play("check")
        elif rec.is_castling:
            self.sound.play("castle")
        elif rec.captured_piece is not None:
            self.sound.play("capture")
        else:
            self.sound.play("move")

        if self.game.mode == GameMode.PVP and self.auto_flip_pvp and not self.game.is_game_over:
            self.camera.face_color(self.game.turn == chess.WHITE)

        if self.game.mode == GameMode.EVE:
            self._ai_pause_timer = 0.30

        self.hud.mark_dirty()

    def _try_play_move(
        self,
        from_sq: chess.Square,
        to_sq: chess.Square,
        promotion: chess.PieceType | None = None,
    ) -> None:
        if promotion is None and self.game.needs_promotion(from_sq, to_sq):
            self._promotion_pending = (from_sq, to_sq, self.game.turn)
            self._drag_origin = None
            self._is_dragging = False
            self._drag_world_pos = None
            self.hud.mark_dirty()
            return

        rec = self.game.make_move(from_sq, to_sq, promotion=promotion)
        if rec is not None:
            self._on_move_executed(rec)

    def _pick_square(
        self,
        mx: int,
        my: int,
        prefer_legal_plane: bool = False,
    ) -> chess.Square | None:
        view = self.camera.view_matrix()
        proj = self.camera.projection_matrix(self.width, self.height, sidebar_w=self._sidebar_width())
        ray_o, ray_d = unproject_ray(mx, my, self.width, self.height, view, proj)

        # Ray-board plane intersection at y = 0.
        plane_hit = intersect_ray_plane_y(ray_o, ray_d, 0.0)
        plane_sq = world_to_square(float(plane_hit[0]), float(plane_hit[2])) if plane_hit is not None else None

        # Ray-piece cylinder hits so tall pieces are easy to click from low camera angles.
        best_t: float | None = None
        piece_sq: chess.Square | None = None
        for sq, piece in self.game.board.piece_map().items():
            wx, _, wz = square_to_world(sq)
            t = intersect_ray_cylinder(
                ray_o,
                ray_d,
                wx,
                wz,
                radius=0.39,
                height=PIECE_HEIGHTS[piece.piece_type],
            )
            if t is not None and (best_t is None or t < best_t):
                best_t = t
                piece_sq = sq

        if prefer_legal_plane:
            if piece_sq is not None and piece_sq in self._legal_targets:
                return piece_sq
            return plane_sq

        if piece_sq is not None:
            piece = self.game.board.piece_at(piece_sq)
            if piece_sq in self._legal_targets:
                return piece_sq
            if piece is not None and piece.color == self.game.turn:
                return piece_sq
            if plane_sq is not None and plane_sq in self._legal_targets:
                return plane_sq
            return piece_sq

        return plane_sq

    def _drag_plane_point(self, mx: int, my: int) -> tuple[float, float, float] | None:
        view = self.camera.view_matrix()
        proj = self.camera.projection_matrix(self.width, self.height, sidebar_w=self._sidebar_width())
        ray_o, ray_d = unproject_ray(mx, my, self.width, self.height, view, proj)
        hit = intersect_ray_plane_y(ray_o, ray_d, 0.25)
        if hit is None:
            return None
        return (float(hit[0]), 0.34, float(hit[2]))

    def _select_square(self, sq: chess.Square | None) -> None:
        self.selected_square = sq
        if sq is not None and self.game.is_human_turn:
            self._legal_targets = self.game.legal_targets_from(sq)
        else:
            self._legal_targets = {}
        self.hud.mark_dirty()

    def _reset_game(
        self,
        mode: GameMode | None = None,
        human_color: chess.Color | None = None,
    ) -> None:
        self._cancel_ai()
        self._anims.clear()
        self._promotion_pending = None
        self.selected_square = None
        self._legal_targets.clear()
        self._drag_origin = None
        self._is_dragging = False
        self._drag_world_pos = None
        self.game.reset(mode=mode, human_color=human_color)
        if self.game.mode == GameMode.PVE:
            self.camera.face_color(self.game.human_color == chess.WHITE)
        elif self.game.mode == GameMode.PVP:
            self.camera.face_color(True)
        self.hud.mark_dirty()

    def _dispatch_ui_action(self, action: UIAction) -> None:
        k = action.kind
        if k == "noop":
            return
        if k == "new_game":
            self._reset_game()
        elif k == "undo":
            self._cancel_ai()
            self._anims.clear()
            self._promotion_pending = None
            if self.game.undo_turn():
                self.sound.play("select")
            self._select_square(None)
        elif k == "redo":
            self._cancel_ai()
            self._anims.clear()
            self._promotion_pending = None
            if self.game.redo_turn():
                self.sound.play("move")
            self._select_square(None)
        elif k == "flip_camera":
            self.camera.flip_side()
        elif k == "camera_preset":
            self.camera.apply_preset(action.value)
        elif k == "set_mode":
            self._reset_game(mode=action.value)
        elif k == "set_side":
            self._reset_game(human_color=action.value)
        elif k == "set_difficulty":
            self.difficulty = action.value
            self.ai.difficulty = self.difficulty
            self.hud.mark_dirty()
        elif k == "set_theme":
            self.theme_index = int(action.value) % len(THEMES)
            self.renderer.set_theme(THEMES[self.theme_index])
            self.hud.mark_dirty()
        elif k == "toggle_hints":
            self.show_hints = not self.show_hints
            self.hud.mark_dirty()
        elif k == "toggle_sound":
            self.sound.enabled = not self.sound.enabled
            self.hud.mark_dirty()
        elif k == "toggle_auto_flip":
            self.auto_flip_pvp = not self.auto_flip_pvp
            self.hud.mark_dirty()
        elif k == "toggle_sidebar":
            self.sidebar_open = not self.sidebar_open
            self.hud.mark_dirty()
        elif k == "toggle_help":
            self.show_help = not self.show_help
            self.hud.mark_dirty()
        elif k == "resign":
            self._cancel_ai()
            self.game.resign()
            self.sound.play("gameover")
            self._select_square(None)
        elif k == "promote":
            if self._promotion_pending is not None:
                f_sq, t_sq, _ = self._promotion_pending
                self._try_play_move(f_sq, t_sq, promotion=action.value)
        elif k == "cancel_promotion":
            self._promotion_pending = None
            self._select_square(None)

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        key = event.key
        if self._promotion_pending is not None:
            promo_map = {
                pygame.K_q: chess.QUEEN,
                pygame.K_1: chess.QUEEN,
                pygame.K_r: chess.ROOK,
                pygame.K_2: chess.ROOK,
                pygame.K_b: chess.BISHOP,
                pygame.K_3: chess.BISHOP,
                pygame.K_n: chess.KNIGHT,
                pygame.K_4: chess.KNIGHT,
            }
            if key in promo_map:
                f_sq, t_sq, _ = self._promotion_pending
                self._try_play_move(f_sq, t_sq, promotion=promo_map[key])
            elif key == pygame.K_ESCAPE:
                self._dispatch_ui_action(UIAction("cancel_promotion"))
            return

        if key == pygame.K_ESCAPE:
            if self.show_help:
                self._dispatch_ui_action(UIAction("toggle_help"))
            else:
                self._select_square(None)
        elif key in (pygame.K_QUESTION, pygame.K_F1) or (
            key == pygame.K_SLASH and (event.mod & pygame.KMOD_SHIFT)
        ):
            self._dispatch_ui_action(UIAction("toggle_help"))
        elif key == pygame.K_TAB:
            self._dispatch_ui_action(UIAction("toggle_sidebar"))
        elif key == pygame.K_f:
            self._dispatch_ui_action(UIAction("flip_camera"))
        elif key == pygame.K_1:
            self.camera.apply_preset(CameraPreset.THREE_QUARTER)
        elif key == pygame.K_2:
            self.camera.apply_preset(CameraPreset.TOP_DOWN)
        elif key == pygame.K_3:
            self.camera.apply_preset(CameraPreset.CINEMATIC)
        elif key == pygame.K_z:
            self._dispatch_ui_action(UIAction("undo"))
        elif key == pygame.K_y:
            self._dispatch_ui_action(UIAction("redo"))
        elif key == pygame.K_n:
            self._dispatch_ui_action(UIAction("new_game"))
        elif key == pygame.K_h:
            self._dispatch_ui_action(UIAction("toggle_hints"))
        elif key == pygame.K_t:
            self._dispatch_ui_action(UIAction("set_theme", (self.theme_index + 1) % len(THEMES)))
        elif key == pygame.K_m:
            self._dispatch_ui_action(UIAction("toggle_sound"))

    def _handle_mouse_down(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        snap = self._ui_snapshot()

        if event.button in (2, 3):
            if not self.hud.point_in_ui(mx, my, snap):
                self._orbiting = True
            return

        if event.button != 1:
            return

        if self.hud.point_in_ui(mx, my, snap):
            action = self.hud.handle_click(mx, my, snap)
            if action is not None:
                self._dispatch_ui_action(action)
            return

        if not self.game.is_human_turn or self._anims:
            return

        clicked_sq = self._pick_square(mx, my, prefer_legal_plane=False)
        if clicked_sq is None:
            self._select_square(None)
            return

        if self.selected_square is not None and clicked_sq in self._legal_targets:
            self._try_play_move(self.selected_square, clicked_sq)
            return

        piece = self.game.board.piece_at(clicked_sq)
        if piece is not None and piece.color == self.game.turn:
            self._was_selected_on_down = self.selected_square == clicked_sq
            self._drag_origin = clicked_sq
            self._drag_start_px = (mx, my)
            self._is_dragging = False
            self._select_square(clicked_sq)
            self.sound.play("select")
        else:
            self._select_square(None)

    def _handle_mouse_motion(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        if self._orbiting:
            dx, dy = event.rel
            self.camera.orbit(-dx * 0.42, dy * 0.34)
            return

        snap = self._ui_snapshot()
        if self.hud.point_in_ui(mx, my, snap):
            if self.hover_square is not None:
                self.hover_square = None
                self.hud.mark_dirty()
            # Keep hover highlights fresh inside buttons.
            self.hud.mark_dirty()
            return

        if self._drag_origin is not None:
            if not self._is_dragging:
                dist = math.hypot(mx - self._drag_start_px[0], my - self._drag_start_px[1])
                if dist > 7.0:
                    self._is_dragging = True
            if self._is_dragging:
                self._drag_world_pos = self._drag_plane_point(mx, my)

        new_hover = self._pick_square(mx, my, prefer_legal_plane=self._is_dragging)
        if new_hover != self.hover_square:
            self.hover_square = new_hover
            self.hud.mark_dirty()

    def _handle_mouse_up(self, event: pygame.event.Event) -> None:
        if event.button in (2, 3):
            self._orbiting = False
            return
        if event.button != 1:
            return

        if self._drag_origin is not None:
            mx, my = event.pos
            if self._is_dragging:
                drop_sq = self._pick_square(mx, my, prefer_legal_plane=True)
                if drop_sq is not None and drop_sq in self._legal_targets:
                    self._try_play_move(self._drag_origin, drop_sq)
                    return
            elif self._was_selected_on_down:
                clicked = self._pick_square(mx, my, prefer_legal_plane=False)
                if clicked == self._drag_origin:
                    self._select_square(None)

        self._drag_origin = None
        self._is_dragging = False
        self._drag_world_pos = None

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._running = False
            elif event.type == pygame.VIDEORESIZE:
                self.width = max(640, event.w)
                self.height = max(480, event.h)
                self.hud.resize(self.width, self.height)
            elif event.type == pygame.KEYDOWN:
                self._handle_keydown(event)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_down(event)
            elif event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event)
            elif event.type == pygame.MOUSEBUTTONUP:
                self._handle_mouse_up(event)
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if not self.hud.handle_scroll(mx, my, event.y):
                    snap = self._ui_snapshot()
                    if not self.hud.point_in_ui(mx, my, snap):
                        self.camera.zoom(-event.y * 0.85)

    def _update(self, dt: float) -> None:
        # Smooth continuous keyboard camera orbit.
        keys = pygame.key.get_pressed()
        orbit_speed = 92.0 * dt
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            self.camera.orbit(-orbit_speed, 0.0)
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            self.camera.orbit(orbit_speed, 0.0)
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            self.camera.orbit(0.0, orbit_speed * 0.65)
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            self.camera.orbit(0.0, -orbit_speed * 0.65)

        self.camera.update(dt)

        # Advance piece move & capture animations.
        remaining: list[_ActiveAnim] = []
        for anim in self._anims:
            anim.elapsed += dt
            if anim.elapsed < anim.duration:
                remaining.append(anim)
        self._anims = remaining

        if self._ai_pause_timer > 0.0 and not self._anims:
            self._ai_pause_timer = max(0.0, self._ai_pause_timer - dt)

        # Poll completed background AI search.
        ready_move: chess.Move | None = None
        with self._ai_lock:
            if self._ai_result is not None:
                epoch, mv = self._ai_result
                if epoch == self._ai_epoch:
                    ready_move = mv
                self._ai_result = None

        if ready_move is not None and self.game.is_ai_turn:
            rec = self.game.push_chess_move(ready_move)
            if rec is not None:
                self._on_move_executed(rec)

        self._maybe_start_ai()

    def _build_render_state(self) -> RenderState:
        anim_board_targets = {
            a.target_square for a in self._anims if a.kind == "board_move" and a.target_square is not None
        }
        anim_grave_keys = {
            a.graveyard_key for a in self._anims if a.kind == "capture" and a.graveyard_key is not None
        }

        pieces: list[PieceVisual] = []

        # 1. Static board pieces (excluding animated targets and currently dragged piece).
        for sq, piece in self.game.board.piece_map().items():
            if sq in anim_board_targets:
                continue
            rot_y = 0.0 if piece.color == chess.WHITE else math.pi
            emissive = (0.0, 0.0, 0.0)
            if self._is_dragging and sq == self._drag_origin and self._drag_world_pos is not None:
                pos = self._drag_world_pos
                emissive = (0.08, 0.14, 0.18)
            else:
                pos = square_to_world(sq)
                if sq == self.selected_square:
                    pos = (pos[0], 0.12, pos[2])
                    emissive = (0.06, 0.13, 0.17)
                elif sq == self.hover_square and self.game.is_human_turn:
                    if piece.color == self.game.turn or sq in self._legal_targets:
                        emissive = (0.04, 0.05, 0.06)

            pieces.append(
                PieceVisual(
                    piece_type=piece.piece_type,
                    color=piece.color,
                    pos=pos,
                    rot_y=rot_y,
                    scale=1.0,
                    emissive=emissive,
                )
            )

        # 2. Captured pieces resting neatly on the side trays.
        for color in (chess.WHITE, chess.BLACK):
            rot_y = 0.0 if color == chess.WHITE else math.pi
            for idx, cap_piece in enumerate(self.game.captured_pieces(color)):
                if (color, idx) in anim_grave_keys:
                    continue
                pieces.append(
                    PieceVisual(
                        piece_type=cap_piece.piece_type,
                        color=color,
                        pos=graveyard_slot_position(color, idx),
                        rot_y=rot_y,
                        scale=0.76,
                    )
                )

        # 3. Mid-flight animated pieces.
        for anim in self._anims:
            t = min(1.0, anim.elapsed / max(1e-5, anim.duration))
            e = ease_in_out_cubic(t)
            x = anim.start_pos[0] + (anim.end_pos[0] - anim.start_pos[0]) * e
            z = anim.start_pos[2] + (anim.end_pos[2] - anim.start_pos[2]) * e
            base_y = anim.start_pos[1] + (anim.end_pos[1] - anim.start_pos[1]) * e
            y = base_y + math.sin(math.pi * t) * anim.arc_height
            scale = anim.start_scale + (anim.end_scale - anim.start_scale) * e
            pieces.append(
                PieceVisual(
                    piece_type=anim.piece_type,
                    color=anim.color,
                    pos=(x, y, z),
                    rot_y=anim.rot_y,
                    scale=scale,
                )
            )

        last_squares = None
        if self.game.last_move is not None:
            last_squares = (self.game.last_move.from_square, self.game.last_move.to_square)

        quiet_targets = [sq for sq, tgt in self._legal_targets.items() if not tgt.is_capture]
        capture_targets = [sq for sq, tgt in self._legal_targets.items() if tgt.is_capture]

        return RenderState(
            pieces=pieces,
            selected_square=self.selected_square,
            hover_square=self.hover_square,
            last_move_squares=last_squares,
            legal_quiet_squares=quiet_targets,
            legal_capture_squares=capture_targets,
            check_square=self.game.checked_king_square(),
            show_hints=self.show_hints,
        )

    def _render_frame(self) -> None:
        mouse_pos = pygame.mouse.get_pos()
        changed, hud_bytes = self.hud.render_if_needed(self._ui_snapshot(), mouse_pos)
        if changed and hud_bytes is not None:
            self.renderer.upload_hud_bytes(self.width, self.height, hud_bytes)

        render_state = self._build_render_state()
        self.renderer.render(
            self.ctx.screen,
            self.width,
            self.height,
            self.camera,
            render_state,
            sidebar_w=self._sidebar_width(),
            draw_hud=True,
        )
        pygame.display.flip()

    def run(self) -> None:
        """Start the interactive 60 FPS game loop."""
        try:
            while self._running:
                dt = min(0.05, self._clock.tick(60) / 1000.0)
                self._handle_events()
                self._update(dt)
                self._render_frame()
        finally:
            self._cancel_ai()
            self.renderer.release()
            self.sound.close()
            self.ctx.release()
            pygame.quit()
