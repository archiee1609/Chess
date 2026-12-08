"""2D glassmorphic HUD overlay, sidebar controls, promotion picker, and help dialog."""

from __future__ import annotations

from dataclasses import dataclass
import chess
import pygame

from chess3d.engine.ai import Difficulty
from chess3d.engine.game import GameMode, GameState
from chess3d.graphics.camera import CameraPreset
from chess3d.graphics.themes import THEMES

SIDEBAR_WIDTH = 316

UNICODE_PIECES: dict[tuple[chess.Color, chess.PieceType], str] = {
    (chess.WHITE, chess.KING): "♔",
    (chess.WHITE, chess.QUEEN): "♕",
    (chess.WHITE, chess.ROOK): "♖",
    (chess.WHITE, chess.BISHOP): "♗",
    (chess.WHITE, chess.KNIGHT): "♘",
    (chess.WHITE, chess.PAWN): "♙",
    (chess.BLACK, chess.KING): "♚",
    (chess.BLACK, chess.QUEEN): "♛",
    (chess.BLACK, chess.ROOK): "♜",
    (chess.BLACK, chess.BISHOP): "♝",
    (chess.BLACK, chess.KNIGHT): "♞",
    (chess.BLACK, chess.PAWN): "♟",
}


@dataclass(slots=True)
class UIAction:
    """Action dispatched by clicking an interactive HUD control."""

    kind: str
    value: object = None


@dataclass(slots=True)
class _Button:
    rect: pygame.Rect
    action: UIAction
    label: str
    active: bool = False
    disabled: bool = False
    accent: bool = False


@dataclass(slots=True)
class UIStateSnapshot:
    """Read-only view state consumed by the HUD renderer."""

    game: GameState
    difficulty: Difficulty
    theme_index: int
    show_hints: bool
    sound_enabled: bool
    auto_flip_pvp: bool
    ai_thinking: bool
    sidebar_open: bool
    show_help: bool
    promotion_pending: tuple[chess.Square, chess.Square, chess.Color] | None
    hover_square: chess.Square | None


class ChessHUD:
    """Draws and handles hit-testing for the pygame-ce HUD overlay."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self._buttons: list[_Button] = []
        self._history_rect = pygame.Rect(0, 0, 0, 0)
        self._history_scroll = 0
        self._max_history_scroll = 0
        self._last_move_count = 0
        self._dirty = True

        # Prefer DejaVu Sans so chess Unicode symbols render crisply without fallback boxes.
        font_path = (
            pygame.font.match_font("dejavusans")
            or pygame.font.match_font("freesans")
            or pygame.font.get_default_font()
        )
        self.font_title = pygame.font.Font(font_path, 20)
        self.font_h2 = pygame.font.Font(font_path, 14)
        self.font_body = pygame.font.Font(font_path, 13)
        self.font_small = pygame.font.Font(font_path, 11)
        self.font_glyph = pygame.font.Font(font_path, 19)
        self.font_promo = pygame.font.Font(font_path, 42)
        self.font_banner = pygame.font.Font(font_path, 22)

    def resize(self, width: int, height: int) -> None:
        """Resize the offscreen HUD surface."""
        if width != self.width or height != self.height:
            self.width = max(1, width)
            self.height = max(1, height)
            self.surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            self._dirty = True

    def mark_dirty(self) -> None:
        """Force HUD redraw on the next frame."""
        self._dirty = True

    def effective_sidebar_width(self, sidebar_open: bool) -> int:
        """Return sidebar width in pixels when open, or 0 when collapsed."""
        return SIDEBAR_WIDTH if sidebar_open and self.width >= 780 else 0

    def point_in_ui(self, x: int, y: int, snap: UIStateSnapshot) -> bool:
        """Return True if screen coordinates `(x, y)` fall over an active UI panel or modal."""
        if snap.promotion_pending is not None or snap.show_help:
            return True
        sb_w = self.effective_sidebar_width(snap.sidebar_open)
        if sb_w > 0 and x >= self.width - sb_w:
            return True
        return any(btn.rect.collidepoint(x, y) for btn in self._buttons)

    def handle_scroll(self, x: int, y: int, dy: int) -> bool:
        """Scroll the move history list if the pointer is over it."""
        if self._history_rect.collidepoint(x, y):
            self._history_scroll = max(
                0, min(self._max_history_scroll, self._history_scroll - dy * 22)
            )
            self._dirty = True
            return True
        return False

    def handle_click(self, x: int, y: int, snap: UIStateSnapshot) -> UIAction | None:
        """Hit-test buttons and modals; returns a `UIAction` or None."""
        for btn in reversed(self._buttons):
            if btn.rect.collidepoint(x, y):
                if btn.disabled:
                    return UIAction("noop")
                return btn.action
        if snap.show_help:
            return UIAction("toggle_help")
        if snap.promotion_pending is not None:
            return UIAction("cancel_promotion")
        return None

    def render_if_needed(
        self,
        snap: UIStateSnapshot,
        mouse_pos: tuple[int, int],
        force: bool = False,
    ) -> tuple[bool, bytes | None]:
        """Redraw HUD surface if dirty or animating; returns `(changed, rgba_bytes)`."""
        # Auto-scroll move history to latest move whenever a new ply is played.
        cur_plies = len(snap.game.move_history)
        if cur_plies != self._last_move_count:
            self._last_move_count = cur_plies
            self._history_scroll = 10_000_000
            self._dirty = True

        if not self._dirty and not force and not snap.ai_thinking:
            return False, None

        self._dirty = False
        self._buttons.clear()
        self.surface.fill((0, 0, 0, 0))

        sb_w = self.effective_sidebar_width(snap.sidebar_open)
        self._draw_viewport_badges(snap, sb_w, mouse_pos)
        if sb_w > 0:
            self._draw_sidebar(snap, sb_w, mouse_pos)
        else:
            self._draw_collapsed_toggle(mouse_pos)

        if snap.promotion_pending is not None:
            self._draw_promotion_modal(snap.promotion_pending[2], mouse_pos)
        elif snap.show_help:
            self._draw_help_modal(mouse_pos)

        return True, pygame.image.tobytes(self.surface, "RGBA", False)

    def _draw_button(
        self,
        rect: pygame.Rect,
        label: str,
        action: UIAction,
        mouse_pos: tuple[int, int],
        active: bool = False,
        disabled: bool = False,
        accent: bool = False,
        font: pygame.font.Font | None = None,
    ) -> None:
        self._buttons.append(
            _Button(rect=rect, action=action, label=label, active=active, disabled=disabled, accent=accent)
        )
        hovered = rect.collidepoint(*mouse_pos) and not disabled
        if disabled:
            bg = (34, 38, 46, 160)
            border = (62, 68, 82, 140)
            fg = (115, 122, 136)
        elif active:
            bg = (45, 134, 184, 235)
            border = (112, 204, 248, 245)
            fg = (248, 252, 255)
        elif accent:
            bg = (184, 124, 38, 235) if not hovered else (212, 146, 48, 245)
            border = (238, 190, 96, 235)
            fg = (255, 250, 240)
        else:
            bg = (48, 54, 68, 215) if not hovered else (68, 77, 96, 235)
            border = (95, 106, 128, 180) if not hovered else (142, 162, 192, 230)
            fg = (230, 234, 242)

        pygame.draw.rect(self.surface, bg, rect, border_radius=7)
        pygame.draw.rect(self.surface, border, rect, width=1, border_radius=7)
        use_font = font or self.font_body
        txt = use_font.render(label, True, fg)
        self.surface.blit(
            txt,
            (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2),
        )

    def _draw_collapsed_toggle(self, mouse_pos: tuple[int, int]) -> None:
        rect = pygame.Rect(self.width - 118, 14, 104, 34)
        self._draw_button(rect, "« Panel", UIAction("toggle_sidebar"), mouse_pos)

    def _draw_viewport_badges(
        self,
        snap: UIStateSnapshot,
        sb_w: int,
        mouse_pos: tuple[int, int],
    ) -> None:
        play_w = self.width - sb_w

        # Top-left square hover / board inspector pill.
        if snap.hover_square is not None:
            sq_name = chess.square_name(snap.hover_square).upper()
            piece = snap.game.board.piece_at(snap.hover_square)
            if piece is not None:
                p_name = chess.piece_name(piece.piece_type).capitalize()
                side_name = "White" if piece.color == chess.WHITE else "Black"
                info = f"{sq_name} · {side_name} {p_name}"
            else:
                info = f"{sq_name}"
            pill_w = max(84, self.font_body.size(info)[0] + 24)
            pill = pygame.Rect(16, 16, pill_w, 30)
            pygame.draw.rect(self.surface, (18, 22, 30, 195), pill, border_radius=15)
            pygame.draw.rect(self.surface, (90, 104, 128, 150), pill, width=1, border_radius=15)
            t = self.font_body.render(info, True, (226, 232, 242))
            self.surface.blit(t, (pill.x + 12, pill.centery - t.get_height() // 2))

        # Bottom-left subtle controls hint bar.
        hint_text = "Click/Drag: Move · Right-Drag / Arrows: Orbit · Scroll: Zoom · F: Flip · ?: Help"
        if play_w >= 540:
            hw = self.font_small.size(hint_text)[0] + 22
            hrect = pygame.Rect(16, self.height - 38, hw, 24)
            pygame.draw.rect(self.surface, (14, 17, 24, 175), hrect, border_radius=12)
            ht = self.font_small.render(hint_text, True, (186, 195, 212))
            self.surface.blit(ht, (hrect.x + 11, hrect.centery - ht.get_height() // 2))

        # Top-center banner when game is over or in check.
        headline, subtitle = snap.game.status_summary()
        if snap.game.is_game_over:
            bw = min(play_w - 40, 390)
            bx = (play_w - bw) // 2
            banner = pygame.Rect(bx, 18, bw, 76)
            pygame.draw.rect(self.surface, (20, 24, 34, 232), banner, border_radius=12)
            pygame.draw.rect(self.surface, (236, 186, 84, 230), banner, width=2, border_radius=12)
            t1 = self.font_title.render(headline, True, (250, 232, 178))
            t2 = self.font_body.render(f"Result {subtitle} — Press N or New Game", True, (205, 212, 226))
            self.surface.blit(t1, (banner.centerx - t1.get_width() // 2, banner.y + 13))
            self.surface.blit(t2, (banner.centerx - t2.get_width() // 2, banner.y + 44))
        elif snap.game.board.is_check():
            bw = 180
            bx = (play_w - bw) // 2
            banner = pygame.Rect(bx, 16, bw, 34)
            pygame.draw.rect(self.surface, (140, 26, 32, 224), banner, border_radius=17)
            pygame.draw.rect(self.surface, (255, 110, 110, 230), banner, width=1, border_radius=17)
            t1 = self.font_h2.render("CHECK!", True, (255, 238, 238))
            self.surface.blit(t1, (banner.centerx - t1.get_width() // 2, banner.centery - t1.get_height() // 2))

        # Quick camera preset strip at bottom-right of 3D play area.
        if play_w >= 420:
            presets = [
                (CameraPreset.THREE_QUARTER, "3D", "1"),
                (CameraPreset.TOP_DOWN, "Top", "2"),
                (CameraPreset.CINEMATIC, "Low", "3"),
            ]
            px = play_w - 178
            py = self.height - 42
            for preset, label, _key in presets:
                r = pygame.Rect(px, py, 52, 26)
                self._draw_button(
                    r,
                    label,
                    UIAction("camera_preset", preset),
                    mouse_pos,
                    font=self.font_small,
                )
                px += 56

    def _draw_sidebar(self, snap: UIStateSnapshot, sb_w: int, mouse_pos: tuple[int, int]) -> None:
        x0 = self.width - sb_w
        panel = pygame.Rect(x0, 0, sb_w, self.height)
        pygame.draw.rect(self.surface, (16, 19, 26, 234), panel)
        pygame.draw.line(self.surface, (76, 86, 108, 175), (x0, 0), (x0, self.height), width=1)

        pad = 16
        inner_w = sb_w - pad * 2
        y = 14

        # Header + Collapse button.
        title = self.font_title.render("3D CHESS", True, (242, 245, 250))
        self.surface.blit(title, (x0 + pad, y + 2))
        self._draw_button(
            pygame.Rect(self.width - pad - 32, y, 32, 26),
            "»",
            UIAction("toggle_sidebar"),
            mouse_pos,
        )
        self._draw_button(
            pygame.Rect(self.width - pad - 68, y, 30, 26),
            "?",
            UIAction("toggle_help"),
            mouse_pos,
        )
        y += 38

        # Turn / Status card.
        card_h = 84
        card = pygame.Rect(x0 + pad, y, inner_w, card_h)
        pygame.draw.rect(self.surface, (27, 32, 44, 235), card, border_radius=10)
        pygame.draw.rect(self.surface, (72, 84, 108, 180), card, width=1, border_radius=10)

        turn_white = snap.game.turn == chess.WHITE
        dot_center = (card.x + 20, card.y + 22)
        pygame.draw.circle(
            self.surface,
            (242, 234, 212) if turn_white else (34, 36, 44),
            dot_center,
            9,
        )
        pygame.draw.circle(self.surface, (170, 178, 196), dot_center, 9, width=1)

        headline, subtitle = snap.game.status_summary()
        h_surf = self.font_h2.render(headline, True, (242, 246, 252))
        self.surface.blit(h_surf, (card.x + 36, card.y + 13))

        if snap.ai_thinking:
            sub_txt = "AI calculating move..."
            sub_col = (108, 208, 246)
        elif snap.game.board.is_check():
            sub_txt = subtitle
            sub_col = (255, 118, 118)
        else:
            sub_txt = subtitle
            sub_col = (166, 176, 196)
        self.surface.blit(self.font_small.render(sub_txt, True, sub_col), (card.x + 36, card.y + 33))

        # Material balance + captured piece count strip.
        bal = snap.game.material_balance()
        if bal > 0:
            bal_str = f"Material: White +{bal}"
        elif bal < 0:
            bal_str = f"Material: Black +{-bal}"
        else:
            bal_str = "Material: Even"
        self.surface.blit(self.font_small.render(bal_str, True, (195, 202, 216)), (card.x + 12, card.y + 58))
        y += card_h + 12

        # Primary 4-button action toolbar.
        bw = (inner_w - 18) // 4
        actions = [
            ("New", UIAction("new_game"), False, True),
            ("Undo", UIAction("undo"), not snap.game.can_undo, False),
            ("Redo", UIAction("redo"), not snap.game.can_redo, False),
            ("Flip", UIAction("flip_camera"), False, False),
        ]
        for idx, (lbl, act, dis, acc) in enumerate(actions):
            self._draw_button(
                pygame.Rect(x0 + pad + idx * (bw + 6), y, bw, 30),
                lbl,
                act,
                mouse_pos,
                disabled=dis,
                accent=acc,
            )
        y += 40

        # Mode selector.
        self.surface.blit(self.font_small.render("GAME MODE", True, (148, 158, 180)), (x0 + pad, y))
        y += 16
        modes = [(GameMode.PVE, "vs AI"), (GameMode.PVP, "2 Players"), (GameMode.EVE, "AI vs AI")]
        mw = (inner_w - 12) // 3
        for idx, (mode, lbl) in enumerate(modes):
            self._draw_button(
                pygame.Rect(x0 + pad + idx * (mw + 6), y, mw, 26),
                lbl,
                UIAction("set_mode", mode),
                mouse_pos,
                active=(snap.game.mode == mode),
                font=self.font_small,
            )
        y += 34

        # Side selector (for PvAI) & Difficulty.
        if snap.game.mode == GameMode.PVE:
            self.surface.blit(self.font_small.render("PLAY AS", True, (148, 158, 180)), (x0 + pad, y))
            y += 16
            sw = (inner_w - 6) // 2
            self._draw_button(
                pygame.Rect(x0 + pad, y, sw, 26),
                "♔ White",
                UIAction("set_side", chess.WHITE),
                mouse_pos,
                active=(snap.game.human_color == chess.WHITE),
                font=self.font_small,
            )
            self._draw_button(
                pygame.Rect(x0 + pad + sw + 6, y, sw, 26),
                "♚ Black",
                UIAction("set_side", chess.BLACK),
                mouse_pos,
                active=(snap.game.human_color == chess.BLACK),
                font=self.font_small,
            )
            y += 34

        if snap.game.mode in (GameMode.PVE, GameMode.EVE):
            self.surface.blit(self.font_small.render("AI STRENGTH", True, (148, 158, 180)), (x0 + pad, y))
            y += 16
            dw = (inner_w - 12) // 3
            for idx, diff in enumerate((Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD)):
                self._draw_button(
                    pygame.Rect(x0 + pad + idx * (dw + 6), y, dw, 26),
                    diff.value,
                    UIAction("set_difficulty", diff),
                    mouse_pos,
                    active=(snap.difficulty == diff),
                    font=self.font_small,
                )
            y += 34

        # Theme switcher.
        self.surface.blit(self.font_small.render("BOARD THEME", True, (148, 158, 180)), (x0 + pad, y))
        y += 16
        tw = (inner_w - 12) // 3
        for idx, th in enumerate(THEMES):
            self._draw_button(
                pygame.Rect(x0 + pad + idx * (tw + 6), y, tw, 26),
                th.short_name,
                UIAction("set_theme", idx),
                mouse_pos,
                active=(snap.theme_index == idx),
                font=self.font_small,
            )
        y += 34

        # Feature toggles row.
        t_items = [
            ("Hints", UIAction("toggle_hints"), snap.show_hints),
            ("Sound", UIAction("toggle_sound"), snap.sound_enabled),
            ("Auto-Flip", UIAction("toggle_auto_flip"), snap.auto_flip_pvp),
        ]
        for idx, (lbl, act, on) in enumerate(t_items):
            self._draw_button(
                pygame.Rect(x0 + pad + idx * (tw + 6), y, tw, 25),
                f"{lbl}: {'On' if on else 'Off'}",
                act,
                mouse_pos,
                active=on,
                font=self.font_small,
            )
        y += 34

        # Captured pieces summary strip.
        cap_box = pygame.Rect(x0 + pad, y, inner_w, 46)
        pygame.draw.rect(self.surface, (23, 27, 37, 220), cap_box, border_radius=8)
        pygame.draw.rect(self.surface, (62, 72, 92, 160), cap_box, width=1, border_radius=8)
        w_caps = "".join(UNICODE_PIECES[(chess.WHITE, p.piece_type)] for p in snap.game.captured_pieces(chess.WHITE))
        b_caps = "".join(UNICODE_PIECES[(chess.BLACK, p.piece_type)] for p in snap.game.captured_pieces(chess.BLACK))
        self.surface.blit(
            self.font_glyph.render(f"W lost: {w_caps or '—'}", True, (220, 214, 195)),
            (cap_box.x + 8, cap_box.y + 4),
        )
        self.surface.blit(
            self.font_glyph.render(f"B lost: {b_caps or '—'}", True, (166, 178, 198)),
            (cap_box.x + 8, cap_box.y + 23),
        )
        y += 54

        # Bottom Resign button reserved at bottom; move history fills remaining height.
        bottom_h = 38
        hist_h = max(72, self.height - y - bottom_h - 16)
        self.surface.blit(self.font_small.render("MOVE HISTORY", True, (148, 158, 180)), (x0 + pad, y))
        y += 16
        self._history_rect = pygame.Rect(x0 + pad, y, inner_w, hist_h - 16)
        pygame.draw.rect(self.surface, (22, 26, 35, 225), self._history_rect, border_radius=8)
        pygame.draw.rect(self.surface, (62, 72, 92, 160), self._history_rect, width=1, border_radius=8)

        pairs = snap.game.move_pairs()
        row_h = 21
        content_h = len(pairs) * row_h + 8
        self._max_history_scroll = max(0, content_h - self._history_rect.height)
        self._history_scroll = max(0, min(self._max_history_scroll, self._history_scroll))

        prev_clip = self.surface.get_clip()
        self.surface.set_clip(self._history_rect.inflate(-4, -4))
        if not pairs:
            empty = self.font_small.render("No moves played yet", True, (118, 126, 144))
            self.surface.blit(empty, (self._history_rect.x + 12, self._history_rect.y + 12))
        else:
            for idx, (mnum, w_san, b_san) in enumerate(pairs):
                ry = self._history_rect.y + 6 + idx * row_h - self._history_scroll
                if ry + row_h < self._history_rect.y or ry > self._history_rect.bottom:
                    continue
                is_last = idx == len(pairs) - 1
                if is_last:
                    hl = pygame.Rect(self._history_rect.x + 4, ry - 1, self._history_rect.width - 8, row_h)
                    pygame.draw.rect(self.surface, (46, 78, 112, 130), hl, border_radius=4)
                num_s = self.font_small.render(f"{mnum}.", True, (132, 142, 162))
                w_s = self.font_body.render(w_san, True, (240, 242, 248))
                b_s = self.font_body.render(b_san, True, (200, 208, 224))
                self.surface.blit(num_s, (self._history_rect.x + 10, ry + 2))
                self.surface.blit(w_s, (self._history_rect.x + 46, ry))
                self.surface.blit(b_s, (self._history_rect.x + 150, ry))
        self.surface.set_clip(prev_clip)

        # Bottom utility bar (Resign).
        btn_y = self.height - 42
        self._draw_button(
            pygame.Rect(x0 + pad, btn_y, inner_w, 28),
            "Resign Game",
            UIAction("resign"),
            mouse_pos,
            disabled=snap.game.is_game_over,
        )

    def _draw_promotion_modal(self, color: chess.Color, mouse_pos: tuple[int, int]) -> None:
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((6, 8, 12, 165))
        self.surface.blit(overlay, (0, 0))

        mw, mh = 360, 175
        mx = (self.width - mw) // 2
        my = (self.height - mh) // 2
        card = pygame.Rect(mx, my, mw, mh)
        pygame.draw.rect(self.surface, (24, 29, 40, 248), card, border_radius=14)
        pygame.draw.rect(self.surface, (232, 186, 94, 230), card, width=2, border_radius=14)

        title = self.font_title.render("Choose Promotion Piece", True, (246, 248, 252))
        self.surface.blit(title, (card.centerx - title.get_width() // 2, card.y + 16))

        choices = [
            (chess.QUEEN, "Queen"),
            (chess.ROOK, "Rook"),
            (chess.BISHOP, "Bishop"),
            (chess.KNIGHT, "Knight"),
        ]
        bw = 74
        gap = 10
        start_x = card.x + (mw - (bw * 4 + gap * 3)) // 2
        for idx, (ptype, name) in enumerate(choices):
            r = pygame.Rect(start_x + idx * (bw + gap), card.y + 56, bw, 92)
            glyph = UNICODE_PIECES[(color, ptype)]
            self._draw_button(
                r,
                glyph,
                UIAction("promote", ptype),
                mouse_pos,
                font=self.font_promo,
            )
            lbl = self.font_small.render(name, True, (206, 214, 228))
            self.surface.blit(lbl, (r.centerx - lbl.get_width() // 2, r.bottom - 18))

    def _draw_help_modal(self, mouse_pos: tuple[int, int]) -> None:
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((6, 8, 12, 175))
        self.surface.blit(overlay, (0, 0))

        mw, mh = 460, 360
        card = pygame.Rect((self.width - mw) // 2, (self.height - mh) // 2, mw, mh)
        pygame.draw.rect(self.surface, (22, 27, 38, 248), card, border_radius=14)
        pygame.draw.rect(self.surface, (112, 186, 236, 220), card, width=2, border_radius=14)

        title = self.font_title.render("3D Chess — Controls & Shortcuts", True, (246, 248, 252))
        self.surface.blit(title, (card.x + 24, card.y + 18))

        rows = [
            ("Left Click / Drag", "Select and move pieces (drag-and-drop supported)"),
            ("Right-Drag / Arrows", "Orbit 3D camera smoothly around the board"),
            ("Mouse Wheel", "Zoom camera in and out"),
            ("F", "Flip camera 180° to opposite side"),
            ("1 / 2 / 3", "Camera presets (3D / Top-Down / Low Cinematic)"),
            ("Z  /  Y", "Undo move / Redo move"),
            ("H", "Toggle legal move indicators"),
            ("T", "Cycle board & piece themes (Wood / Marble / Obsidian)"),
            ("M", "Mute or unmute sound effects"),
            ("Tab", "Collapse or expand side panel"),
            ("N", "Start a new game"),
            ("Esc / ?", "Deselect or close this help dialog"),
        ]
        ry = card.y + 56
        for key, desc in rows:
            ks = self.font_h2.render(key, True, (132, 206, 248))
            ds = self.font_small.render(desc, True, (214, 220, 232))
            self.surface.blit(ks, (card.x + 24, ry))
            self.surface.blit(ds, (card.x + 178, ry + 2))
            ry += 22

        close_r = pygame.Rect(card.centerx - 55, card.bottom - 42, 110, 28)
        self._draw_button(close_r, "Close", UIAction("toggle_help"), mouse_pos, accent=True)
