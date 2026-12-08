# 3D Chess — Staunton Edition

An interactive Python 3D Chess game built with **ModernGL** (OpenGL 3.3 Core), **pygame-ce**, and **python-chess**, featuring sculpted 3D Staunton pieces, real-time PCF soft shadows, procedural inlaid wood/marble/slate textures, synthesized wooden sound effects, and a multi-difficulty Alpha-Beta AI opponent.

## Features

- **Real-time 3D OpenGL Renderer**
  - Procedural 3D Staunton chess pieces (Pawn, Rook with battlements, sculpted Knight with arched neck/muzzle/ears, Bishop with mitre cleft, Queen with pointed coronet, King with Latin Cross).
  - `2048×2048` directional shadow map with 3×3 PCF soft shadows, 3-point studio lighting, Blinn-Phong speculars, and Fresnel rim illumination.
  - Three curated themes: **Classic Staunton Wood**, **Royal Marble**, and **Obsidian & Gold**.
  - Engraved algebraic coordinates (`A–H`, `1–8`), captured-piece felt side trays, smooth parabolic piece animations (including castling rook glides and Knight leaps), and glowing legal move / capture / check indicators.
- **Complete FIDE Rules & Game Modes**
  - **Human vs AI** (play as White or Black), **Human vs Human** (with optional auto-flip camera), and **AI vs AI** spectator mode.
  - Full FIDE rules via `python-chess`: castling, en passant, pawn promotion dialog (Q/R/B/N), threefold repetition, 50-move rule, insufficient material, stalemate, checkmate, and resignation.
  - Undo / Redo (turn-aware in PvAI mode), scrollable SAN move history, and material balance tracking.
- **Built-in Alpha-Beta AI (`Easy`, `Medium`, `Hard`)**
  - Negamax + Alpha-Beta pruning, Principal Variation Search, quiescence capture search, Zobrist transposition table, MVV-LVA move ordering, killer move heuristic, opening book variety, and tapered midgame/endgame Piece-Square Tables.
  - Runs asynchronously on a worker thread so 3D camera orbiting and animations remain responsive.
- **Synthesized Procedural Audio**
  - In-memory NumPy acoustic sound synthesis for piece taps, captures, castling, checks, and game over (toggleable with `M` or HUD button).

## Setup & Running

```bash
# Activate the virtual environment (or create one and install requirements)
source .venv/bin/activate
python main.py
```

Or run directly with the virtual environment interpreter:

```bash
.venv/bin/python main.py
```

Optional window size flags:

```bash
.venv/bin/python main.py --width 1440 --height 900
```

## Controls

| Input | Action |
|---|---|
| **Left-Click / Drag** | Select and move pieces (click-to-move or drag-and-drop) |
| **Right-Drag / Middle-Drag / Arrow Keys / WASD** | Orbit 3D camera around the board |
| **Mouse Wheel** | Zoom in/out (or scroll move history when over panel) |
| **F** | Flip camera 180° to the opposite side |
| **1 / 2 / 3** | Camera presets (`3D View` / `Top View` / `Low View`) |
| **Z / Y** | Undo / Redo move |
| **H** | Toggle legal move highlights |
| **T** | Cycle visual theme (`Wood` / `Marble` / `Obsidian`) |
| **M** | Mute / unmute sound effects |
| **Tab** | Collapse / expand right-side HUD panel |
| **N** | Start a new game |
| **? / F1** | Toggle controls & help overlay |
| **Esc** | Deselect piece or close modal |

## Running Tests

```bash
.venv/bin/pytest -v
```
