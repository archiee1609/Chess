"""Entry point for the Python 3D Chess game."""

from __future__ import annotations

import argparse

from chess3d.app import Chess3DApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Python 3D Chess (Staunton Edition)")
    parser.add_argument("--width", type=int, default=1320, help="Initial window width in pixels")
    parser.add_argument("--height", type=int, default=840, help="Initial window height in pixels")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = Chess3DApp(width=args.width, height=args.height)
    app.run()


if __name__ == "__main__":
    main()
