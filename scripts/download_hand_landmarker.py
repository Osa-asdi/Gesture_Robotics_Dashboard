"""Verify the local MediaPipe Hand Landmarker asset without using the network."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
except ImportError:
    pass


def main() -> None:
    configured = os.getenv("HAND_LANDMARKER_PATH", "").strip()
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        candidates = [ROOT_DIR / "hand_landmarker.task"]

    path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), candidates[0].resolve())
    if not path.is_file() or path.stat().st_size < 1_000_000:
        raise SystemExit(
            "MediaPipe Hand Landmarker asset is missing or incomplete.\n"
            f"Expected a local file at: {path}\n"
            "Place hand_landmarker.task in the application folder or set "
            "HAND_LANDMARKER_PATH in .env. This helper never connects to the internet."
        )
    print(f"Local MediaPipe Hand Landmarker asset is ready: {path}")
    print("Offline check complete; no network request was made.")


if __name__ == "__main__":
    main()
