"""Entry point for Agri-Data ML API application.

This module serves as the main entry point for running the application
via 'python -m agri_data' or 'python main.py'.
"""

import sys
from pathlib import Path

src_path = Path(__file__).parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

import uvicorn  # noqa: E402

from config import api_config  # noqa: E402
from logging_config import setup_logging  # noqa: E402


def main():
    """Run the Agri-Data ML API server."""
    setup_logging()

    uvicorn.run(
        "app:app",
        host=api_config.host,
        port=api_config.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
