
"""Verify SQLite persistence in the integrated Stage 11 graph."""

import argparse
from pathlib import Path
from unittest.mock import patch

import verify_stage11_sqlite as baseline

from app.stage11_integrated_graph import (
    build_stage11_integrated_graph,
)


# Use a separate database and thread for the integrated test.
baseline.DB_PATH = Path(
    "eval/stage11_integrated_sqlite_smoke.db"
)

baseline.THREAD_ID = "stage11-integrated-sqlite-test"

baseline.CONFIG = {
    "configurable": {
        "thread_id": baseline.THREAD_ID,
    },
    "recursion_limit": 40,
}


def make_integrated_test_graph(saver):
    """Build the integrated graph without external LLM calls."""
    with (
        patch(
            "app.stage11_integrated_graph.stage11_agent",
            new=baseline.fake_agent,
        ),
        patch(
            "app.stage11_integrated_graph.load_profile",
            new=lambda state: {"profile": {}},
        ),
        patch(
            "app.stage11_integrated_graph.remember",
            new=lambda state: {},
        ),
    ):
        return build_stage11_integrated_graph(
            checkpointer=saver
        )


# Reuse the existing pause/resume assertions.
baseline.make_graph = make_integrated_test_graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["pause", "resume"],
    )
    args = parser.parse_args()

    if args.mode == "pause":
        baseline.pause_test()
    else:
        baseline.resume_test()
