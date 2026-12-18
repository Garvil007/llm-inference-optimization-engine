"""Day 23 experiment management API: separate FastAPI service managing
benchmark experiments as single-host subprocess jobs. See app.py and
docs/experiment_api.md.
"""

from inference_optimizer.experiment_api.app import create_experiment_api

__all__ = ["create_experiment_api"]
