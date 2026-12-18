"""Retrieves an experiment's benchmark metrics (Day 23 brief requirement)
by reusing Day 22's `dashboard.loaders` -- the one module in this project
that already parses every benchmarking report schema into None-safe typed
views. This keeps parsing logic in one place instead of duplicating it
here; see dashboard/loaders.py's own docstring for why it alone touches
those schemas.
"""

from __future__ import annotations

from inference_optimizer.dashboard import loaders
from inference_optimizer.experiment_api.schemas import ExperimentRecord, ExperimentType

_LOADERS: dict[ExperimentType, str] = {
    "baseline": "run",
    "quantization": "quantization",
    "load_test": "load_test",
    "simulator": "simulator",
    "evaluation": "eval",
    "reliability": "reliability",
    "optimizer": "optimizer",
}
# "batching" and "context_length" have no dashboard loader (Day 22 covered
# the brief's ten sections, which didn't include those report shapes) --
# get_metrics reports them as unavailable with that reason, never guesses
# a parser for them.


def get_metrics(record: ExperimentRecord) -> tuple[bool, str | None, dict[str, object]]:
    """Returns (available, reason_if_unavailable, metrics_dict)."""
    if record.status != "completed":
        return False, f"experiment status is {record.status!r}, not completed", {}
    if record.report_path is None:
        return False, "no report file was found after this experiment completed", {}

    loader_name = _LOADERS.get(record.experiment_type)
    if loader_name is None:
        return (
            False,
            f"no dashboard loader exists for experiment_type={record.experiment_type!r}",
            {},
        )

    if loader_name == "run":
        run = loaders.load_run(record.report_path)
        if run is None:
            return False, "report file could not be parsed", {}
        return True, None, {"kpis": run.kpis().model_dump(), "status": run.status}

    if loader_name == "quantization":
        rows = loaders.load_quantization(record.report_path)
        return True, None, {"rows": [row.model_dump() for row in rows]}

    if loader_name == "load_test":
        points = loaders.load_load_test(record.report_path)
        return True, None, {"points": [p.model_dump() for p in points]}

    if loader_name == "simulator":
        points = loaders.load_simulator(record.report_path)
        return True, None, {"points": [p.model_dump() for p in points]}

    if loader_name == "eval":
        eval_points = loaders.load_eval(record.report_path)
        return True, None, {"points": [p.model_dump() for p in eval_points]}

    if loader_name == "reliability":
        points = loaders.load_reliability(record.report_path)
        return True, None, {"points": [p.model_dump() for p in points]}

    if loader_name == "optimizer":
        pareto, recommended_id = loaders.load_optimizer(record.report_path)
        return (
            True,
            None,
            {
                "pareto_frontier": [p.model_dump() for p in pareto],
                "recommended_candidate_id": recommended_id,
            },
        )

    return False, "unreachable loader dispatch", {}
