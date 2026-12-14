"""Named, reproducible experiments: `pep run <name> [--set key=value ...]`.

Every experiment is a function taking keyword params and an output directory;
it writes its artifacts (forecasts, metrics.json, config.json) there and
returns the metrics dict. Artifact layout: runs/<name>-<UTC timestamp>/.
"""

import json
from datetime import UTC, datetime
from pathlib import Path


def _qnn_run(**params) -> dict:
    # torch is the optional "nn" extra: import only when this experiment runs
    from pred_el_prices.experiments import qnn_de

    return qnn_de.run(**params)


def _qnn_tune(**params) -> dict:
    from pred_el_prices.experiments import qnn_tune

    return qnn_tune.run(**params)


def _qnn_replay(**params) -> dict:
    from pred_el_prices.experiments import qnn_replay

    return qnn_replay.run(**params)


def _t0_offset(**params) -> dict:
    from pred_el_prices.experiments import t0_offset

    return t0_offset.run(**params)


def run(name: str, params: dict, runs_root: Path = Path("runs")) -> dict:
    from pred_el_prices.experiments import lear_de, lear_gbm_de, load_de, res_de

    registry = {
        "lear-de": lear_de.run,
        "lear-gbm-de": lear_gbm_de.run,
        "qnn-de": _qnn_run,
        "qnn-tune": _qnn_tune,
        "qnn-replay": _qnn_replay,
        "t0-offset": _t0_offset,
        "res-de": res_de.run,
        "load-de": load_de.run,
    }
    if name not in registry:
        raise SystemExit(f"unknown experiment {name!r}; available: {sorted(registry)}")

    out_dir = runs_root / f"{name}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"experiment": name, **params}, indent=2))

    metrics = registry[name](out_dir=out_dir, **params)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"artifacts: {out_dir}")
    print(json.dumps(metrics, indent=2))
    return metrics
