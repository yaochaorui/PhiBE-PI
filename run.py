"""Reproduce the journal experiments, check their results and render the figures."""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
EXPERIMENTS = {
    "smooth": "smooth_disk_performance",
    "features": "disk_feature_scan",
    "lqr": "lqr_first_order",
    "cartpole": "cartpole_smooth",
    "stability": "cartpole_stability",
}
FIGURES = {
    "coverage": "action-coverage",
    "smooth": "smooth_control_performance",
    "features": "feature-misspecification",
    "lqr": "lqr_pi_scaling",
    "cartpole": "cartpole-smooth-frequency-row",
}


def render(name, data, figures):
    import matplotlib

    matplotlib.use("Agg")
    figures.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        module = importlib.import_module(f"plot_{name}")
        if name == "coverage":
            module.plot(figures)
        else:
            module.plot(data, figures)
    for ext, signature in (("pdf", b"%PDF-"), ("png", b"\x89PNG")):
        path = figures / f"{FIGURES[name]}.{ext}"
        if not path.is_file() or not path.read_bytes().startswith(signature):
            raise ValueError(f"Invalid figure {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=[*FIGURES, "stability"],
        help="Run a single figure or the preliminary stability scan.",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs", help="Directory for new results."
    )
    parser.add_argument("--workers", type=int, default=2, help="Number of CartPole seed workers.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--figures-only", action="store_true", help="Plot archived paper data without simulation."
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Check and replot a completed run from the output directory.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a regular Python interpreter without -O so numerical checks run.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.only == "stability" and args.figures_only:
        parser.error("The preliminary scan produces numerical results only.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".mpl"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output / ".cache"))
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    from validate import validate

    names = [args.only] if args.only else list(FIGURES)
    figures = output / ("reference_figures" if args.figures_only else "figures")
    started = time.perf_counter()
    for name in names:
        print(f"\n[{name}]", flush=True)
        if name == "coverage":
            render(name, None, figures)
            continue
        folder = output / name
        reference = json.loads((ROOT / "reference" / f"{name}.json").read_text(encoding="utf-8"))
        if args.figures_only:
            print("Drawing archived results.")
            data = reference
        else:
            if not args.verify_only:
                module = importlib.import_module(EXPERIMENTS[name])
                kwargs = dict(workers=args.workers) if name in ("cartpole", "stability") else {}
                module.run(folder, **kwargs)
            data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            report = validate(name, data, reference, folder)
            (folder / "validation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(f"Checks passed. Results in {folder}", flush=True)
        if name in FIGURES:
            render(name, data, figures)
    if args.only != "stability":
        print(f"Figures in {figures}")
    print(f"Completed in {time.perf_counter() - started:.1f} seconds.")


if __name__ == "__main__":
    main()
