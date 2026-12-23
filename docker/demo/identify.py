"""Run the authors' RunExperiments.py (20 objects, 4 noise levels, HPS/OLS/GEO).

The authors' program is executed unmodified in a scratch copy, so that their
stored Experiments/results.pkl is not overwritten. With --noise paper, the two
wrench values that differ from Table III of the paper (high noise: 0.33 N and
0.0067 Nm instead of 0.2 N and 0.01 Nm) are changed in the scratch copy.
With --algorithms and --levels, the lists of algorithms and noise levels are
changed in the scratch copy.
"""
import argparse
import os
import pickle
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(os.environ.get("REPO_DIR", ROOT)) / "inertial-parameters-identification"
DATA = Path(os.environ.get("REPO_DIR", ROOT)) / "data"

CODE_NOISE = "'High': [0.2, 0.01]"
PAPER_NOISE = "'High': [0.33, 0.0067]"
CODE_LEVELS = "noise_scenarios = ['No', 'Low', 'Mod', 'High']"
CODE_ALGOS = "algorithms_to_test = ['HPS', 'OLS', 'GEO']"


def sensor_to_grasp_transform():
    """Recover the pose of the TCP in the sensor frame from the recorded data.

    The authors keep it in a private with-respect-to database ('trajsim'). The
    object is grasped at its grasp frame, which is the TCP, so that
    X_ST = inv(X_WS) X_WM X_MG holds at every time step.
    """
    import yaml

    poses = []
    for path in sorted((DATA / "Simulations").glob("*.pkl")):
        name = path.stem.replace("_", " ")
        text = (DATA / "Workshop Tools Dataset" / name / "Inertia.yaml").read_text()
        grasp = np.array(yaml.safe_load(text)["OBJECT"]["GRASP_WRT_MESH"])
        with open(path, "rb") as stream:
            records = pickle.load(stream)
        for rec in records[::50]:
            poses.append(np.linalg.inv(rec.ft_pose.A) @ rec.object_pose.A @ grasp)
    poses = np.array(poses)
    spread = float(np.abs(poses - poses[0]).max())
    if spread > 1e-6:
        raise RuntimeError("the TCP pose is not constant: spread %g" % spread)
    mean = np.round(poses.mean(axis=0), 9) + 0.0
    print("TCP in sensor frame, from %d samples (spread %.1e):" % (len(poses), spread))
    print(mean)
    return mean


def record_exact_com_errors():
    """Also keep the centre-of-mass error before its conversion to an integer.

    CentreOfMassErrorMetric stores its percentages in an integer array, so that
    each of them is rounded down. The authors' value is left as it is.
    """
    from InertialParametersEstimation import Estimator

    exact = []
    original = Estimator.CentreOfMassErrorMetric

    def metric(self, estimated, true, box):
        exact.append(float(np.mean(100 * np.abs(estimated - true) / np.abs(box))))
        return original(self, estimated, true, box)

    Estimator.CentreOfMassErrorMetric = metric
    return exact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--segmentations", default=str(DATA / "Segmentations"))
    parser.add_argument("--noise", choices=["code", "paper"], default="code")
    parser.add_argument("--algorithms", default="HPS,OLS,GEO")
    parser.add_argument("--levels", default="No,Low,Mod,High")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(CODE))
    import with_respect_to

    transform = sensor_to_grasp_transform()
    database = with_respect_to.DbConnector()
    try:
        stored = database.In("trajsim").Get("tcp").Wrt("ft-sensor").Ei("ft-sensor")
        if not np.allclose(stored, transform):
            raise ValueError("another transform is already in the database")
    except RuntimeError:  # first run: the frame does not exist yet
        database.In("trajsim").Set("tcp").Wrt("ft-sensor").Ei("ft-sensor").As(transform)

    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "inertial-parameters-identification"
        work.mkdir()
        (Path(scratch) / "data").mkdir()
        for folder in ("Simulations", "Workshop Tools Dataset"):
            os.symlink(DATA / folder, Path(scratch) / "data" / folder)
        os.symlink(Path(args.segmentations).resolve(), Path(scratch) / "data" / "Segmentations")
        source = (CODE / "RunExperiments.py").read_text()
        for old, new in (
            (CODE_NOISE, PAPER_NOISE if args.noise == "paper" else CODE_NOISE),
            (CODE_LEVELS, "noise_scenarios = %r" % args.levels.split(",")),
            (CODE_ALGOS, "algorithms_to_test = %r" % args.algorithms.split(",")),
        ):
            if source.count(old) != 1:
                raise RuntimeError("unexpected RunExperiments.py")
            source = source.replace(old, new)
        (work / "RunExperiments.py").write_text(source)
        os.chdir(work)
        exact = record_exact_com_errors()
        np.random.seed(args.seed)
        runpy.run_path("RunExperiments.py", run_name="__main__")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(work / "Experiments" / "results.pkl", "rb") as stream:
            rows = pickle.load(stream)
        with open(args.output, "wb") as stream:
            pickle.dump({"rows": rows, "exact_com": exact}, stream)

    import mosek

    print("Optimal solutions of Clarabel per (tolerance, regularisation):", mosek.SOLVES)


if __name__ == "__main__":
    main()
