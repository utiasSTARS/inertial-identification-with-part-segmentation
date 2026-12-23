"""Compare the results of identify.py and segment.py with Tables I, II and IV."""
import argparse
import os
import pickle
import re
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
NOISES = ["No", "Low", "Mod", "High"]
ALGOS = ["OLS", "GEO", "HPS"]
# Table IV: consistent (%), mass, centre of mass, inertia (%), Riemannian distance.
# "<0.1" is written 0.0, ">500" inf and "N/A" nan.
INF, NAN = float("inf"), float("nan")
TABLE4 = {
    ("No", "OLS"): (100, 0.0, 0.0, 0.09, 0.03),
    ("No", "GEO"): (100, 0.0, 1.35, 53.22, 1.14),
    ("No", "HPS"): (100, 0.27, 0.1, 10.28, 0.72),
    ("Low", "OLS"): (14, 0.19, 2.13, INF, NAN),
    ("Low", "GEO"): (100, 0.18, 1.34, 52.79, 1.14),
    ("Low", "HPS"): (100, 0.40, 0.32, 11.12, 0.74),
    ("Mod", "OLS"): (4.5, 0.36, 5.33, INF, NAN),
    ("Mod", "GEO"): (100, 0.35, 1.37, 51.73, 1.14),
    ("Mod", "HPS"): (100, 0.74, 0.48, 11.81, 0.77),
    ("High", "OLS"): (2, 0.69, 10.11, INF, NAN),
    ("High", "GEO"): (100, 0.64, 1.58, 48.49, 1.13),
    ("High", "HPS"): (100, 2.79, 1.07, 15.00, 0.87),
}
# Table II: undersegmentation error (USE).
TABLE2 = {
    "Allen_Key": 0, "Box_Wrench": 0, "Measuring_Tape": 0, "Ruler": 0,
    "Screwdriver": 0.013, "Nut_Screwdriver": 0.002, "Rubber_Mallet": 0.011,
    "Bent_Jaw_Pliers": 0.176, "Machinist_Hammer": 0.018, "Pliers": 0.123,
    "C_Clamp": 0.103, "Adjustable_Wrench": 0.117, "Hammer": 0.08, "File": 0.057,
    "Socket_Wrench": 0.141, "Hacksaw": 0.129, "Clamp": 0.259, "Vise_Grip": 0.158,
    "Electronic_Caliper": 0.42, "Vise_Clamp": 0.296,
}


def load(paths):
    """Mean over objects of every seed: {(noise, algo): array(seeds, 6)}."""
    out = {}
    for path in paths:
        with open(path, "rb") as stream:
            data = pickle.load(stream)
        rows = data["rows"] if isinstance(data, dict) else data
        exact = data["exact_com"] if isinstance(data, dict) else [NAN] * len(rows)
        groups = {}
        for row, com in zip(rows, exact):
            consistent = row[3] != -1
            groups.setdefault((row[2], row[1]), []).append(
                [100.0 * consistent, *row[4], np.real(row[3]) if consistent else NAN, com])
        for key, values in groups.items():
            if len(values) != 20:
                raise RuntimeError("expected 20 objects")
            out.setdefault(key, []).append(np.mean(values, axis=0))
    return {key: np.array(values) for key, values in out.items()}


def close(value, reference, relative, absolute):
    return abs(value - reference) <= max(relative * abs(reference), absolute)


def check_row(key, mean):
    noise, algo = key
    paper = TABLE4[key]
    if noise == "No":
        return all(close(v, r, 0.05, 0.05) for v, r in zip(mean[:5], paper))
    checks = [close(v, r, 0.25, 0.3) for v, r in zip(mean[1:3], paper[1:3])]
    if algo == "OLS":
        return all(checks + [mean[0] <= 20, mean[3] > 500])
    return all(checks + [mean[0] == 100, close(mean[3], paper[3], 0.25, 0.3),
                         close(mean[4], paper[4], 0.25, 0.05)])


def ranking(means):
    """HPS best in centre of mass, inertia and Riemannian distance with noise."""
    ok = True
    for noise in NOISES[1:]:
        for column in (2, 3, 4):
            others = [means[(noise, a)][column] for a in ("OLS", "GEO") if (noise, a) in means]
            others = [v for v in others if np.isfinite(v)]
            ok = ok and means[(noise, "HPS")][column] < min(others)
    return ok


def table4(paths, title):
    results = load(paths)
    print("\n%s (%d seed(s); mean over 20 objects, then over seeds)" % (title, len(paths)))
    print("noise algo |   Cons.     e_m      e_C      e_J   e_Rie | e_C not rounded | paper")
    means, passed = {}, {}
    for noise in NOISES:
        for algo in ALGOS:
            key = (noise, algo)
            if key not in results:
                continue
            means[key] = mean = results[key].mean(axis=0)
            passed[key] = check_row(key, mean)
            print("%-5s %-4s | %7.1f %7.2f %8.2f %8.2f %7.2f | %15.2f | %s  %s" % (
                noise, algo, *mean, TABLE4[key], "ok" if passed[key] else "DIFFERENT"))
            if len(paths) > 1:
                std = results[key].std(axis=0, ddof=1)
                print("           | %7.1f %7.2f %8.2f %8.2f %7.2f | %15.2f | std over seeds" % tuple(std))
    return means, passed


def read_cloud(path, *fields):
    """Small reader for the ASCII PLY files of the repository."""
    names, count = [], 0
    with open(path) as stream:
        for line in stream:
            words = line.split()
            if words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif words[0] == "property":
                names.append(words[2])
            elif words[0] == "end_header":
                break
        table = np.loadtxt(stream, max_rows=count)
    return [table[:, [names.index(f) for f in field.split()]] for field in fields]


def segmentation_errors(truth_path, path):
    from scipy.spatial import cKDTree

    points, truth = read_cloud(truth_path, "x y z", "segmentation")
    centroids, parts = read_cloud(path, "x y z", "segmentation")
    nearest = parts[cKDTree(centroids).query(points)[1], 0]
    truth_ids, i = np.unique(truth[:, 0], return_inverse=True)
    part_ids, j = np.unique(nearest, return_inverse=True)
    table = np.zeros((len(truth_ids), len(part_ids)))
    np.add.at(table, (i, j), 1)
    total = table.sum()
    use = 1 - table.max(axis=0).sum() / total
    rows, columns = table.sum(axis=1, keepdims=True), table.sum(axis=0, keepdims=True)
    gce = min((table * (rows - table) / rows).sum(), (table * (columns - table) / columns).sum()) / total
    return use, gce, len(np.unique(parts)), len(parts)


def table2(folder):
    print("\nSegmentation, %d objects: USE and GCE on the 2000 labelled points of each cloud" % len(TABLE2))
    print("%-19s | paper USE | stored USE GCE parts tets | rerun USE GCE parts tets" % "object")
    rows = []
    for name, paper in TABLE2.items():
        truth = DATA / "Workshop Tools Dataset" / name.replace("_", " ") / "point-cloud.ply"
        stored = segmentation_errors(truth, DATA / "Segmentations" / name / (name + ".ply"))
        new = segmentation_errors(truth, Path(folder) / name / (name + ".ply"))
        rows.append((paper, *stored, *new))
        print("%-19s |   %.3f   | %.3f %.3f %d %5d       | %.3f %.3f %d %5d" % (name, *rows[-1]))
    rows = np.array(rows)
    print("%-19s |   %.3f   | %.3f %.3f               | %.3f %.3f" % (
        "mean", *rows.mean(axis=0)[[0, 1, 2, 5, 6]]))
    return rows


def times(path):
    """Seconds per object printed by the authors' program."""
    text = Path(path).read_text()
    return np.array([float(v) for v in re.findall(r"Total time is ([\d.]+) seconds", text)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stored", nargs="+", required=True, help="results with the stored segmentations")
    parser.add_argument("--rerun", nargs="+", required=True, help="results with the new segmentations")
    parser.add_argument("--segmentations", required=True)
    parser.add_argument("--log-warm", required=True)
    parser.add_argument("--log-plain", required=True)
    args = parser.parse_args()

    verdict = {}
    means, passed = table4(args.stored, "Table IV, authors' stored segmentations")
    verdict["A1 noiseless values"] = all(v for k, v in passed.items() if k[0] == "No")
    verdict["A2 values with noise"] = all(v for k, v in passed.items() if k[0] != "No")
    verdict["A3 ranking"] = ranking(means)

    rows = table2(args.segmentations)
    verdict["B1 20 objects, at most 4 parts"] = len(rows) == 20 and rows[:, 7].max() <= 4
    verdict["B2 mean USE"] = abs(rows[:, 5].mean() - rows[:, 0].mean()) <= 0.03
    warm, plain = times(args.log_warm), times(args.log_plain)
    # The plain variant also computes supervoxels that it does not use: subtract them.
    unused = np.array([float(v) for v in re.findall(
        r"Producing supervoxels took ([\d.]+) seconds", Path(args.log_plain).read_text())])
    plain = plain - unused[:len(plain)]
    print("\nTime per object: HTC %.2f s (std %.2f), with initial clustering %.2f s (std %.2f), ratio %.2f"
          " (paper: 9.73, 3.48, ratio 2.8)" % (plain.mean(), plain.std(), warm.mean(), warm.std(),
                                               plain.mean() / warm.mean()))
    verdict["B3 speed-up"] = len(warm) == len(plain) == 20 and plain.mean() >= 2 * warm.mean()

    means2, _ = table4(args.rerun, "Table IV, segmentations computed here")
    hps, paper = means2[("No", "HPS")], TABLE4[("No", "HPS")]
    verdict["C1 noiseless HPS"] = (abs(hps[2] - paper[2]) <= 0.3 and close(hps[3], paper[3], 0.25, 0)
                                   and close(hps[4], paper[4], 0.25, 0))
    verdict["C2 ranking"] = ranking({**means, **means2})

    print()
    for name, ok in verdict.items():
        print("[demo] %-32s %s" % (name, "PASS" if ok else "FAIL"))
    print("[demo] RESULT: %s" % ("PASS" if all(verdict.values()) else "FAIL"))
    return 0 if all(verdict.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
