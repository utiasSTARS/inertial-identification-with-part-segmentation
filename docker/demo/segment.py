"""Run the authors' Supervoxels_and_HTC.py on the 20 point clouds of the dataset.

The authors' program is executed in a scratch copy and writes one labelled
point cloud per object. With --no-initial-clustering the only change is that
HTC starts from single tetrahedra (first row of Table I of the paper).
"""
import argparse
import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parents[2]))
CODE = ROOT / "warm-started-part-segmentation"
WARM = "htc.run(initial_clusters=clusters, initial_labels=label_tet)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-initial-clustering", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "warm-started-part-segmentation"
        work.mkdir()
        os.symlink(ROOT / "data", Path(scratch) / "data")
        os.symlink(CODE / "tetgen1.6.0", work / "tetgen1.6.0")
        source = (CODE / "Supervoxels_and_HTC.py").read_text()
        if source.count(WARM) != 1:
            raise RuntimeError("unexpected Supervoxels_and_HTC.py")
        if args.no_initial_clustering:
            source = source.replace(WARM, "htc.run()")
        (work / "Supervoxels_and_HTC.py").write_text(source)
        sys.path.insert(0, str(CODE))
        os.chdir(work)

        # Keep the reconstructed surface of every object (in the normalised frame).
        import VolumeReconstruction

        surfaces = []
        original = VolumeReconstruction.TetraMeshFromPointCloud.generate

        def generate(self):
            result = original(self)
            target = output / ("surface_%02d.ply" % len(surfaces))
            shutil.copy(self.TRI_PATH, target)
            surfaces.append(target)
            return result

        VolumeReconstruction.TetraMeshFromPointCloud.generate = generate
        runpy.run_path("Supervoxels_and_HTC.py", run_name="__main__")

        names = [p.parent.stem.replace(" ", "_") for p in
                 (ROOT / "data" / "Workshop Tools Dataset").glob("*/point-cloud.ply")]
        for name, surface in zip(names, surfaces):
            folder = work / "workshop_tools" / "output_segmentations" / name
            shutil.copytree(folder, output / name, dirs_exist_ok=True)
            surface.rename(output / name / "surface_normalised.ply")


if __name__ == "__main__":
    main()
