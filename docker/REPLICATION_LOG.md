---
venue: ICRA
year: 2023
repo: utiasSTARS__inertial-identification-with-part-segmentation
url: https://github.com/utiasSTARS/inertial-identification-with-part-segmentation
commit: "4892808"
paper: "The Sum of Its Parts: Visual Part Segmentation for Inertial Parameter Identification of Manipulated Objects"
languages: Python (TetGen in C++)
ros: none (imports of rospy are replaced; ROS only records a real robot)
upstream_docker: none
replication_files: "Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo/, docker/stubs/, docker/patches/ (offered, not applied)"
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: bundled (20 workshop tools, simulated trajectories, the authors' segmentations and results)
demo: part segmentation of the 20 objects (with and without initial clustering), then identification with HPS, OLS and GEO at 4 noise levels, compared with Tables I, II and IV
run_command: docker build -t inertial-parts:demo . && docker run --rm inertial-parts:demo
result: partial
result_detail: "Segmentation run again: 20 of 20 part segmentations and 20 of 20 reconstructed meshes byte-identical to the authors' files, USE equal to Table II within 0.001; Table IV (720 executions, 3 seeds): all 9 rows with noise within the criterion and HPS best in centre of mass, inertia and Riemannian distance as in the paper; the noiseless criterion FAILS in two rows because MOSEK was replaced by Clarabel (HPS inertia error 10.90 % against 10.28 %, nearly all from the ruler; OLS 0.00 % against 0.09 %); GCE and Hausdorff columns not recovered, real-robot experiment has no data"
fixes: "MOSEK replaced by Clarabel; Open3D 0.13.0, PyMeshLab 2021.10 and Python 3.8 pinned; with_respect_to module compiled from source (its PyPI wheels hold no Python module); missing tcp/ft-sensor transform recovered from the recorded data (identity); stand-ins for rospy, rosgraph, geometry_msgs; TetGen built afresh"
image_size: 2.67 GB
build_minutes: 8
work_minutes: 147
date: "2026-12-23"
---

## Summary

The method finds the inertial parameters of a grasped object from its point cloud: the cloud is cut into at most four parts of homogeneous density (supervoxels, then hierarchical tetrahedra clustering, HTC), and only the masses of the parts are estimated from force and torque (HPS). The paper compares HPS with ordinary least squares (OLS) and a geometric convex method (GEO).

Both programs of the repository were run on all 20 objects. The segmentation gives files byte-identical to the ones the authors published. The identification reproduces Table IV at every noise level, with a free solver in the place of MOSEK. The pass criterion, written before the first run, is missed in two noiseless rows; both differences come from the solver. The result is therefore `partial`.

## Repository

- `warm-started-part-segmentation/`: `Supervoxels_and_HTC.py` for the 20 objects; needs PyMeshLab, Open3D and the bundled TetGen 1.6.0.
- `inertial-parameters-identification/`: `RunExperiments.py` (240 executions), `AnalyzeExperiments.py`, and `Experiments/results.pkl` with one run of the authors.
- `data/`: dataset, `Simulations` (1000 records per object, 100 Hz), `Segmentations` (the authors' results).
- One branch, no git-lfs files, no issues (open or closed) and no pull requests. The paper's page (papers.starslab.ca) links only to this repository, arXiv 2302.06685, the publisher and a video.
- No data of the real-robot experiment (hammer scanned, picked up and balanced; Figs. 2 and 4): not reproducible.

## Steps

### Pass criterion (written 2026-12-22 before the first run of either program)

Reference: Tables I, II and IV of the paper. Noise levels of the code as published; at least 3 random seeds, averaged.

A. Identification with the authors' stored segmentations (240 executions per seed)
- A1 noiseless: every mean of Table IV (Cons, e_m, e_C, e_J, e_Rie; OLS, GEO, HPS) within 5 % or 0.05 of the paper.
- A2 with noise, GEO and HPS: Cons = 100 %; e_m, e_C, e_J, e_Rie within 25 % or 0.3 of the paper (0.05 for e_Rie). OLS: Cons at most 20 %, e_J above 500 %, e_m and e_C within 25 % or 0.3.
- A3 ranking of the paper: HPS best in e_C, e_J and e_Rie at the low, moderate and high noise levels.

B. Segmentation run again on the 20 point clouds
- B1 all 20 objects segmented, at most 4 parts each.
- B2 mean USE within 0.03 of the mean of Table II (USE definition first checked on the stored segmentations).
- B3 HTC with initial clustering at least 2 times faster than HTC alone (paper 2.8 times), mean time per object.

C. Identification with the segmentations of B: noiseless HPS e_C within 0.3, e_J and e_Rie within 25 % of the paper; ranking A3 holds.

Reported without a criterion: GCE and Hausdorff distance (the authors' definitions could not be recovered from their stored files).

### What was done

1. **Reference outputs.** The authors' `results.pkl` gives the noiseless rows of Table IV exactly; its noisy rows are one unseeded run. Table IV itself must average more runs: "4.5 %" and "2 %" are not multiples of 5 % with 20 objects.
2. **USE definition.** The repository has no program for Tables I and II. USE = 1 - (sum over parts of the largest overlap with a true part) / N, on the 2000 labelled points of each cloud with the label of the nearest tetrahedron, gives Table II for all 20 stored segmentations within 0.001. No definition tried for GCE (both directions, minimum, local, volume weighted, merged labels) or for the Hausdorff distance (three alignments, maximum, mean and RMS) gave the paper's columns, so they are not compared. `data/Segmentations/Quantitative_Results.txt` agrees with Table II for GCE, but its USEG column differs from the USE column.
3. **Image.** Debian bullseye packages returned 404, so bookworm is used. `import with_respect_to` failed: all four wheels of with-respect-to 0.1.0 on PyPI hold only the command-line tool; the module is compiled from the source package. Open3D 0.14.1 stopped at the first object (`TensorMap does not contain primary key "positions"`); 0.13.0 uses the attribute `points` of the code and needs Python 3.8. Both programs are affected: 0.14.1 also fails to read `points` from the stored segmentations. PyMeshLab 2022.2 gives the same 20 segmentations as 2021.10, but 2023.12 stops, because `surface_reconstruction_ball_pivoting` no longer exists.
4. **Missing transform.** `DataLoader.py` reads the pose of `tcp` in `ft-sensor` from a private database (`trajsim`). In the recorded data, inv(X_WS) X_WM X_MG is the identity in all 20,000 records of the 20 objects (within 1e-11); this value is written to the database.
5. **Solver.** `docker/stubs/mosek.py` sends the calls to Clarabel. The first complete run (seed 0) stopped at the ruler (9 g) with GEO: `Solver 'CLARABEL' failed`, because the default regularisation (1e-8) is larger than entries of its pseudo-inertia matrix. Now several settings are tried in turn, and only solutions with the status "optimal" are accepted. An independent Newton solution of the GEO problem agrees for the ruler, the hammer and the file. The settings were chosen by the status of the solver and the agreement with the Newton solution; the authors' stored values of the test objects were printed beside them. The criterion was not changed.
6. **Runs.** Segmentation once with and once without initial clustering; identification with the stored segmentations, seeds 0, 1 and 2 (720 executions); HPS again with the new segmentations, same seeds (240 executions); high noise with the values of Table III, 3 seeds (180 executions); then the complete demo from the final image. A first run of the demo stopped at the second identification, because with-respect-to refuses to set the same frame twice; the script now checks for an existing transform. All with `--cpus=2`, on a shared host.

## Result

Table IV, mean over the 20 objects and 3 seeds, authors' stored segmentations (this work / paper):

| Noise | Method | Consistent (%) | e_m (%) | e_C (%) | e_J (%) | e_Rie | Criterion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No | OLS | 100 / 100 | 0.00 / <0.1 | 0.00 / <0.1 | 0.00 / 0.09 | 0.00 / 0.03 | missed (lower error) |
| No | GEO | 100 / 100 | 0.04 / <0.1 | 1.35 / 1.35 | 53.23 / 53.22 | 1.14 / 1.14 | met |
| No | HPS | 100 / 100 | 0.27 / 0.27 | 0.10 / 0.10 | 10.90 / 10.28 | 0.73 / 0.72 | missed (e_J, 6 %) |
| Low | OLS | 13.3 / 14 | 0.17 / 0.19 | 1.87 / 2.13 | 930 / >500 | N/A | met |
| Low | GEO | 100 / 100 | 0.16 / 0.18 | 1.33 / 1.34 | 52.87 / 52.79 | 1.14 / 1.14 | met |
| Low | HPS | 100 / 100 | 0.38 / 0.40 | 0.28 / 0.32 | 10.39 / 11.12 | 0.74 / 0.74 | met |
| Moderate | OLS | 3.3 / 4.5 | 0.31 / 0.36 | 5.80 / 5.33 | 1924 / >500 | N/A | met |
| Moderate | GEO | 100 / 100 | 0.44 / 0.35 | 1.35 / 1.37 | 51.66 / 51.73 | 1.14 / 1.14 | met |
| Moderate | HPS | 100 / 100 | 0.62 / 0.74 | 0.51 / 0.48 | 11.80 / 11.81 | 0.76 / 0.77 | met |
| High (code) | OLS | 0 / 2 | 0.56 / 0.69 | 7.68 / 10.11 | 2321 / >500 | N/A | met |
| High (code) | GEO | 100 / 100 | 0.63 / 0.64 | 1.59 / 1.58 | 48.39 / 48.49 | 1.13 / 1.13 | met |
| High (code) | HPS | 100 / 100 | 2.43 / 2.79 | 0.87 / 1.07 | 15.18 / 15.00 | 0.87 / 0.87 | met |
| High (Table III) | OLS | 0 / 2 | 0.94 / 0.69 | 9.84 / 10.11 | 2164 / >500 | N/A | extra |
| High (Table III) | GEO | 100 / 100 | 0.88 / 0.64 | 1.57 / 1.58 | 48.78 / 48.49 | 1.13 / 1.13 | extra |
| High (Table III) | HPS | 100 / 100 | 3.37 / 2.79 | 1.04 / 1.07 | 13.84 / 15.00 | 0.88 / 0.87 | extra |

**The two missed rows.** 19 of the 20 objects give the authors' stored noiseless HPS inertia error within 0.5 percentage points (18 within 0.2); the ruler gives 26.45 % in the place of 14.51 %, which moves the mean from 10.28 to 10.90 %. Clarabel's masses for the ruler are the exact optimum: a non-negative least-squares solver (SciPy `nnls`) gives the same masses to 0.001 g (also for the screwdriver and the hammer). The parts of the ruler are almost coplanar (condition number 5e4, 9 g), so a small tolerance in the solver changes the masses much; the stored value probably comes from a looser MOSEK solution (not confirmed). For OLS, the exact answer without noise is zero error; Clarabel reaches it (1e-12), and the 0.09 % of the paper is probably the tolerance of the original solver (not confirmed).

Segmentation (Tables I and II):

| Quantity | This work | Paper |
| --- | --- | --- |
| Files byte-identical to the authors' (`cmp`) | 20 of 20 segmentations, 20 of 20 reconstructed meshes | - |
| USE per object | equal within 0.001 for all 20 | Table II |
| Mean USE, with initial clustering / HTC alone | 0.105 / 0.105 | 0.1 / 0.1 |
| Time per object, with initial clustering | 3.37 s (0.89) | 3.48 s (1.00) |
| Time per object, HTC alone | 11.31 s (6.41) | 9.73 s (5.56) |
| Mean GCE, with initial clustering / HTC alone (own definition, not comparable) | 0.138 / 0.134 | 0.07 / 0.05 |

Identification with the new segmentations: the input files are the same, so the noiseless HPS results are identical (20 of 20). With noise (3 seeds, HPS alone, other random numbers) HPS is again the best in e_C, e_J and e_Rie; its high-noise mass error is 1.46 %.

Criterion:

```
[demo] A1 noiseless values              FAIL
[demo] A2 values with noise             PASS
[demo] A3 ranking                       PASS
[demo] B1 20 objects, at most 4 parts   PASS
[demo] B2 mean USE                      PASS
[demo] B3 speed-up                      PASS
[demo] C1 noiseless HPS                 PASS
[demo] C2 ranking                       PASS
[demo] RESULT: FAIL
```

Complete demo from the final image (1 seed, non-root user):

```
[demo] results in <temporary folder>
[demo] segmentation of the 20 objects with initial clustering
[demo] segmentation of the 20 objects with HTC alone
[demo] identification, seed 0
noise algo |   Cons.     e_m      e_C      e_J   e_Rie | e_C not rounded | paper
No    OLS  |   100.0    0.00     0.00     0.00    0.00 |            0.00 | (100, 0.0, 0.0, 0.09, 0.03)  DIFFERENT
No    GEO  |   100.0    0.04     1.35    53.23    1.14 |            1.75 | (100, 0.0, 1.35, 53.22, 1.14)  ok
No    HPS  |   100.0    0.27     0.10    10.90    0.73 |            0.30 | (100, 0.27, 0.1, 10.28, 0.72)  DIFFERENT
Low   OLS  |    10.0    0.24     1.75   535.29     nan |            2.06 | (14, 0.19, 2.13, inf, nan)  ok
Low   GEO  |   100.0    0.14     1.32    52.83    1.14 |            1.77 | (100, 0.18, 1.34, 52.79, 1.14)  ok
Low   HPS  |   100.0    0.38     0.25    12.06    0.72 |            0.53 | (100, 0.4, 0.32, 11.12, 0.74)  ok
Mod   OLS  |     5.0    0.27     4.03  1417.54     nan |            4.44 | (4.5, 0.36, 5.33, inf, nan)  ok
Mod   GEO  |   100.0    0.28     1.35    51.59    1.14 |            1.83 | (100, 0.35, 1.37, 51.73, 1.14)  ok
Mod   HPS  |   100.0    0.37     0.48    11.52    0.78 |            0.80 | (100, 0.74, 0.48, 11.81, 0.77)  DIFFERENT
High  OLS  |     0.0    1.02     9.63  2640.58     nan |           10.13 | (2, 0.69, 10.11, inf, nan)  DIFFERENT
High  GEO  |   100.0    0.85     1.50    48.94    1.13 |            1.97 | (100, 0.64, 1.58, 48.49, 1.13)  ok
High  HPS  |   100.0    3.14     0.85    18.49    0.98 |            1.26 | (100, 2.79, 1.07, 15.0, 0.87)  ok
mean                |   0.105   | 0.105 0.138               | 0.105 0.138
Time per object: HTC 11.52 s (std 6.07), with initial clustering 2.83 s (std 0.72), ratio 4.07 (paper: 9.73, 3.48, ratio 2.8)
noise algo |   Cons.     e_m      e_C      e_J   e_Rie | e_C not rounded | paper
No    HPS  |   100.0    0.27     0.10    10.90    0.73 |            0.30 | (100, 0.27, 0.1, 10.28, 0.72)  DIFFERENT
Low   HPS  |   100.0    0.34     0.20    10.68    0.69 |            0.49 | (100, 0.4, 0.32, 11.12, 0.74)  ok
Mod   HPS  |   100.0    0.37     0.20    10.64    0.74 |            0.53 | (100, 0.74, 0.48, 11.81, 0.77)  DIFFERENT
High  HPS  |   100.0    3.16     0.95    15.86    0.86 |            1.31 | (100, 2.79, 1.07, 15.0, 0.87)  ok
[demo] A1 noiseless values              FAIL
[demo] A2 values with noise             FAIL
[demo] A3 ranking                       PASS
[demo] B1 20 objects, at most 4 parts   PASS
[demo] B2 mean USE                      PASS
[demo] B3 speed-up                      PASS
[demo] C1 noiseless HPS                 PASS
[demo] C2 ranking                       PASS
[demo] RESULT: FAIL
```

With a single seed, the demo also misses A2 in two mass errors (moderate noise HPS 0.37 % against 0.74 %, high noise OLS 1.02 % against 0.69 %). The criterion asks for at least 3 seeds; averaged with the other three runs, both are inside the limits (0.56 % and 0.68 %). The random numbers depend on the order in which the file system lists the objects, so seed 0 differs between the runs.

### Observations on the code

- `CentreOfMassErrorMetric` writes percentages into an integer array (`np.array([0,0,0])`), so every component is rounded down. The e_C column of Table IV has this rounding. Without it, HPS has 0.30 % in the place of 0.10 % (no noise) and 1.25 % in the place of 0.87 % (high noise); the order of the methods with noise does not change.
- High noise: `RunExperiments.py` uses 0.2 N and 0.01 Nm; Table III says 0.33 N and 0.0067 Nm. Both were run (table above).
- The average condition number of the regressor is divided by 60 (all executions of a noise level) but added only for the 20 OLS executions, so the printed mean is one third of the true one. Printed here, mean of 3 seeds: 61, 61 and 89 for low, moderate and high noise (paper: 74, 92, 99); divided by 20 they are about 182, 183 and 267. Did the paper's values have the same division? Not confirmed.
- The `rmse` metric is described as noiseless, but `process_data` has already added noise to the same records. It is not used in the paper.

### Patch offered, not applied

`docker/patches/metrics.patch` changes two lines: a floating-point array in `CentreOfMassErrorMetric`, and the division of the condition number by the 20 OLS executions. It was tested with the 240 executions of seed 0: mass, inertia and Riemannian errors are exactly the same as without it, and only these values change (before / after):

| Noise | OLS e_C (%) | GEO e_C (%) | HPS e_C (%) | Mean condition number |
| --- | --- | --- | --- | --- |
| No | 0.00 / 0.00 | 1.35 / 1.75 | 0.10 / 0.30 | 56 / 170 |
| Low | 0.78 / 1.05 | 1.33 / 1.77 | 0.38 / 0.62 | 81 / 243 |
| Moderate | 6.48 / 6.89 | 1.35 / 1.81 | 0.45 / 0.76 | 66 / 200 |
| High | 8.02 / 8.52 | 1.55 / 1.99 | 0.83 / 1.19 | 111 / 335 |

Apply it with `git apply docker/patches/metrics.patch`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/utiasSTARS__inertial-identification-with-part-segmentation.git
cd utiasSTARS__inertial-identification-with-part-segmentation
docker build -t inertial-parts:demo .
docker run --rm inertial-parts:demo
```

`-e SEEDS=3` repeats the identification with three seeds; `-v <folder>:/out -e OUT_DIR=/out` keeps the results (the folder must be writable by the container user). The demo ends with exit code 1 and `RESULT: FAIL`, because the noiseless criterion A1 is not met with Clarabel (with one seed, A2 can also be missed). It takes about 17 minutes with 2 CPUs. After this complete run, only a cosmetic warning of `evaluate.py` was removed (same output on the 3-seed results).

## Limitations / notes

- MOSEK (commercial) was not used. Whether MOSEK today gives exactly the stored noiseless values was not tested.
- GCE and Hausdorff values of Table II are not reproduced: their definitions are not in the repository. The segmentations and meshes they were computed from are.
- The real-robot experiment and the RGB-D scans have no public data.
- Times were measured on a shared host with 2 CPUs and are only indicative.
- Three seeds; the high-noise mass error of HPS varies much between seeds.

## Reviewer note (2026-12-23)

- Result `partial` confirmed, close to a success: the criterion written before the first run is missed in two noiseless rows, a free solver replaces MOSEK, and the GCE and Hausdorff columns and the real-robot experiment could not be checked.
- The byte identity of the 20 segmentations and the 20 reconstructed meshes was confirmed with SHA-256 against `data/Segmentations` and the `reconstructed_mesh.ply` files of the dataset.
- The identification part of Table IV was recomputed from the three result files (720 executions) with a separate script: same values as in the table above. The same script on the authors' `results.pkl` gives their noiseless rows (OLS 0.09 %, GEO 53.22 %, HPS 10.28 % of inertia error). Their noisy rows are a single run and differ from Table IV about as much as one of our seeds does (for example HPS mass error at low noise 0.64 % against 0.40 %).
- Noiseless HPS per object, ours against the authors' file: only the ruler (26.45 % against 14.51 %) and the screwdriver (8.90 % against 8.48 %) differ by more than 0.15 points. SciPy `nnls` gives the same masses as Clarabel.
- Two findings confirmed in the source: the integer array in `CentreOfMassErrorMetric`, and the division of the condition number by 240 / 4 = 60 executions.
