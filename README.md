# Computing labs

Nine small studies in machine learning, embedded control, data systems and simulation.
The [flow forecasting project](forecast) reconstructs a 2022 deep learning report.
The other modules are new examples inspired by coursework topics. All source files
were written for this collection. Historical source files and datasets are not included.

## BikeNYC flow forecasting

Given six hourly grids, how much traffic will enter and leave each cell in the
next one, two and four hours? A spatial convolution encodes each frame. A GRU
combines six encodings and predicts four hourly grids. Summing those grids ties
the three forecast horizons together.

[Data preparation](forecast/data.py) splits time in a 70/10/20 ratio before
windowing. Only training observations determine channel scales.
[Evaluation](forecast/train.py) reverses scaling for each cumulative horizon,
compares against repeating the last hour and reports MAE, RMSE and MAPE for
each direction. Zero targets are omitted from MAPE.

The original report described separate prediction tasks. This implementation
shares one model across horizons, uses PyTorch's GRU and restores the checkpoint
with the lowest validation error. Default runs use a seeded simulation.
For local BikeNYC data, pass `--h5 path/to/data.h5` with consecutive hourly
frames under `data` shaped `[time, 2, 16, 8]`. No original scores are claimed.

## Run from the repository root

Use a Python virtual environment with PyTorch, NumPy and optionally h5py.

```sh
python -m pip install -r forecast/requirements.txt
python -m forecast.train --epochs 15
python -m unittest discover -s tests -v
```

## Other studies

| Topic | Implementation | Try it |
| --- | --- | --- |
| [STM32 and micromouse](stm32) | Portable C encoder wraparound and PI speed control with a simulated motor | See host test below |
| [Network protocols](network/framing.py) | Incremental decoder for fragmented and coalesced length-prefixed messages | Tests cover every two-chunk split |
| [Databases](database) | Atomic ingestion into SQLite, foreign keys and acceleration via SQL window functions | `python -m database.ingest` |
| [Knowledge graphs](knowledge_graph/lineage.py) | Recursive SQL traces a score to its training and test data over typed edges | `python -m knowledge_graph.lineage` |
| [Numerical computing](numerics/rk4.py) | Vector RK4, checked against exponential decay | `python -m numerics.rk4` |
| [CUPT-style physics](cupt/ringdown.py) | Fit a damping coefficient to synthetic pendulum peaks | `python -m cupt.ringdown` |
| [Computer graphics](graphics/raster.py) | Barycentric interpolation and a depth buffer for overlapping triangles | `python -m graphics.raster` writes depth.ppm |
| [Unreal Engine](unreal) | C++ route overlay and local coordinate conversion | See [integration example](unreal/README.md) |

## Motor control host test

```sh
gcc -std=c11 -Wall -Wextra -Werror stm32/wheel.c stm32/bench.c -o bench -lm
./bench
```

The controller takes a 16-bit timer count and elapsed seconds, then returns
signed duty in [-1, 1]. The test models motor lag and encoder quantization.
It excludes board drivers and physical calibration. The Unreal excerpt
requires a separate UE5 development project. The pendulum is an illustrative
physics problem with generated observations.
