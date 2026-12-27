# sa-standard-cell-placement

Research framework for evaluating **simulated annealing (SA)** in **standard-cell placement**, with
reproducible experiments, HPWL analysis, and an interactive visualization website.

Cells of a synthetic circuit are placed on a 2D grid; the goal is to minimize the total
**half-perimeter wirelength (HPWL)** of all nets. The repository contains the SA engine, the experiment
configurations, the recorded results of **1200 annealing runs**, and the generated figures.

## Repository contents

| Path | Contents |
|---|---|
| [`showcase/`](showcase/) | Interactive website (static HTML/JS); the recorded runs are already exported to `data.js` |
| [`results/`](results/) | Raw simulation results, one folder per experiment execution |
| [`figures/`](figures/) | Plots (PNG) and summary tables (CSV) generated from the results |
| [`configs/`](configs/) | YAML configuration of every experiment |
| [`src/saplace/`](src/saplace/) | Python package: netlist generator, incremental HPWL, SA engine, runner, plots, CLI |
| [`tests/`](tests/) | pytest suite |

## Quick start: view the website

The website needs **no installation** - only a browser and a static file server. Python ships with one:

```bash
git clone https://github.com/NikitasSonis/sa-standard-cell-placement.git
cd sa-standard-cell-placement/showcase
python -m http.server 8000
```

Open <http://localhost:8000> in a browser; stop the server with `Ctrl+C`.

Website tabs (keys `0`-`4` switch between them):

| Tab | Shows |
|---|---|
| **0 Intro** | Animated overview of the project |
| **1 Anneal** | Replay of a recorded run: placement, HPWL, and temperature over time |
| **2 Schedule Race** | Different cooling schedules running side by side on the same circuit |
| **3 Hidden Picture** | Circuits generated around a known layout - can SA rediscover it? |
| **4 Playground** | SA running live in the browser with adjustable parameters |

`showcase/race.mp4` is a pre-rendered video of the schedule race.

## Full setup: run the simulations yourself

Requirements: **Python 3.11 or newer**. Dependencies (numpy, pandas, matplotlib, scipy, PyYAML) are
installed from [`pyproject.toml`](pyproject.toml).

```bash
python -m venv .venv
# Windows (PowerShell):  .\.venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

pip install -e ".[dev]"          # package + pytest/ruff
pip install -e ".[video]"        # optional: only needed to render race.mp4
```

This installs the `saplace` command:

```bash
python -m pytest                                               # run the tests
saplace info configs/exp1_cooling.yaml                         # show variants and planned effort
saplace run configs/exp1_cooling.yaml --variant exp_0.90 --run 0 --plot figures/single   # one run + plots
saplace experiment configs/exp1_cooling.yaml --jobs 8          # all variants x 20 runs -> results/exp1_cooling/<timestamp>/
saplace experiment configs/exp1_cooling.yaml --runs 2          # quick smoke test
saplace experiment --resume results/exp1_cooling/<timestamp>   # continue an interrupted experiment
saplace plot --all                                             # figures + tables for the latest result of every experiment
saplace dependence                                             # slow-vs-fast schedule comparison across Exp. 3 and 4
saplace showcase --serve                                       # re-export showcase/data.js from results/ and serve the website
saplace showcase --serve --no-export                           # serve the website without re-exporting
saplace showcase --video                                       # also render showcase/race.mp4
```

## Simulation results

Every SA configuration was run **20 times** with deterministic seeds (hardware and Python version are
recorded in each result's `metadata.json`). Common settings: 80 % grid utilization, 10 x N moves per
temperature, annealing from T0 down to T_min = 0.01.

| Experiment | Question | Setup | Results | Figures |
|---|---|---|---|---|
| **1** Cooling schedules | Which cooling schedule works best? When does SA switch from exploring to optimizing? | Linear, exponential (alpha = 0.99 / 0.90 / 0.70), greedy; 100 cells, 150 nets | [results](results/exp1_cooling/) | [figures](figures/exp1_cooling/) |
| **1b** Generalization | Does the ranking hold on other circuits? | Same 5 schedules on 5 independent circuits | [results](results/exp1b_generalization/) | [figures](figures/exp1b_generalization/) |
| **2** Initial temperature | How sensitive is SA to the start temperature T0? | T0 = 10000 / 1000 / 10 / auto (90 % initial acceptance) | [results](results/exp2_initial_temp/) | [figures](figures/exp2_initial_temp/) |
| **3a** Scaling | How do runtime and quality grow with circuit size? | N = 25 ... 500 cells, alpha = 0.99 and 0.90 | [0.99](results/exp3_scaling_a099/), [0.90](results/exp3_scaling_a090/) | [0.99](figures/exp3_scaling_a099/), [0.90](figures/exp3_scaling_a090/) |
| **3b** Density | Do densely connected circuits make placement harder? | 100 cells with 50 / 150 / 500 nets, alpha = 0.99 and 0.90 | [0.99](results/exp3_density_a099/), [0.90](results/exp3_density_a090/) | [0.99](figures/exp3_density_a099/), [0.90](figures/exp3_density_a090/) |
| **4** Reference gap | How close does SA get to a known good layout? | Circuits with a planted layout, N = 25 ... 500, alpha = 0.99 and 0.90 | [0.99](results/exp4_reference_gap_a099/), [0.90](results/exp4_reference_gap_a090/) | [0.99](figures/exp4_reference_gap_a099/), [0.90](figures/exp4_reference_gap_a090/) |

Cross-experiment schedule comparison: [`figures/schedule_dependence/`](figures/schedule_dependence/).

### Result folder layout

```text
results/<experiment>/<timestamp>/
├── config.yaml        # exact configuration used
├── metadata.json      # Python version, platform, CPU, start/end time
├── runs.csv           # one row per run: initial/final HPWL, runtime, iterations, transition temperatures, ...
├── history.csv.gz     # per-temperature-step history (cost, temperature, acceptance)
├── netlists/          # generated circuits (JSON)
└── placements/        # final placement of every run (JSON; not stored for every experiment)
```

Each `figures/<experiment>/` folder contains the plots plus `summary.csv` (mean / std / best / worst per
variant).

## License

[MIT](LICENSE)
