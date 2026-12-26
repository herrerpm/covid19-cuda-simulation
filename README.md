# COVID-19 Infection Model Analysis (CUDA)

A school project developed for **Advanced Parallel Programming** at **Universidad Panamericana (Campus Guadalajara)** in April 2025.

> **Note:** This repository archives the original university coursework implementation as submitted. It is intended for reference and learning purposes rather than production use.

## Overview

This project implements both a **sequential (CPU)** and a **parallel (GPU / CUDA)** version of an agent-based model simulating COVID-19 transmission, mobility, quarantine, recovery, and fatality dynamics across a university campus workspace, and compares their execution times.

## Model Summary

### Simulation Parameters

| Parameter | Symbol | Value |
| --- | --- | --- |
| Number of agents | `N` | `1024` |
| Maximum simulation days | `D_MAX` | `30` |
| Movements per day | `M_MAX` | `10` |
| Local movement max radius | `L_MAX` | `5 m` |
| Contagion distance threshold | `R` | `1 m` |
| Campus simulation area | `P x Q` | `500 m x 500 m` |

### Agent Attributes

All agents start uniformly distributed across the `500 m x 500 m` 2D space with status `0` (susceptible) and randomized personal parameters:

| Attribute | Field | Range / Value |
| --- | --- | --- |
| Contagion probability | `p_con` | `[0.02, 0.03]` |
| External contagion probability | `p_ext` | `[0.02, 0.03]` |
| Mortality probability | `p_fat` | `[0.0, 0.07]` |
| Mobility probability | `p_mov` | `[0.3, 0.5]` |
| Short-distance mobility probability | `p_smo` | `[0.7, 0.9]` |
| Incubation period | `t_inc` | `5` or `6` days |
| Quarantine / recovery period | `t_rec` | `14` days |
| Infection status | `status` | `0` susceptible, `1` infected, `-1` quarantine, `2` recovered, `-2` deceased |
| Position | `x`, `y` | `[0, 500]` |

### Daily Operational Rules

Each simulated day (`0` to `D_MAX - 1`) executes two phases:

1. **On-campus phase** (repeated `M_MAX = 10` times per day):
   - **Rule 1 — Contagion:** A susceptible agent within Euclidean distance `R = 1 m` of at least one infected neighbor becomes infected with probability `p_con`.
   - **Rule 2 — Mobility:** With probability `p_mov`, an agent moves either locally within `±L_MAX` (`5 m`) with probability `p_smo` (following campus restrictions) or to a random coordinate across the campus with probability `1 - p_smo`.
2. **Off-campus & daily progression phase** (once per day):
   - **Rule 3 — External Contagion:** Susceptible agents can become infected off campus with probability `p_ext`.
   - **Rule 4 — Incubation, Quarantine & Recovery:** Infected agents decrement `t_inc` each day; once incubation ends, they enter quarantine (`-1`) and count down `t_rec` (`14` days) until recovery (`2`), after which they cannot be reinfected or infect others.
   - **Rule 5 — Fatalities:** Quarantined agents face a daily fatality probability `p_fat`, transitioning to deceased (`-2`).

## Reported Results

The program outputs daily and cumulative counts for infections, recoveries, and fatalities, milestone days (first, 50%, and 100%), and total execution times for both CPU and GPU runs.

Sample benchmark recorded in the original project report:

| Implementation | Execution Time | 50% Infected | First Recovery | First Fatality |
| --- | --- | --- | --- | --- |
| CPU (Sequential) | `0.842 s` | Day 28 | Day 18 | Day 7 |
| GPU (CUDA) | `0.482 s` | Day 27 | Day 18 | Day 5 |

- **Observed speedup:** ~1.75× faster on GPU compared to the sequential CPU run.
- **Key takeaways:** Adapting the simulation to CUDA highlighted how sequential loop structures need to be rethought for GPU kernels (combining contagion and movement in a kernel) as well as handling per-thread random number generation with `cuRAND`.

## Project Structure

```text
.
├── Makefile
├── README.md
└── src/
    └── covid_simulation.cu
```

## Build & Run

Requires the **NVIDIA CUDA Toolkit** (`nvcc`) and a CUDA-capable GPU.

```bash
# Compile
make

# Compile and run
make run
```

Or compile directly with `nvcc`:

```bash
nvcc -O2 src/covid_simulation.cu -o covid_simulation
./covid_simulation
```

## Credits

- **Author:** Miguel Herrera Padilla ([@herrerpm](https://github.com/herrerpm))
- **Course:** Advanced Parallel Programming — Universidad Panamericana, Campus Guadalajara (2025)
