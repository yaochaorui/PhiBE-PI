# PhiBE-PI journal experiments

Run the four numerical experiments from generated data and reproduce Figures 1–5. The package includes the simulator, random seeds, numerical checks and plotting code. No manuscript files, external datasets or pretrained policies are needed.

## Run

Use Python 3.13 and a C++17 compiler available as `c++`. The full run was tested on macOS with Apple silicon, Python 3.13.7 and Apple Clang 21. The CartPole build uses the macOS or Linux shared-library interface. On macOS, the Xcode Command Line Tools supply the compiler. On Linux, use GCC or Clang with the C++ standard library.

From the extracted directory, run

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The default command generates the data, fits the policies, checks the numerical results against archived values and writes PDFs and PNGs to `outputs/figures/`. CartPole compiles the included C++ source in a temporary directory. All computations run locally on CPU. The LQR sweeps take most of the time.

Each numerical experiment writes `outputs/<name>/results.json` and a successful check writes `validation.json` alongside it. Use `--output PATH` to choose a separate destination. Repeating a run replaces its generated files.

| Figure | Name for `--only` | Experiment | PDF stem |
|---|---|---|---|
| 1 | `coverage` | Analytic action densities from the theory section | `action-coverage` |
| 2 | `smooth` | Smooth control with a known optimum | `smooth_control_performance` |
| 3 | `features` | Population feature misspecification | `feature-misspecification` |
| 4 | `lqr` | Scalar LQR gain errors | `lqr_pi_scaling` |
| 5 | `cartpole` | Training and deployment frequency mismatch | `cartpole-smooth-frequency-row` |

To rerun just CartPole, use `python run.py --only cartpole`. The default is two seed workers. Use `--workers 1` to limit memory use.

## Other commands

- `python run.py --figures-only` redraws the figures from `reference/` into `outputs/reference_figures/`. It requires no training or C++ compilation.
- `python run.py --verify-only` validates and redraws results already in `outputs/`. Use the same `--only` and `--output` options as the original run.
- `python -m unittest discover -s src -v` runs 14 CartPole checks covering dynamics, rewards, time integration, stopping times, gradients, policy evaluation and the C++ backend.
- `python run.py --only stability --workers 4` repeats the preliminary CartPole discount scan. This is a separate run of 2,100 fits. It writes convergence counts and the selected discount to `outputs/stability/results.json` and individual fits to `fits.json`.

## Experimental settings

**Smooth control.** Seed 20260927. The experiment uses 100 trials for each of three sample sizes and eight intervals. Each trial shares the random draws across intervals and takes nested sample prefixes. All 20 hard-greedy updates use the same batch. The code retains all trials, including the 34 with final direction change above 1e-7 at n = 2,000 and Δt = 0.0001. The 2,400 trial records are in `trials.json`. At Δt = 0.02 the mean value gaps are approximately 0.003121, 0.000584 and 0.000132.

**Features.** Three feature sets, two methods and six intervals give 36 population comparisons. The solver allows 20 updates with early termination for a maximum policy change below 1e-12. The convergence diagnostic uses a final change below 1e-8. The shared-feature BE-PI point at Δt = 0.01 remains unconverged after 20 updates. Its policy error is about 0.3404 and the plot retains it as a hollow square. The `small_steps` records extend the fixed-policy checks down to Δt = 1e-6 and include a constant feature in the shared basis.

**LQR.** Seed 20260816. The two methods share data. Each setting uses 200 trials of 2,000,000 exact transitions. The 15 discount values share the batches at Δt = 1. Each of the 11 step sizes has an independent batch sequence at β = 0.5. The PhiBE evaluator uses the drift term only. The plotted total-error bands show one sample standard deviation. The smallest mean PhiBE-PI error occurs at Δt ≈ 0.06467.

**CartPole.** Both methods use the same 8,000 transitions per training seed, with seeds 9000–9029. Paired evaluation draws use each seed plus 1,000,000. The default holds β = 5 fixed, trains at 0.1215 seconds, and evaluates 45 starts per seed, method and frequency ratio. The 60 fits converge within four updates. The 13,500 rollouts are saved by seed along with the weights, training diagnostics and occupancy histograms. Occupancy uses the first five paired starts per seed.

The optional scan holds starting states and actions fixed across five training intervals and seven discounts. The selection rule chooses the smallest tested β at which all PhiBE fits converge across intervals and seeds, with convergence also required at every larger tested β. The archived and rerun choices are both 5. This criterion describes the tested grid only.

## Verification

The `src/` directory separates computation, plotting and validation. Files under `reference/` contain selected numerical fields from the original research runs. The simulation routines generate their own inputs. The checker compares the stored fields using relative tolerance 1e-6 and absolute tolerance 1e-9, with exact checks for counts and flags. It also tests mesh refinement, small-step results, CartPole time accounting and aggregation. Use standard Python with assertions enabled.

The `verified/` directory contains regenerated PDFs and the validation summary from a complete run. The largest absolute difference from the archived numerical fields across the four experiments was below 1e-10 on the tested system. Linear algebra libraries and compilers can affect floating-point results, especially for unstable fits. Font metrics and whitespace can vary across Matplotlib versions.

### Preliminary scan reproducibility

The scan matched the archived convergence status for all 2,100 fits and the counts at both 20 and 200 updates for all 70 groups. One stopping iteration differed. For PhiBE-PI at seed 9019, training interval 0.001215 s and β ≈ 0.208377, the archived run took 131 updates. The original source and the packaged code both took 88 updates on the test system and returned identical weights to each other. The largest absolute coefficient difference from the historical fit was 3.35e-7 or less. This cell is outside the main CartPole comparison at β = 5. The selected discount and all reported convergence counts agree.
