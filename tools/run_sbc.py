"""
Calibration check of the Step 3.3 posterior: simulation-based calibration.

Simulation-based calibration (SBC; Cook, Gelman & Rubin 2006; Talts et
al. 2018; Modrák et al. 2023) is the standard check that a Bayesian
computation is correct. Repeated many times:

    1. draw a "true" parameter set from the prior;
    2. simulate a noisy dataset from it with the forward model;
    3. run the posterior sampler on that dataset;
    4. record where the truth falls among the posterior draws (its rank).

If the likelihood, the prior and the sampler are all correct, the rank
of the truth is uniformly distributed, and a 90% credible interval
contains the truth in 90% of the simulations. Bugs, an unconverged
sampler or a wrong noise model show up as non-uniform ranks.

Setup (chosen 16 Dec 2026; see the docstring of utils/posterior.py for
the sampler):

    case       the app's default: H2 / brine drainage, 10 cm core, 100 mD,
               Corey kr, N = 40 cells, Pc off, 60 measurement points
    prior      flat: kr_inj_max, kr_disp_max in [0.1, 1];
               n_inj, n_disp in [1.5, 6]. Narrower than the model's own
               bounds because the forward run slows sharply for exponents
               below 1.5 (about 10x at 1.0, 40x at 0.6), which would make
               a few simulations cost as much as all the others. The same
               prior is used to draw the truths and inside the posterior,
               as SBC requires.
    noise      Gaussian, constant sigma = 1.5635 mbar for every dataset
               (1% of the worked example's peak pressure drop). A
               constant sigma keeps the generating model and the
               likelihood identical; noise scaled to each dataset's own
               peak would make sigma depend on the truth.
    sampler    DE moves, 16 walkers x 1,500 steps, first 500 discarded,
               100 draws kept per simulation (thinned evenly), as in
               Talts et al.
    count      100 simulations by default. Run again with a larger --n
               to add more: finished simulations are skipped, so the
               check can grow over several nights.

Usage (from the repository root, venv active):

    python tools/run_sbc.py --workers 6
    python tools/run_sbc.py --n 200 --workers 6        # add 100 more

Output: sbc_results.csv (one row per simulation: truth, rank of the
truth among the draws, 90% interval, autocorrelation time). Upload it in
the chat, or analyse it yourself: each rank should be uniform on 0..100.
"""

import argparse
import copy
import csv
import math
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

PARAMS = ["kr_inj_max", "n_inj", "kr_disp_max", "n_disp"]
PRIOR = {"kr_inj_max": (0.1, 1.0), "n_inj": (1.5, 6.0),
         "kr_disp_max": (0.1, 1.0), "n_disp": (1.5, 6.0)}
SIGMA_MBAR = 1.5635
N_POINTS = 60
N_WALKERS = 16
N_STEPS = 1500
BURN = 500
N_DRAWS = 100


def default_inputs():
    """The app's default case (pages/3_Comparison.py, _default_inputs)."""
    from utils.phases import get_all_phases
    from utils.pc_models import pc_models_for_process

    allp = get_all_phases()

    def ph(name):
        b = allp[name]
        return {"name": name, "type": b["type"],
                "density_kg_m3": b["density_kg_m3"],
                "viscosity_cP": b["viscosity_cP"],
                "eos_model": b.get("eos_model", "incompressible"),
                "compressibility_1_per_Pa": b.get("compressibility_1_per_Pa")}

    D = 3.8
    return {
        "process_type": "drainage",
        "injected": ph("H2"), "displaced": ph("Brine (3% NaCl)"),
        "S_inj_r": 0.0, "S_disp_r": 0.20,
        "kr": {"model": "Corey",
               "params": {"kr_inj_max": 0.6, "n_inj": 2.0,
                          "kr_disp_max": 1.0, "n_disp": 3.0}},
        "pc": {"enabled": False,
               "model": pc_models_for_process("drainage")[0], "params": {}},
        "core": {"L_cm": 10.0, "D_cm": D, "A_cm2": math.pi * D * D / 4.0,
                 "phi": 0.20, "k_mD": 100.0},
        "operating": {"q_ml_min": 1.0, "P_back_bar": 1.0,
                      "t_total_min": 60.0},
        "numerical": {"N_cells": 40},
    }


def simulate(inp, sim_id):
    """Truth from the prior and one noisy dataset; seeded by sim_id."""
    from utils.twophase_solver import run_forward

    rng = np.random.default_rng(1000 + int(sim_id))
    truth = {n: float(rng.uniform(*PRIOR[n])) for n in PARAMS}
    run = copy.deepcopy(inp)
    run["kr"]["params"] = dict(truth)
    res = run_forward(run)
    t_full = np.asarray(res["t_min"], dtype=float)
    dp_full = np.asarray(res["dP_mbar"], dtype=float)
    idx = np.unique(np.linspace(0, len(t_full) - 1, N_POINTS).astype(int))
    dp = dp_full[idx] + rng.normal(0.0, SIGMA_MBAR, size=idx.size)
    return truth, t_full[idx], dp


def done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {int(r["sim"]) for r in csv.DictReader(f)}


def main():
    import logging

    from emcee.autocorr import integrated_time

    from utils.posterior import PosteriorProblem, run_chain, chain_arrays

    logging.getLogger("emcee.autocorr").setLevel(logging.ERROR)

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=100,
                    help="total number of simulations (default 100)")
    ap.add_argument("--workers", type=int, default=0,
                    help="CPU processes (default: all cores minus one)")
    ap.add_argument("--out", default="sbc_results.csv")
    args = ap.parse_args()

    n_workers = (max(1, (os.cpu_count() or 2) - 1) if args.workers <= 0
                 else int(args.workers))
    pool = None
    if n_workers > 1:
        from multiprocessing import Pool
        pool = Pool(n_workers)

    inp = default_inputs()
    finished = done_ids(args.out)
    todo = [i for i in range(int(args.n)) if i not in finished]
    print(f"SBC: {len(finished)} simulations already in {args.out}, "
          f"{len(todo)} to run · {N_WALKERS} walkers × {N_STEPS} steps · "
          f"{n_workers} workers")

    fields = (["sim", "seconds", "tau_max", "accept"]
              + [f"true_{n}" for n in PARAMS]
              + [f"rank_{n}" for n in PARAMS]
              + [f"p5_{n}" for n in PARAMS]
              + [f"p95_{n}" for n in PARAMS])
    new_file = not os.path.exists(args.out)
    t_all = time.perf_counter()
    try:
        for k, sim in enumerate(todo, start=1):
            t0 = time.perf_counter()
            truth, t, dp = simulate(inp, sim)
            problem = PosteriorProblem(
                inp, t, dp, [True] * 4, sigma_mbar=SIGMA_MBAR,
                truth_params=truth, start_params=truth, bounds=PRIOR)
            sampler = run_chain(problem, N_WALKERS, N_STEPS, seed=sim,
                                pool=pool)
            arrays = chain_arrays(sampler)
            chain = arrays["chain"]
            tau = integrated_time(chain, quiet=True)
            post = chain[BURN:].reshape(-1, chain.shape[2])
            keep = np.linspace(0, post.shape[0] - 1, N_DRAWS).astype(int)
            draws = post[keep]

            row = {"sim": sim,
                   "seconds": round(time.perf_counter() - t0, 1),
                   "tau_max": round(float(np.max(tau)), 2),
                   "accept": round(float(np.mean(arrays["accept"])), 3)}
            for j, n in enumerate(PARAMS):
                row[f"true_{n}"] = truth[n]
                row[f"rank_{n}"] = int(np.sum(draws[:, j] < truth[n]))
                lo, hi = np.percentile(post[:, j], [5, 95])
                row[f"p5_{n}"] = float(lo)
                row[f"p95_{n}"] = float(hi)

            with open(args.out, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if new_file:
                    w.writeheader()
                    new_file = False
                w.writerow(row)

            el = time.perf_counter() - t_all
            left = el / k * (len(todo) - k)
            print(f"sim {sim:4d} done in {row['seconds']:6.1f} s | tau "
                  f"{row['tau_max']:6.1f} | {k}/{len(todo)} | about "
                  f"{left / 3600:.1f} h left", flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Finished simulations are saved; run the same "
              "command to continue.")
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":      # required for multiprocessing on Windows
    main()