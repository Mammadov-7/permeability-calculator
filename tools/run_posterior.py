"""
Run a full MCMC posterior chain on your own computer (Step 3.3).

The Posterior page in the app can only run short previews: Streamlit
Cloud stops a script after roughly 30 minutes, and a converged chain
needs hours. This script runs the same chain locally, uses several CPU
cores, saves every step to an HDF5 file, and can resume after a crash or
a sleeping laptop. Upload the finished .h5 file to the Posterior page to
see the results.

Usage (from the repository root, with the venv active):

    python tools/run_posterior.py posterior_problem.json
    python tools/run_posterior.py posterior_problem.json --workers 6
    python tools/run_posterior.py posterior_problem.json --out mychain.h5
    python tools/run_posterior.py posterior_problem.json --moves stretch

Moves: differential-evolution moves by default (see utils/posterior.py);
--moves stretch uses emcee's original stretch move instead.

Run the same command again to resume: if the output file already holds
steps for this problem, sampling continues from the last step.

Stopping rule: the chain stops when it is at least 50 autocorrelation
times long and the estimate of tau has changed by less than 1% since the
last check — emcee's recommended convergence criterion — or when
--max-steps is reached. Press Ctrl+C at any time; everything up to the
last completed step is already saved.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# Make the repository's utils package importable when run from anywhere.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main():
    import logging

    import emcee
    import h5py
    from emcee.autocorr import integrated_time

    # emcee logs a "chain too short" warning at every early check; the
    # progress line below already reports steps/tau against the target.
    logging.getLogger("emcee.autocorr").setLevel(logging.ERROR)

    from utils.posterior import (
        PosteriorProblem, make_sampler, CONVERGENCE_FACTOR, PROBLEM_ATTR,
        MOVES_ATTR, MOVE_LABELS, DEFAULT_MOVES,
    )

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("problem", help="problem file downloaded from the "
                                    "Posterior page (.json)")
    ap.add_argument("--out", default=None,
                    help="output .h5 file (default: next to the problem "
                         "file, same name)")
    ap.add_argument("--walkers", type=int, default=32,
                    help="number of walkers (default 32; at least 2x the "
                         "number of sampled parameters)")
    ap.add_argument("--max-steps", type=int, default=20000,
                    help="hard limit on steps (default 20000)")
    ap.add_argument("--check-every", type=int, default=100,
                    help="steps between convergence checks (default 100)")
    ap.add_argument("--workers", type=int, default=0,
                    help="CPU processes (default: all cores minus one; "
                         "1 = no parallelism)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moves", choices=sorted(MOVE_LABELS),
                    default=DEFAULT_MOVES,
                    help="proposal moves (default: de)")
    args = ap.parse_args()

    with open(args.problem, "r", encoding="utf-8") as f:
        problem_text = f.read()
    problem = PosteriorProblem.from_json(problem_text)

    out = args.out or os.path.splitext(args.problem)[0] + ".h5"
    nwalkers = max(int(args.walkers), 2 * problem.ndim)

    # Resume only when the file holds a chain for this same problem and
    # the same moves (a chain must not switch proposal halfway).
    backend = emcee.backends.HDFBackend(out)
    resume = False
    if os.path.exists(out):
        try:
            with h5py.File(out, "r") as f:
                same = f.attrs.get(PROBLEM_ATTR, None)
                old_moves = f.attrs.get(MOVES_ATTR, "stretch")
            if isinstance(same, bytes):
                same = same.decode("utf-8")
            if isinstance(old_moves, bytes):
                old_moves = old_moves.decode("utf-8")
            resume = (same == problem_text and backend.iteration > 0
                      and backend.shape == (nwalkers, problem.ndim))
            if resume and old_moves != args.moves:
                print(f"{out} holds a chain run with {old_moves!r} moves, "
                      f"not {args.moves!r}. Use --moves {old_moves} to "
                      f"resume it, or --out to start a new file.")
                sys.exit(1)
        except SystemExit:
            raise
        except Exception:
            resume = False
    if not resume:
        backend.reset(nwalkers, problem.ndim)
        with h5py.File(out, "a") as f:
            f.attrs[PROBLEM_ATTR] = problem_text
            f.attrs[MOVES_ATTR] = args.moves

    n_workers = (max(1, (os.cpu_count() or 2) - 1) if args.workers <= 0
                 else int(args.workers))

    print(f"Problem: {problem.model_name}, free = {problem.display_names}")
    print(f"Noise: {'known, sigma = %.4g mbar' % problem.sigma_known if not problem.sample_sigma else 'sampled jointly'}")
    print(f"Walkers: {nwalkers} · workers: {n_workers} · "
          f"moves: {MOVE_LABELS[args.moves]} · output: {out}")
    if resume:
        print(f"Resuming from step {backend.iteration}.")
        p0 = None
    else:
        p0 = problem.initial_walkers(nwalkers, seed=args.seed)
        print("Starting near the best optimizer fit.")

    pool = None
    if n_workers > 1:
        from multiprocessing import Pool
        pool = Pool(n_workers)

    # Fresh runs are seeded (reproducible); a resumed run continues the
    # random state saved in the file.
    sampler = make_sampler(problem, nwalkers, backend=backend, pool=pool,
                           seed=None if resume else args.seed,
                           moves=args.moves)
    start_state = p0 if p0 is not None else backend.get_last_sample()
    remaining = max(int(args.max_steps) - backend.iteration, 0)

    old_tau = np.inf
    t0 = time.perf_counter()
    done_here = 0
    try:
        for _ in sampler.sample(start_state, iterations=remaining):
            done_here += 1
            it = backend.iteration
            if it % args.check_every:
                continue
            tau = integrated_time(backend.get_chain(), quiet=True)
            tau_max = float(np.max(tau))
            rate = done_here / (time.perf_counter() - t0)
            accept = float(np.mean(backend.accepted / it))
            print(f"step {it:6d} | tau max {tau_max:7.1f} | "
                  f"steps/tau {it / tau_max:6.1f} (need "
                  f"{CONVERGENCE_FACTOR}) | acceptance {accept:.2f} | "
                  f"{rate:.2f} steps/s", flush=True)
            if (it >= CONVERGENCE_FACTOR * tau_max
                    and abs(old_tau - tau_max) / tau_max < 0.01):
                print("Converged: chain is at least 50 tau long and tau "
                      "has settled.")
                break
            old_tau = tau_max
        else:
            print(f"Reached --max-steps ({args.max_steps}) without "
                  f"meeting the convergence rule.")
    except KeyboardInterrupt:
        print(f"\nStopped by user at step {backend.iteration}. Everything "
              f"so far is saved; run the same command to resume.")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    print(f"Saved {backend.iteration} steps to {out}. Upload it on the "
          f"Posterior page for the parameter ranges, and on the History "
          f"Matching page for the forecast or fit check.")


if __name__ == "__main__":      # required for multiprocessing on Windows
    main()