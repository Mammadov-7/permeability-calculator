"""
Bayesian posterior sampling of kr parameters (Step 3.3).

Steps 3.1 and 3.2 approximated the uncertainty in the fitted kr
parameters by the spread of a few optimizers. That spread collapses when
the optimizers agree on a wrong answer. This module samples the full
posterior instead: every parameter set consistent with the pressure data,
weighted by how well it fits.

Method (design agreed 7 Dec 2026 from how established tools do it)
-----------------------------------------------------------------
Sampler     emcee's ensemble sampler (Goodman & Weare 2010) — the
            default sampler in UQLab. Robust to strongly correlated
            parameters such as kr_inj_max against n_disp.

Moves       Differential-evolution moves by default: DEMove 80% plus
            DESnookerMove 20%, the mixture emcee's own "Using different
            moves" tutorial uses (zfit and SATLAS2 offer the same mix).
            Measured on the real solver (16 Dec 2026; H2/brine, 1% noise,
            32 walkers x 2,000 steps, same data, start and seed): tau
            about 35 steps and settled, against about 97 and still rising
            with emcee's default stretch move — at least 2.8x fewer
            steps for the same number of independent samples. The
            stretch move stays available (moves="stretch").

Likelihood  Gaussian, independent errors with constant sigma — the same
            noise model generate_synthetic_data uses and Dakota assumes:

                ln L = -n ln(sigma) - SSE / (2 sigma^2)

            SSE is computed exactly as fit_kr computes it: one forward run,
            simulated dP interpolated to the measurement times. So
            SSE / sigma^2 here is the same chi-squared the Comparison page
            reports.

Sigma       Synthetic data: fixed at the known noise level.
            Uploaded data: sampled jointly with the kr parameters as an
            extra parameter ln(sigma) with a flat prior (UQLab's default
            treats the noise level as unknown in the same way).

Priors      Flat within each kr parameter's model bounds; flat in ln(sigma)
            between sigma_hat/10 and sigma_hat*10 when sigma is sampled.

Start       Walkers start in a small ball around the best optimizer fit,
            as Dakota does with its optional pre-solve to the most
            probable point. This shortens burn-in; it does not bias the
            result once the chain has run for many autocorrelation times.

Convergence The integrated autocorrelation time tau (emcee's recommended
            diagnostic). A chain counts as converged when it is at least
            50 tau long. Burn-in is 2 tau when tau can be estimated, else
            the first half of the chain (UQLab's default).

Pure NumPy / emcee; no Streamlit.
"""

import copy
import json
import math

import numpy as np

from utils.kr_models import get_model_class

CONVERGENCE_FACTOR = 50          # chain must be >= this many tau long
DEFAULT_MOVES = "de"             # see "Moves" above
MOVES_ATTR = "coreflood_moves"   # .h5 attribute recording the move set
MOVE_LABELS = {"de": "DE moves", "stretch": "stretch move"}


def acceptance_note(acc, moves):
    """
    Plain-language reading of the mean acceptance fraction.

    emcee's published rule of thumb (Foreman-Mackey et al. 2013, after
    Gelman, Roberts & Gilks 1996) is 0.2-0.5. The stretch move has no step
    size to tune, so a value somewhat above 0.5 is not a fault in itself;
    the autocorrelation time decides whether the chain is long enough.
    DE moves scale their jump by 2.38/sqrt(2 d), the random-walk
    optimal-scaling rule, which aims at an acceptance near 0.23.
    """
    if moves == "de" and 0.15 <= acc <= 0.5:
        return "normal for DE moves, whose step size aims at about 0.23"
    if moves == "de" and acc < 0.15:
        return "low even for DE moves — τ will be long"
    if 0.2 <= acc <= 0.5:
        return "within emcee's suggested 0.2–0.5"
    if 0.5 < acc <= 0.7:
        return ("a little above emcee's suggested 0.2–0.5 — normal for "
                "this sampler; τ decides convergence")
    if acc < 0.2:
        return "low — walkers rarely move; τ will be long"
    return ("very high — nearly every step is accepted, so the data "
            "barely constrains some direction")


def make_moves(moves):
    """emcee move set for a name: "de" (default) or "stretch"."""
    import emcee
    if moves == "de":
        return [(emcee.moves.DEMove(), 0.8),
                (emcee.moves.DESnookerMove(), 0.2)]
    if moves == "stretch":
        return None                      # emcee's default StretchMove
    raise ValueError(f"Unknown move set: {moves!r}")
SIGMA_NAME = "sigma_mbar"        # display name for the sampled noise level
LN_SIGMA_NAME = "ln_sigma"       # internal sampled coordinate


# -- Problem definition ------------------------------------------------------
class PosteriorProblem:
    """
    Everything needed to evaluate the posterior at a parameter vector.

    Picklable (plain data plus methods), so emcee can farm log_prob out to
    a multiprocessing pool in the local run script.
    """

    def __init__(self, inp, t_min, dp_measured, fit_mask,
                 sigma_mbar=None, sigma_hat=None, truth_params=None,
                 start_params=None, bounds=None, t_split=None):
        self.inp = copy.deepcopy(inp)
        # The whole record is kept (t_all, dp_all). With t_split set, only
        # the points up to t_split are fitted (the history period) and the
        # rest are held out to test the forecast (Step 3.4). self.t and
        # self.dp are the fitted points, so the likelihood is unchanged.
        self.t_all = np.asarray(t_min, dtype=float)
        self.dp_all = np.asarray(dp_measured, dtype=float)
        self.t_split = (float(t_split) if t_split is not None
                        and t_split < float(self.t_all.max()) else None)
        hist = (self.t_all <= self.t_split if self.t_split is not None
                else np.ones(self.t_all.size, dtype=bool))
        self.t = self.t_all[hist]
        self.dp = self.dp_all[hist]
        self.n = int(self.t.size)
        self.fit_mask = [bool(m) for m in fit_mask]
        self.truth_params = dict(truth_params) if truth_params else None
        self.start_params = (dict(start_params) if start_params
                             else dict(self.inp["kr"]["params"]))

        self.model_name = self.inp["kr"]["model"]
        model_cls = get_model_class(self.model_name)
        self.param_names = list(model_cls.parameter_names)
        if len(self.fit_mask) != len(self.param_names):
            raise ValueError("fit_mask length does not match the model.")
        self.free_names = [n for n, m in zip(self.param_names, self.fit_mask)
                           if m]
        if not self.free_names:
            raise ValueError("At least one parameter must be free.")
        if self.n < len(self.free_names) + 2:
            raise ValueError(
                f"The history period holds {self.n} "
                f"point{'s' if self.n != 1 else ''}; at least "
                f"{len(self.free_names) + 2} are needed to fit "
                f"{len(self.free_names)} parameters. Move the split later.")
        # Prior bounds: the kr model's own bounds unless overridden (the
        # calibration check in tools/run_sbc.py uses a narrower range).
        self.bounds_override = ({k: tuple(map(float, v))
                                 for k, v in bounds.items()}
                                if bounds else None)
        src = self.bounds_override or model_cls.parameter_bounds
        self.bounds = [tuple(map(float, src[n])) for n in self.free_names]
        self.fixed = {n: float(self.inp["kr"]["params"][n])
                      for n in self.param_names}

        # Noise: known (synthetic) or sampled (uploaded).
        self.sigma_known = (float(sigma_mbar)
                            if sigma_mbar is not None and sigma_mbar > 0
                            else None)
        self.sample_sigma = self.sigma_known is None
        if self.sample_sigma:
            if sigma_hat is None or not (sigma_hat > 0):
                raise ValueError("Sampling sigma needs a positive sigma_hat "
                                 "(estimated from the best fit).")
            self.sigma_hat = float(sigma_hat)
            self.ln_sigma_bounds = (math.log(self.sigma_hat / 10.0),
                                    math.log(self.sigma_hat * 10.0))
        else:
            self.sigma_hat = self.sigma_known
            self.ln_sigma_bounds = None

    # -- Coordinates --------------------------------------------------------
    @property
    def ndim(self):
        return len(self.free_names) + (1 if self.sample_sigma else 0)

    @property
    def coord_names(self):
        """Names of the sampled coordinates, in theta order."""
        return self.free_names + ([LN_SIGMA_NAME] if self.sample_sigma
                                  else [])

    @property
    def display_names(self):
        """Names for tables and plots (sigma shown in mbar, not ln)."""
        return self.free_names + ([SIGMA_NAME] if self.sample_sigma else [])

    def unpack(self, theta):
        """theta -> (full kr parameter dict, sigma in mbar)."""
        params = dict(self.fixed)
        k = len(self.free_names)
        for j, name in enumerate(self.free_names):
            params[name] = float(theta[j])
        sigma = (math.exp(float(theta[k])) if self.sample_sigma
                 else self.sigma_known)
        return params, sigma

    def to_display(self, samples):
        """Sampled coordinates -> display units (ln sigma -> sigma)."""
        s = np.array(samples, dtype=float, copy=True)
        if self.sample_sigma:
            s[..., -1] = np.exp(s[..., -1])
        return s

    # -- Densities ------------------------------------------------------------
    def log_prior(self, theta):
        for j, (lo, hi) in enumerate(self.bounds):
            if not (lo <= theta[j] <= hi):
                return -np.inf
        if self.sample_sigma:
            lo, hi = self.ln_sigma_bounds
            if not (lo <= theta[-1] <= hi):
                return -np.inf
        return 0.0

    def sse(self, params):
        """Sum of squared dP residuals, computed exactly as fit_kr does."""
        from utils.twophase_solver import run_forward
        run_inputs = copy.deepcopy(self.inp)
        run_inputs["kr"]["params"] = dict(params)
        res = run_forward(run_inputs)
        sim = np.interp(self.t, res["t_min"], res["dP_mbar"])
        return float(np.sum((sim - self.dp) ** 2))

    def log_prob(self, theta):
        """
        ln posterior (up to a constant) and the SSE as an emcee blob.
        A failed forward run is treated as zero posterior probability.
        """
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf, np.nan
        params, sigma = self.unpack(theta)
        try:
            sse = self.sse(params)
        except Exception:
            return -np.inf, np.nan
        if not np.isfinite(sse):
            return -np.inf, np.nan
        ll = -self.n * math.log(sigma) - 0.5 * sse / sigma ** 2
        return lp + ll, sse

    # -- Starting ensemble ----------------------------------------------------
    def initial_walkers(self, nwalkers, rel_scale=0.01, seed=0):
        """
        A small Gaussian ball around start_params (normally the best
        optimizer fit), kept strictly inside the bounds.
        """
        rng = np.random.default_rng(int(seed))
        centre = [float(self.start_params[n]) for n in self.free_names]
        p0 = np.empty((int(nwalkers), self.ndim))
        for j, (c, (lo, hi)) in enumerate(zip(centre, self.bounds)):
            width = max(abs(c) * rel_scale, (hi - lo) * 1e-4)
            p0[:, j] = np.clip(c + width * rng.standard_normal(nwalkers),
                               lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
        if self.sample_sigma:
            lo, hi = self.ln_sigma_bounds
            p0[:, -1] = np.clip(
                math.log(self.sigma_hat) + 0.05 * rng.standard_normal(nwalkers),
                lo + 1e-9, hi - 1e-9)
        return p0

    # -- Serialisation (problem file for the local run script) ---------------
    def to_dict(self):
        return {
            "format": "coreflood-posterior-problem/1",
            "inp": self.inp,
            "t_min": self.t_all.tolist(),
            "dp_measured": self.dp_all.tolist(),
            "t_split": self.t_split,
            "fit_mask": self.fit_mask,
            "sigma_mbar": self.sigma_known,
            "sigma_hat": self.sigma_hat,
            "truth_params": self.truth_params,
            "start_params": self.start_params,
            "bounds": self.bounds_override,
        }

    def to_json(self):
        return json.dumps(self.to_dict(), default=_json_default, indent=1)

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != "coreflood-posterior-problem/1":
            raise ValueError("Not a CoreFlood Lab posterior problem file.")
        return cls(d["inp"], d["t_min"], d["dp_measured"], d["fit_mask"],
                   sigma_mbar=d.get("sigma_mbar"),
                   sigma_hat=d.get("sigma_hat"),
                   truth_params=d.get("truth_params"),
                   start_params=d.get("start_params"),
                   bounds=d.get("bounds"),
                   t_split=d.get("t_split"))

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o).__name__}")


# -- Building a problem from a Comparison run --------------------------------
def problem_from_comparison(inp, data, runs, fit_mask, t_split=None):
    """
    Assemble a PosteriorProblem from what the Comparison page stores:
    cmp_data (times, measured dP, sigma, truth), cmp_runs (start from the
    best fit) and cmp_mask.
    """
    fitted = [r for r in runs if r.get("fitted_params")]
    best = min(fitted, key=lambda r: r["sse"]) if fitted else None
    start = dict(best["fitted_params"]) if best else None

    sigma_known = data.get("sigma_mbar")
    sigma_hat = None
    if not (sigma_known and sigma_known > 0):
        sigma_known = None
        n_free = sum(1 for m in fit_mask if m)
        dof = max(int(data["n_points"]) - n_free, 1)
        if best is not None and best["sse"] > 0:
            sigma_hat = math.sqrt(float(best["sse"]) / dof)

    return PosteriorProblem(
        inp, data["t_min"], data["dp_measured"], fit_mask,
        sigma_mbar=sigma_known, sigma_hat=sigma_hat,
        truth_params=data.get("truth_params"), start_params=start,
        t_split=t_split,
    )


# -- Running ------------------------------------------------------------------
def make_sampler(problem, nwalkers, backend=None, pool=None, seed=None,
                 moves=DEFAULT_MOVES):
    """
    emcee copies NumPy's global random state when the sampler is created,
    so without an explicit seed two runs differ even with the same start.
    Passing seed makes the whole run reproducible. When resuming from a
    backend, leave seed as None so the saved random state carries on.
    """
    import emcee
    sampler = emcee.EnsembleSampler(
        int(nwalkers), problem.ndim, problem.log_prob,
        backend=backend, pool=pool, blobs_dtype=[("sse", float)],
        moves=make_moves(moves),
    )
    if seed is not None:
        sampler.random_state = np.random.RandomState(int(seed)).get_state()
    return sampler


def run_chain(problem, nwalkers, nsteps, p0=None, seed=0, backend=None,
              pool=None, on_step=None, moves=DEFAULT_MOVES):
    """
    Run (or, with a backend that already holds steps and p0=None, resume)
    an emcee chain. on_step(i, nsteps, sampler) is called after each step.
    """
    resuming = (p0 is None and backend is not None
                and backend.iteration > 0)
    sampler = make_sampler(problem, nwalkers, backend=backend, pool=pool,
                           seed=None if resuming else seed, moves=moves)
    if p0 is None:
        if resuming:
            p0 = backend.get_last_sample()
        else:
            p0 = problem.initial_walkers(nwalkers, seed=seed)
    for i, _ in enumerate(sampler.sample(p0, iterations=int(nsteps)),
                          start=1):
        if on_step is not None:
            on_step(i, int(nsteps), sampler)
    return sampler


# -- Diagnostics and summaries ------------------------------------------------
def chain_arrays(source):
    """
    Pull the arrays out of an emcee sampler or backend, so results from an
    in-app run and from an uploaded .h5 file are handled identically.
    """
    chain = np.asarray(source.get_chain())               # (steps, walkers, ndim)
    log_prob = np.asarray(source.get_log_prob())         # (steps, walkers)
    blobs = source.get_blobs()
    sse = (np.asarray(blobs["sse"]) if blobs is not None
           and blobs.dtype.names and "sse" in blobs.dtype.names
           else np.full(log_prob.shape, np.nan))
    if hasattr(source, "acceptance_fraction"):
        accept = np.asarray(source.acceptance_fraction)
    else:
        accept = np.asarray(source.accepted) / max(int(source.iteration), 1)
    return {"chain": chain, "log_prob": log_prob, "sse": sse,
            "accept": accept}


def diagnose(arrays):
    """
    Autocorrelation time, convergence verdict, burn-in and thinning.

    tau is estimated with emcee's integrated_time in quiet mode, so a short
    chain still yields a (lower-bound) estimate instead of an error; the
    verdict only reads "converged" when the chain is >= 50 tau long.
    """
    import logging
    from emcee.autocorr import integrated_time

    chain = arrays["chain"]
    n_steps = chain.shape[0]
    tau = np.full(chain.shape[2], np.nan)
    if n_steps >= 10:
        # quiet=True still logs a "chain too short" warning; the verdict
        # below reports that properly, so keep the console clean.
        log = logging.getLogger("emcee.autocorr")
        level = log.level
        log.setLevel(logging.ERROR)
        try:
            tau = integrated_time(chain, quiet=True)
        except Exception:
            pass
        finally:
            log.setLevel(level)
    tau_max = float(np.nanmax(tau)) if np.isfinite(tau).any() else np.nan
    steps_per_tau = (n_steps / tau_max if np.isfinite(tau_max)
                     and tau_max > 0 else np.nan)
    converged = bool(np.isfinite(steps_per_tau)
                     and steps_per_tau >= CONVERGENCE_FACTOR)

    if converged:
        burn = int(math.ceil(2.0 * tau_max))
        thin = max(1, int(0.5 * float(np.nanmin(tau))))
    else:
        burn = n_steps // 2
        thin = 1
    burn = min(burn, max(n_steps - 1, 0))
    return {
        "n_steps": int(n_steps), "n_walkers": int(chain.shape[1]),
        "tau": tau, "tau_max": tau_max, "steps_per_tau": steps_per_tau,
        "converged": converged, "burn": int(burn), "thin": int(thin),
        "accept_mean": float(np.mean(arrays["accept"])),
    }


def flat_samples(arrays, diag):
    """Post-burn-in, thinned samples flattened across walkers."""
    c = arrays["chain"][diag["burn"]::diag["thin"]]
    return c.reshape(-1, c.shape[-1])


def summary_rows(problem, samples_display, lo_pct=5.0, hi_pct=95.0):
    """
    One row per sampled quantity: median, 90% credible interval, width as
    % of median and, when truth is known, whether the interval covers it.
    """
    rows = []
    truth = problem.truth_params or {}
    for j, name in enumerate(problem.display_names):
        v = samples_display[:, j]
        med = float(np.median(v))
        lo = float(np.percentile(v, lo_pct))
        hi = float(np.percentile(v, hi_pct))
        row = {"parameter": name, "median": med, "p5": lo, "p95": hi,
               "width_pct_of_median": ((hi - lo) / abs(med) * 100.0
                                       if med else np.nan)}
        t = (truth.get(name) if name != SIGMA_NAME else None)
        if t is not None:
            t = float(t)
            row["truth"] = t
            # A truth sitting exactly on a prior bound (e.g. kr_max = 1.0)
            # can never lie strictly inside a percentile interval, so it
            # is reported as "at bound" instead of a misleading "no".
            b_lo, b_hi = problem.bounds[j]
            tol = 1e-9 * (b_hi - b_lo)
            if abs(t - b_lo) <= tol or abs(t - b_hi) <= tol:
                row["truth_inside_90pct"] = "at bound"
            else:
                row["truth_inside_90pct"] = "yes" if lo <= t <= hi else "no"
        rows.append(row)
    return rows


def correlation_matrix(samples_display):
    if samples_display.shape[0] < 3:
        return np.full((samples_display.shape[1],) * 2, np.nan)
    return np.corrcoef(samples_display.T)


def posterior_draws(result, n, seed=0):
    """
    n parameter dicts drawn from a posterior result (as stored by the
    Posterior page), for forward Monte Carlo in Step 3.2. Draws whole rows,
    so correlated parameters stay correlated. The noise level, if it was
    sampled, is dropped — it is not a kr parameter.
    """
    prob, arrays = result["problem"], result["arrays"]
    s = prob.to_display(flat_samples(arrays, diagnose(arrays)))
    names = [n_ for n_ in prob.display_names if n_ != SIGMA_NAME]
    cols = [prob.display_names.index(n_) for n_ in names]
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(s.shape[0], size=int(n), replace=s.shape[0] < int(n))
    return [{name: float(s[i, c]) for name, c in zip(names, cols)}
            for i in idx]


def estimate_minutes(nwalkers, nsteps, forward_time_s):
    """Wall time of a serial run: one forward call per walker per step."""
    return float(nwalkers) * float(nsteps) * float(forward_time_s) / 60.0


# -- Reading a chain produced by the local run script --------------------------
PROBLEM_ATTR = "coreflood_problem"


def load_h5(path):
    """
    Open a .h5 chain written by tools/run_posterior.py. Returns
    (problem, arrays). The problem definition travels inside the file as
    an attribute, so one upload is enough.
    """
    import emcee
    import h5py
    with h5py.File(path, "r") as f:
        if PROBLEM_ATTR not in f.attrs:
            raise ValueError("This .h5 file was not written by "
                             "tools/run_posterior.py (no problem record).")
        text = f.attrs[PROBLEM_ATTR]
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        # Files written before 16 Dec 2026 carry no move record; they
        # used the stretch move.
        moves = f.attrs.get(MOVES_ATTR, "stretch")
        if isinstance(moves, bytes):
            moves = moves.decode("utf-8")
    problem = PosteriorProblem.from_json(text)
    backend = emcee.backends.HDFBackend(path, read_only=True)
    if backend.iteration == 0:
        raise ValueError("The chain in this file has no steps yet.")
    arrays = chain_arrays(backend)
    arrays["moves"] = str(moves)
    return problem, arrays