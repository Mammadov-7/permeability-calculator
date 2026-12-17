"""
Posterior prediction and forecast testing (Step 3.4).

The posterior from Step 3.3 says which kr parameter sets fit the data.
This module turns it into predictions: each of a few hundred posterior
draws is run through the forward simulator, and the spread of the
results is the prediction's uncertainty.

Prediction bands
    model band      the spread of the simulated dP curves (parameter
                    uncertainty only)
    predictive band the same curves with measurement noise added, one
                    draw of noise per curve (the posterior predictive
                    distribution: what a repeat measurement could show).
                    Measured points are compared against this band.

Forecast test (blind test / hindcast)
    History matching practice is to judge a model by how well it predicts
    data it was not fitted to. With a split time set on the Posterior
    page, the chain is fitted only to the points up to that time (the
    history period) and the later points are held out. Two numbers then
    score the forecast on the held-out points:

      coverage    share of held-out points inside the 90% predictive band
                  (about 90% for a calibrated forecast)
      CRPS        continuous ranked probability score (Gneiting & Raftery
                  2007), in mbar, lower is better. It rewards a band that
                  is both centred and narrow. For a single best-fit curve
                  the CRPS reduces to the absolute error, so the two can
                  be compared directly: the "best fit" column uses the
                  highest-posterior sample (MAP) of the same chain.

Derived quantities (breakthrough time, final recovery factor) come from
the same forward runs as Step 3.2's Monte Carlo (utils.uncertainty).
"""

import copy

import numpy as np

from utils.posterior import SIGMA_NAME, diagnose, flat_samples
from utils.twophase import kr_curves
from utils.uncertainty import percentile_band, run_monte_carlo

DEFAULT_DRAWS = 200
LO_PCT, HI_PCT = 5.0, 95.0


def _draws(result, n, seed):
    """n whole rows of the posterior: kr parameter dicts and sigmas."""
    prob, arrays = result["problem"], result["arrays"]
    s = prob.to_display(flat_samples(arrays, diagnose(arrays)))
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(s.shape[0], size=int(n), replace=s.shape[0] < int(n))
    names = list(prob.display_names)
    params, sigmas = [], []
    for i in idx:
        row = dict(prob.fixed)
        for j, name in enumerate(names):
            if name != SIGMA_NAME:
                row[name] = float(s[i, j])
        params.append(row)
        sigmas.append(float(s[i, names.index(SIGMA_NAME)])
                      if SIGMA_NAME in names else prob.sigma_known)
    return params, np.asarray(sigmas, dtype=float)


def map_params(result):
    """Highest-posterior sample after burn-in (the chain's best fit)."""
    prob, arrays = result["problem"], result["arrays"]
    diag = diagnose(arrays)
    lp = arrays["log_prob"][diag["burn"]:]
    ch = arrays["chain"][diag["burn"]:]
    i, w = np.unravel_index(int(np.nanargmax(lp)), lp.shape)
    params, _ = prob.unpack(ch[i, w])
    return params


def _single_run(inp, params):
    from utils.twophase_solver import run_forward
    run = copy.deepcopy(inp)
    run["kr"]["params"] = dict(params)
    return run_forward(run)


def _curve(res):
    return (np.asarray(res["t_min"], dtype=float),
            np.asarray(res["dP_mbar"], dtype=float))


def crps_ensemble(members, y):
    """
    CRPS of an ensemble forecast for one observation y:
    mean|X - y| - 0.5 mean|X - X'| (Gneiting & Raftery 2007).
    Computed in O(m log m) from the sorted members.
    """
    x = np.sort(np.asarray(members, dtype=float))
    m = x.size
    term1 = np.mean(np.abs(x - y))
    # sum_{i,j}|x_i - x_j| = 2 * sum_i (2i - m + 1) x_(i), i = 0..m-1
    k = np.arange(m)
    term2 = 2.0 * np.sum((2 * k - m + 1) * x) / (m * m)
    return float(term1 - 0.5 * term2)


def posterior_prediction(result, n_draws=DEFAULT_DRAWS, seed=0,
                         on_sample=None):
    """
    Run n_draws posterior draws forward and assemble bands, derived
    quantities and (with a split) forecast scores.
    """
    prob = result["problem"]
    params, sigmas = _draws(result, n_draws, seed)
    mc = run_monte_carlo(prob.inp, params, on_sample=on_sample,
                         t_obs=prob.t_all)
    if mc["dp"].size == 0:
        raise RuntimeError("Every forward run failed.")
    ok = [i for i, p in enumerate(params) if p in mc["params"]]
    sig = sigmas[ok] if len(ok) == mc["dp"].shape[0] else \
        np.full(mc["dp"].shape[0], float(np.median(sigmas)))

    rng = np.random.default_rng(int(seed) + 1)
    t_grid = mc["t_grid"]
    model = mc["dp"]                                          # (K, G)
    noisy = model + sig[:, None] * rng.standard_normal(model.shape)

    t_obs, y_obs = prob.t_all, prob.dp_all
    model_obs = mc["dp_obs"]                                  # (K, n_obs)
    pred_obs = model_obs + sig[:, None] * rng.standard_normal(
        model_obs.shape)

    out = {
        "t_grid": t_grid,
        "model_band": percentile_band(model, LO_PCT, HI_PCT),
        "pred_band": percentile_band(noisy, LO_PCT, HI_PCT),
        "t_obs": t_obs, "y_obs": y_obs, "t_split": prob.t_split,
        "bt_time": mc["bt_time"], "rf_final": mc["rf_final"],
        "n_ok": int(model.shape[0]), "n_failed": int(mc["n_failed"]),
        "params": mc["params"], "inp": prob.inp,
    }

    # Best fit (MAP) and, for synthetic data, the truth.
    map_obs = None
    try:
        map_res = _single_run(prob.inp, map_params(result))
        out["map_curve"] = _curve(map_res)
        from utils.twophase_solver import dp_at
        map_obs = dp_at(map_res, t_obs)
    except Exception:
        out["map_curve"] = None
    out["truth_curve"] = None
    if prob.truth_params:
        try:
            out["truth_curve"] = _curve(_single_run(
                prob.inp, {**prob.fixed, **prob.truth_params}))
        except Exception:
            pass

    # Scores on the held-out points, and on the history for reference.
    lo = np.percentile(pred_obs, LO_PCT, axis=0)
    hi = np.percentile(pred_obs, HI_PCT, axis=0)
    inside = (y_obs >= lo) & (y_obs <= hi)
    crps = np.array([crps_ensemble(pred_obs[:, j], y_obs[j])
                     for j in range(y_obs.size)])
    map_abs = (np.abs(map_obs - y_obs) if map_obs is not None
               else np.full(y_obs.size, np.nan))

    def _score(mask):
        if not np.any(mask):
            return None
        return {"n": int(np.sum(mask)),
                "coverage": float(np.mean(inside[mask])),
                "crps": float(np.mean(crps[mask])),
                "map_mae": float(np.nanmean(map_abs[mask]))}

    if prob.t_split is not None:
        held = t_obs > prob.t_split
        out["score_history"] = _score(~held)
        out["score_heldout"] = _score(held)
    else:
        out["score_history"] = _score(np.ones(y_obs.size, dtype=bool))
        out["score_heldout"] = None
    return out


def kr_bands(pred, n_points=200):
    """90% bands of kr_inj and kr_disp over S_inj from the same draws."""
    inp = pred["inp"]
    rows_i, rows_d, S = [], [], None
    for p in pred["params"]:
        run = copy.deepcopy(inp)
        run["kr"]["params"] = dict(p)
        c = kr_curves(run, n_points=n_points)
        S = c["S_inj"]
        rows_i.append(c["kr_inj"])
        rows_d.append(c["kr_disp"])
    return {"S_inj": S,
            "inj": percentile_band(np.array(rows_i), LO_PCT, HI_PCT),
            "disp": percentile_band(np.array(rows_d), LO_PCT, HI_PCT),
            "S_inj_r": inp["S_inj_r"], "S_disp_r": inp["S_disp_r"]}


def interval(values):
    """(median, 5%, 95%) ignoring NaN, or NaNs when empty."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan, np.nan)
    return (float(np.median(v)), float(np.percentile(v, LO_PCT)),
            float(np.percentile(v, HI_PCT)))