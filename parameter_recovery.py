import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import pearsonr
from sys import path

# make sure integrators.py / parameters.py next to this file are importable
path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from integrators import (
    perfect_integrator,
    leaky_integrator,
    confirmation_weighted_integrator,
    normative_integrator,
    psi,
)
from parameters import MU_HIGH, MU_LOW, SIGMA_M, N_FRAMES, LAST_SWITCH_FRAME


def generate_trials(n_trials, h, n_frames=N_FRAMES, mu_high=MU_HIGH, mu_low=MU_LOW,
                    sigma_m=SIGMA_M, last_switch_frame=LAST_SWITCH_FRAME):
    """
    Generates stimulus sequences for n_trials trials, using the same rules as
    the experiment (sequence_generation.py):
      - the starting high side is random (50/50)
      - the boxes may swap with probability h before frames 2..last_switch_frame
        (1-indexed); no swaps after that

    Returns d_array of shape (n_trials, n_frames) and
    correct_side of shape (n_trials,) — 1 if Left is high on the FINAL frame, 0 if Right.

    n_trials : int
    h        : float — swap probability per frame
    """
    d_array      = np.zeros((n_trials, n_frames))
    correct_side = np.zeros(n_trials, dtype=int)

    for i in range(n_trials):
        left_is_high  = np.random.rand() < 0.5
        samples_left  = np.zeros(n_frames)
        samples_right = np.zeros(n_frames)

        for t in range(n_frames):
            if 0 < t < last_switch_frame and np.random.rand() < h:
                left_is_high = not left_is_high

            mu_left  = mu_high if left_is_high else mu_low
            mu_right = mu_low  if left_is_high else mu_high

            samples_left[t]  = np.random.normal(mu_left,  sigma_m)
            samples_right[t] = np.random.normal(mu_right, sigma_m)

        d_array[i]      = samples_left - samples_right
        correct_side[i] = 1 if left_is_high else 0

    return d_array, correct_side

def simulate_choices(d_array, integrator_fn, params):
    """
    Runs integrator_fn on each trial in d_array and returns binary choices.
    
    d_array       : array of shape (n_trials, n_frames)
    integrator_fn : one of perfect_integrator, leaky_integrator, etc.
    params        : dict of parameters for the integrator e.g. {"sigma": 10}
    returns       : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    """
    n_trials, n_frames = d_array.shape
    choices = np.zeros(n_trials, dtype=int)

    for i in range(n_trials):
        epsilon = np.random.normal(0, 1, n_frames)
        L       = integrator_fn(d_array[i], epsilon, **params)
        choices[i] = 1 if L > 0 else 0

    return choices

def compute_nll_perfect(params, d_array, choices):
    """
    Negative log likelihood for the perfect integrator.

    Rather than running the stochastic integrator, we use the analytical
    Gaussian form of L to compute P(Left) directly on each trial.

    L ~ N(L_clean, sigma_L^2) where:
        L_clean = sum of d(t) across frames        — noise free evidence
        sigma_L = sqrt(2 * sigma^2 * n_frames)     — accumulated noise std

    P(chose Left) = Phi(L_clean / sigma_L)
    where Phi is the standard normal CDF.

    params   : array [sigma]
    d_array  : array of shape (n_trials, n_frames)
    choices  : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    returns  : scalar NLL
    """
    sigma = params[0]

    n_trials, n_frames = d_array.shape

    # noise free evidence sum for each trial
    L_clean = d_array.sum(axis=1)                     # shape (n_trials,)

    # total accumulated noise std
    sigma_L = np.sqrt(2 * sigma**2 * n_frames)

    # guard against sigma = 0 — fully deterministic, CDF undefined
    if sigma_L == 0:
        p_left = (L_clean > 0).astype(float)
    else:
        p_left = norm.cdf(L_clean / sigma_L)          # shape (n_trials,)

    # probability assigned to the actual choice on each trial
    # if chose Left  (choice=1): probability is p_left
    # if chose Right (choice=0): probability is 1 - p_left
    p_choice = np.where(choices == 1, p_left, 1 - p_left)

    # clip to avoid log(0)
    p_choice = np.clip(p_choice, 1e-12, 1 - 1e-12)

    nll = -np.sum(np.log(p_choice))

    return nll

def fit_model_perfect(d_array, choices, n_restarts=3):
    """
    Fits the perfect integrator to data by minimizing NLL.
    Runs from n_restarts random starting points and returns
    the best result across all runs.

    d_array    : array of shape (n_trials, n_frames)
    choices    : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    n_restarts : int — number of random starting points
    returns    : best_sigma, best_nll
    """
    bounds = [(0.5, 50)]   # sigma cannot be 0 — likelihood degenerates

    best_nll    = np.inf
    best_params = None

    for _ in range(n_restarts):

        # random starting point within bounds
        sigma_init    = np.random.uniform(0.5, 50)
        initial_guess = np.array([sigma_init])

        result = minimize(
            fun     = compute_nll_perfect,
            x0      = initial_guess,
            args    = (d_array, choices),
            method  = 'L-BFGS-B',
            bounds  = bounds
        )

        if result.fun < best_nll:
            best_nll    = result.fun
            best_params = result.x

    return best_params[0], best_nll   # sigma_recovered, nll

def run_recovery_perfect(n_subjects=100, n_trials=200, h=0.1):
    """
    For each synthetic subject:
        1. Draw a true sigma from a truncated Gaussian
        2. Generate trials
        3. Simulate choices using the perfect integrator
        4. Fit the model to recover sigma
        5. Save true vs recovered

    n_subjects : int — number of synthetic subjects
    n_trials   : int — trials per subject
    h          : float — swap probability used to generate trials
    returns    : dataframe with columns [sigma_true, sigma_recovered, nll]
    """
    results = []

    for i in range(n_subjects):

        # --- step 1: draw true sigma ---
        # sample from N(10, 5^2) truncated to [0.5, 50]
        while True:
            sigma_true = np.random.normal(10, 5)
            if 0.5 <= sigma_true <= 50:
                break

        # --- step 2: generate trials ---
        d_array, correct_side = generate_trials(n_trials, h)

        # --- step 3: simulate choices ---
        choices = simulate_choices(
            d_array       = d_array,
            integrator_fn = perfect_integrator,
            params        = {"sigma": sigma_true}
        )

        # --- step 4: fit model ---
        sigma_recovered, nll = fit_model_perfect(d_array, choices)

        # --- step 5: save ---
        results.append({
            "sigma_true":      sigma_true,
            "sigma_recovered": sigma_recovered,
            "nll":             nll
        })

        if (i + 1) % 10 == 0:
            print(f"  subject {i+1}/{n_subjects} done")

    return pd.DataFrame(results)

def compute_nll_leaky(params, d_array, choices, n_frames=N_FRAMES):
    """
    Negative log likelihood for the leaky integrator.

    L_clean is a weighted sum of evidence where earlier frames
    are down-weighted by the leak:
        L_clean = Σ_t (1-k)^(n_frames-1-t) * d(t)

    sigma_L is the std of L due to accumulated noise, also decayed:
        sigma_L² = 2*sigma² * Σ_t (1-k)^(2*(n_frames-1-t))

    params  : array [sigma, k]
    d_array : array of shape (n_trials, n_frames)
    choices : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    returns : scalar NLL
    """
    sigma, k = params

    # decay weights for each frame — most recent frame has weight 1
    # frame 0 (oldest) has weight (1-k)^(n_frames-1)
    t       = np.arange(n_frames)
    weights = (1 - k) ** (n_frames - 1 - t)      # shape (n_frames,)

    # L_clean — weighted sum of evidence, different for each trial
    L_clean = d_array @ weights                   # shape (n_trials,)

    # sigma_L — same for every trial, depends only on sigma and k
    sigma_L = np.sqrt(2 * sigma**2 * np.sum(weights**2))

    if sigma_L == 0:
        p_left = (L_clean > 0).astype(float)
    else:
        p_left = norm.cdf(L_clean / sigma_L)

    p_choice = np.where(choices == 1, p_left, 1 - p_left)
    p_choice = np.clip(p_choice, 1e-12, 1 - 1e-12)

    return -np.sum(np.log(p_choice))

def fit_model_leaky(d_array, choices, n_restarts=3):
    """
    Fits the leaky integrator to data by minimizing NLL.
    Runs from n_restarts random starting points and returns
    the best result across all runs.

    d_array    : array of shape (n_trials, n_frames)
    choices    : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    n_restarts : int — number of random starting points
    returns    : best_sigma, best_k, best_nll
    """
    bounds = [
        (0.5, 50),   # sigma — same reasoning as perfect integrator
        (0.0, 0.99)  # k — 0 means no leak, 1 means full leak (memory of 1 frame)
    ]

    best_nll    = np.inf
    best_params = None

    for _ in range(n_restarts):

        # random starting points within bounds
        sigma_init = np.random.uniform(0.5, 50)
        k_init     = np.random.uniform(0.0, 0.99)
        initial_guess = np.array([sigma_init, k_init])

        result = minimize(
            fun    = compute_nll_leaky,
            x0     = initial_guess,
            args   = (d_array, choices),
            method = 'L-BFGS-B',
            bounds = bounds
        )

        if result.fun < best_nll:
            best_nll    = result.fun
            best_params = result.x

    best_sigma, best_k = best_params
    return best_sigma, best_k, best_nll

def run_recovery_leaky(n_subjects=100, n_trials=200, h=0.1):
    """
    For each synthetic subject:
        1. Draw true sigma and k from truncated Gaussians
        2. Generate trials
        3. Simulate choices using the leaky integrator
        4. Fit the model to recover sigma and k
        5. Save true vs recovered

    n_subjects : int — number of synthetic subjects
    n_trials   : int — trials per subject
    h          : float — swap probability used to generate trials
    returns    : dataframe with columns [sigma_true, sigma_recovered,
                                         k_true, k_recovered, nll]
    """
    results = []

    for i in range(n_subjects):

        # --- step 1: draw true parameters ---
        # sigma ~ N(10, 5^2) truncated to [0.5, 50]
        while True:
            sigma_true = np.random.normal(10, 5)
            if 0.5 <= sigma_true <= 50:
                break

        # k ~ N(0.2, 0.1^2) truncated to [0.0, 0.99]
        while True:
            k_true = np.random.normal(0.2, 0.1)
            if 0.0 <= k_true <= 0.99:
                break

        # --- step 2: generate trials ---
        d_array, correct_side = generate_trials(n_trials, h)

        # --- step 3: simulate choices ---
        choices = simulate_choices(
            d_array       = d_array,
            integrator_fn = leaky_integrator,
            params        = {"sigma": sigma_true, "k": k_true}
        )

        # --- step 4: fit model ---
        sigma_recovered, k_recovered, nll = fit_model_leaky(d_array, choices)

        # --- step 5: save ---
        results.append({
            "sigma_true":      sigma_true,
            "sigma_recovered": sigma_recovered,
            "k_true":          k_true,
            "k_recovered":     k_recovered,
            "nll":             nll
        })

        if (i + 1) % 10 == 0:
            print(f"  subject {i+1}/{n_subjects} done")

    return pd.DataFrame(results)

# ---------------------------------------------------------------------------
# Monte Carlo likelihood — shared by the confirmation and normative models
# ---------------------------------------------------------------------------
#
# For the perfect and leaky integrators, L is a linear function of the noise,
# so P(choose Left) has a closed form (above). For the confirmation-weighted
# and normative integrators it does not:
#   - confirmation: the sign and streak are computed on the NOISY evidence
#   - normative:    psi() is nonlinear
# So P(choose Left) is estimated by simulation:
#   1. Draw N_MC standard-normal noise sequences per trial ONCE, before fitting
#      (common random numbers). Reusing the same draws for every parameter
#      value makes the NLL a smooth-ish deterministic function of the
#      parameters instead of a different random number on each call.
#   2. Run the integrator on each noisy copy of the trial -> N_MC beliefs.
#   3. P(Left) = mean over copies of Phi(L / bw), a smoothed version of
#      "fraction of copies with L > 0". bw is a small fraction of the spread
#      of L, so it barely changes the probabilities but removes the jumps.
# Because sign flips still make the surface slightly bumpy, the fit uses a
# coarse grid search followed by Nelder-Mead (no gradients needed).

N_MC         = 200    # noise samples per trial
MC_BANDWIDTH = 0.05   # smoothing width, as a fraction of the std of L


def make_mc_noise(n_trials, n_frames=N_FRAMES, n_mc=N_MC):
    """Fixed standard-normal draws, shape (n_trials, n_mc, n_frames)."""
    return np.random.normal(0, 1, (n_trials, n_mc, n_frames))


def confirmation_dv_batch(d_noisy, phi):
    """
    Vectorized confirmation_weighted_integrator. d_noisy is the evidence
    AFTER internal noise has been added, shape (..., n_frames).
    Identical rule to integrators.confirmation_weighted_integrator
    (checked by check_batch_matches_reference).
    """
    s = np.sign(d_noisy)
    streak = np.zeros_like(d_noisy)
    for t in range(1, d_noisy.shape[-1]):
        same = (s[..., t] == s[..., t - 1]) & (s[..., t] != 0)
        streak[..., t] = np.where(same, streak[..., t - 1] + 1, 0)
    return (d_noisy + s * phi * streak).sum(axis=-1)


def normative_dv_batch(d_noisy, sigma, h, mu_high=MU_HIGH, mu_low=MU_LOW, sigma_m=SIGMA_M):
    """
    Vectorized normative_integrator. d_noisy is the evidence AFTER internal
    noise has been added, shape (..., n_frames). sigma is needed because the
    LLR coefficient depends on it (same as integrators.normative_integrator).
    """
    coef = (mu_high - mu_low) / (sigma_m ** 2 + sigma ** 2)
    L = np.zeros(d_noisy.shape[:-1])
    for t in range(d_noisy.shape[-1]):
        if t > 0:
            L = psi(L, h)
        L = L + coef * d_noisy[..., t]
    return L


def check_batch_matches_reference(n_trials=200, sigma=12.0, phi=4.0, h=0.15, tol=1e-8):
    """
    Sanity check: the vectorized versions above must give exactly the same
    belief as the reference functions in integrators.py for the same noise.
    Raises AssertionError if they disagree.
    """
    d_array, _ = generate_trials(n_trials, h=0.1)
    eps = np.random.normal(0, 1, (n_trials, N_FRAMES))
    d_noisy = d_array + np.sqrt(2) * sigma * eps

    ref_c = np.array([confirmation_weighted_integrator(d_array[i], eps[i], sigma, phi)
                      for i in range(n_trials)])
    ref_n = np.array([normative_integrator(d_array[i], eps[i], sigma, h)
                      for i in range(n_trials)])

    assert np.allclose(confirmation_dv_batch(d_noisy, phi), ref_c, atol=tol), \
        "confirmation_dv_batch does not match confirmation_weighted_integrator"
    assert np.allclose(normative_dv_batch(d_noisy, sigma, h), ref_n, atol=tol), \
        "normative_dv_batch does not match normative_integrator"
    print("Batch functions match integrators.py ✓")


def _mc_nll(dv, choices):
    """NLL from simulated beliefs dv of shape (n_trials, n_mc)."""
    bw = MC_BANDWIDTH * (dv.std() + 1e-12)
    p_left = norm.cdf(dv / bw).mean(axis=1)
    p_choice = np.where(choices == 1, p_left, 1 - p_left)
    p_choice = np.clip(p_choice, 1e-6, 1 - 1e-6)
    return -np.sum(np.log(p_choice))


def _fit_grid_then_nm(nll_fn, grids, bounds):
    """
    Evaluate nll_fn on the full grid, then refine the best point with
    bounded Nelder-Mead. Returns (best_params, best_nll).
    """
    mesh = np.array(np.meshgrid(*grids, indexing='ij')).reshape(len(grids), -1).T
    nlls = np.array([nll_fn(p) for p in mesh])
    x0 = mesh[np.argmin(nlls)]

    result = minimize(nll_fn, x0, method='Nelder-Mead', bounds=bounds,
                      options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 400})
    if result.fun <= nlls.min():
        return result.x, result.fun
    return x0, nlls.min()


# ---------------------------------------------------------------------------
# Confirmation-weighted integrator (Glickman, Moran & Usher, 2022)
#   free parameters: sigma (internal noise), phi (streak boost)
# ---------------------------------------------------------------------------

def compute_nll_confirmation(params, d_array, choices, eps):
    """
    Monte Carlo NLL for the confirmation-weighted integrator.

    params  : array [sigma, phi]
    d_array : array of shape (n_trials, n_frames)
    choices : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    eps     : fixed noise draws from make_mc_noise, shape (n_trials, n_mc, n_frames)
    returns : scalar NLL
    """
    sigma, phi = params
    d_noisy = d_array[:, None, :] + np.sqrt(2) * sigma * eps
    return _mc_nll(confirmation_dv_batch(d_noisy, phi), choices)


def fit_model_confirmation(d_array, choices, eps=None):
    """
    Fits sigma and phi by grid search + Nelder-Mead on the MC likelihood.
    returns : best_sigma, best_phi, best_nll
    """
    if eps is None:
        eps = make_mc_noise(d_array.shape[0], d_array.shape[1])

    bounds = [(0.5, 50), (0.0, 20.0)]
    grids  = [np.linspace(0.5, 50, 12), np.linspace(0.0, 20.0, 11)]

    (best_sigma, best_phi), best_nll = _fit_grid_then_nm(
        lambda p: compute_nll_confirmation(p, d_array, choices, eps), grids, bounds)
    return best_sigma, best_phi, best_nll


def run_recovery_confirmation(n_subjects=100, n_trials=200, h=0.1):
    """
    For each synthetic subject:
        1. Draw true sigma ~ N(10, 5^2) on [0.5, 50] and phi ~ N(5, 2.5^2) on [0, 20]
        2. Generate trials (environment swap probability h)
        3. Simulate choices using confirmation_weighted_integrator
        4. Fit the model to recover sigma and phi
        5. Save true vs recovered

    returns : dataframe with columns [sigma_true, sigma_recovered,
                                      phi_true, phi_recovered, nll]
    """
    results = []

    for i in range(n_subjects):

        # --- step 1: draw true parameters ---
        while True:
            sigma_true = np.random.normal(10, 5)
            if 0.5 <= sigma_true <= 50:
                break

        while True:
            phi_true = np.random.normal(5, 2.5)
            if 0.0 <= phi_true <= 20.0:
                break

        # --- step 2: generate trials ---
        d_array, _ = generate_trials(n_trials, h)

        # --- step 3: simulate choices ---
        choices = simulate_choices(
            d_array       = d_array,
            integrator_fn = confirmation_weighted_integrator,
            params        = {"sigma": sigma_true, "phi": phi_true}
        )

        # --- step 4: fit model ---
        sigma_recovered, phi_recovered, nll = fit_model_confirmation(d_array, choices)

        # --- step 5: save ---
        results.append({
            "sigma_true":      sigma_true,
            "sigma_recovered": sigma_recovered,
            "phi_true":        phi_true,
            "phi_recovered":   phi_recovered,
            "nll":             nll
        })

        if (i + 1) % 10 == 0:
            print(f"  subject {i+1}/{n_subjects} done")

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Normative integrator (Glaze, Kable & Gold, 2015)
#   free parameters: sigma (internal noise), h (subjective hazard rate)
# ---------------------------------------------------------------------------

def compute_nll_normative(params, d_array, choices, eps):
    """
    Monte Carlo NLL for the normative integrator.

    params  : array [sigma, h]
    d_array : array of shape (n_trials, n_frames)
    choices : array of shape (n_trials,) — 1 if chose Left, 0 if chose Right
    eps     : fixed noise draws from make_mc_noise, shape (n_trials, n_mc, n_frames)
    returns : scalar NLL
    """
    sigma, h = params
    d_noisy = d_array[:, None, :] + np.sqrt(2) * sigma * eps
    return _mc_nll(normative_dv_batch(d_noisy, sigma, h), choices)


def fit_model_normative(d_array, choices, eps=None):
    """
    Fits sigma and h by grid search + Nelder-Mead on the MC likelihood.
    returns : best_sigma, best_h, best_nll
    """
    if eps is None:
        eps = make_mc_noise(d_array.shape[0], d_array.shape[1])

    bounds = [(0.5, 50), (0.001, 0.5)]
    grids  = [np.linspace(0.5, 50, 12), np.array([0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])]

    (best_sigma, best_h), best_nll = _fit_grid_then_nm(
        lambda p: compute_nll_normative(p, d_array, choices, eps), grids, bounds)
    return best_sigma, best_h, best_nll


def run_recovery_normative(n_subjects=100, n_trials=200, h=0.1):
    """
    For each synthetic subject:
        1. Draw true sigma ~ N(10, 5^2) on [0.5, 50] and the subject's
           subjective hazard h_subj ~ N(0.15, 0.08^2) on [0.01, 0.45]
        2. Generate trials with the ENVIRONMENT swap probability h
        3. Simulate choices using normative_integrator with H = h_subj
        4. Fit the model to recover sigma and h_subj
        5. Save true vs recovered

    returns : dataframe with columns [sigma_true, sigma_recovered,
                                      h_true, h_recovered, nll]
    """
    results = []

    for i in range(n_subjects):

        # --- step 1: draw true parameters ---
        while True:
            sigma_true = np.random.normal(10, 5)
            if 0.5 <= sigma_true <= 50:
                break

        while True:
            h_true = np.random.normal(0.15, 0.08)
            if 0.01 <= h_true <= 0.45:
                break

        # --- step 2: generate trials ---
        d_array, _ = generate_trials(n_trials, h)

        # --- step 3: simulate choices ---
        choices = simulate_choices(
            d_array       = d_array,
            integrator_fn = normative_integrator,
            params        = {"sigma": sigma_true, "H": h_true}
        )

        # --- step 4: fit model ---
        sigma_recovered, h_recovered, nll = fit_model_normative(d_array, choices)

        # --- step 5: save ---
        results.append({
            "sigma_true":      sigma_true,
            "sigma_recovered": sigma_recovered,
            "h_true":          h_true,
            "h_recovered":     h_recovered,
            "nll":             nll
        })

        if (i + 1) % 10 == 0:
            print(f"  subject {i+1}/{n_subjects} done")

    return pd.DataFrame(results)