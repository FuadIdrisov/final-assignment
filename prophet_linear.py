"""Fit the additive linear Prophet model with SciPy's MAP optimizer."""

import numpy as np
from prophet import Prophet
from scipy.optimize import minimize


class LinearMAPProphet(Prophet):
    def _load_stan_backend(self, stan_backend):
        # The additive model is fitted below. Only Prophet's preprocessing and
        # point prediction are used, so its native executable need not load.
        self.stan_backend = None


def forecast_prophet(history, future):
    model = LinearMAPProphet(weekly_seasonality=True, yearly_seasonality=True,
                             daily_seasonality=False, uncertainty_samples=0,
                             changepoint_prior_scale=0.05)
    model.add_country_holidays(country_name="DE")
    data = model.preprocess(history)
    time = np.asarray(data.t)
    target = np.asarray(data.y)
    changes = np.maximum(0.0, time[:, None] - np.asarray(data.t_change))
    count = changes.shape[1]
    feature_columns = np.asarray(data.X)
    # A signed changepoint coefficient is represented by two nonnegative terms.
    # This encodes its Laplace penalty in a smooth bound-constrained objective.
    design = np.column_stack((time, np.ones_like(time), feature_columns, changes, -changes))
    num_base = 2 + feature_columns.shape[1]
    prior = np.r_[np.full(2, 1 / 25), 1 / np.square(data.sigmas)]
    gram = design.T @ design
    cross = design.T @ target
    magnitude = target @ target

    def objective(params):
        coeff = params[:-1]
        log_noise = params[-1]
        inverse_variance = np.exp(-2 * log_noise)
        gram_coeff = gram @ coeff
        rss = magnitude - 2 * cross @ coeff + coeff @ gram_coeff
        base = coeff[:num_base]
        loss = (0.5 * rss * inverse_variance + len(target) * log_noise
                + 0.5 * (prior * base) @ base + coeff[num_base:].sum() / data.tau
                + 2 * np.exp(2 * log_noise))
        gradient = (gram_coeff - cross) * inverse_variance
        gradient[:num_base] += prior * base
        gradient[num_base:] += 1 / data.tau
        noise_gradient = len(target) - rss * inverse_variance + 4 * np.exp(2 * log_noise)
        return loss / len(target), np.r_[gradient, noise_gradient] / len(target)

    base_design = design[:, :num_base]
    base_init = np.linalg.lstsq(base_design, target, rcond=None)[0]
    initial_noise = np.std(target - base_design @ base_init)
    initial = np.r_[base_init, np.zeros(2 * count), np.log(max(initial_noise, 0.001))]
    options = {"maxiter": 3000, "ftol": 1e-10, "gtol": 1e-6}
    bounds = [(None, None)] * num_base + [(0, None)] * (2 * count) + [(-9, 2)]
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds, options=options)
    if not fit.success:
        raise RuntimeError(f"Prophet MAP fit failed: {fit.message}")
    values = fit.x
    model.params = {
        "k": values[0:1],
        "m": values[1:2],
        "beta": values[2:num_base][None, :],
        "delta": (values[num_base:num_base + count] - values[num_base + count:-1])[None, :],
        "sigma_obs": np.exp(values[-1:]),
    }
    return model.predict(future)["yhat"].to_numpy()
