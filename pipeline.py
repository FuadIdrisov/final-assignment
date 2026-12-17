"""Reproduce the backtest or forecast the next seven days from a CSV."""

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/opsd_germany_daily.csv"
RESULTS = ROOT / "results"
H = 7
ALPHA = 0.2
SEED = 42
BASELINE = "SeasonalNaive"
GROUPS = {
    "Baseline": [BASELINE],
    "Stat": ["SARIMA", "AutoARIMA", "HoltWinters", "AutoETS", "AutoTheta", "Prophet"],
    "ML": ["Ridge", "RandomForest", "HistGradientBoosting"],
    "DL": ["MLP", "NBEATS", "NHITS"],
}
METHODS = [name for names in GROUPS.values() for name in names]
WINDOWS = {"validation": 6, "calibration": 12, "test": 16}


def prepare(source):
    raw = pd.read_csv(source)
    if {"Date", "Consumption"}.issubset(raw.columns):
        data = raw.rename(columns={"Date": "ds", "Consumption": "y"})
    else:
        data = raw
    data = data.loc[:, ["ds", "y"]].copy()
    data["ds"] = pd.to_datetime(data["ds"], format="%Y-%m-%d", errors="raise")
    data["y"] = pd.to_numeric(data["y"], errors="raise")
    if data.empty or data["ds"].isna().any() or data["ds"].duplicated().any():
        raise ValueError("Expected unique, nonempty calendar dates.")
    data = data.sort_values("ds").reset_index(drop=True)
    if not data["ds"].diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError("Expected a complete daily index.")
    if not np.isfinite(data["y"]).all() or not data["y"].gt(0).all():
        raise ValueError("Expected finite, strictly positive consumption.")
    return data.assign(unique_id="DE")[["unique_id", "ds", "y"]]


def statistical_models(names):
    from statsforecast.models import ARIMA, AutoARIMA, AutoETS, AutoTheta, HoltWinters

    factories = {
        "SARIMA": lambda: ARIMA(order=(1, 0, 1), season_length=7,
                                seasonal_order=(1, 1, 1), alias="SARIMA"),
        "AutoARIMA": lambda: AutoARIMA(season_length=7, max_p=2, max_q=2,
                                     max_P=1, max_Q=1, nmodels=24, approximation=True),
        "HoltWinters": lambda: HoltWinters(season_length=7, error_type="A"),
        "AutoETS": lambda: AutoETS(season_length=7),
        "AutoTheta": lambda: AutoTheta(season_length=7),
    }
    return [factories[name]() for name in names]


def fit_predict(train, name, config):
    from statsforecast import StatsForecast

    dates = pd.date_range(train["ds"].iloc[-1] + pd.Timedelta(days=1), periods=H)
    if name == BASELINE:
        forecast = train["y"].iloc[-H:].to_numpy()
    elif name == "Prophet":
        from prophet_linear import forecast_prophet

        forecast = forecast_prophet(train[["ds", "y"]], pd.DataFrame({"ds": dates}))
    elif name in GROUPS["Stat"]:
        # Use the same StatsForecast wrapper and input schema for all five methods.
        prediction = StatsForecast(models=statistical_models([name]), freq="D",
                                   n_jobs=1).forecast(df=train, h=H)
        forecast = prediction[name].to_numpy()
    elif name in GROUPS["ML"]:
        from mlforecast import MLForecast
        from mlforecast.lag_transforms import RollingMean, RollingStd
        from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        models = {
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
            "RandomForest": RandomForestRegressor(n_estimators=64, min_samples_leaf=5,
                                                  max_features=0.8, n_jobs=1, random_state=SEED),
            "HistGradientBoosting": HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.07, max_leaf_nodes=15,
                l2_regularization=1, random_state=SEED
            ),
        }
        lags = [1, 2, 7, 14] if config == "short" else [1, 2, 3, 7, 14, 21, 28, 364]
        transforms = {1: [RollingMean(7), RollingStd(7)]}
        if config == "long":
            transforms[7] = [RollingMean(28)]
        model = MLForecast(models={name: models[name]}, freq="D", lags=lags,
                           lag_transforms=transforms, date_features=["dayofweek", "month"],
                           num_threads=1)
        model.fit(train, static_features=[])
        forecast = model.predict(H)[name].to_numpy()
    else:
        import torch
        from neuralforecast import NeuralForecast
        from neuralforecast.models import MLP, NBEATS, NHITS

        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        options = {
            "h": H, "input_size": int(config), "max_steps": 80,
            "learning_rate": 0.001, "scaler_type": "robust", "random_seed": SEED,
            "windows_batch_size": 64, "accelerator": "cpu",
            "enable_progress_bar": False, "enable_model_summary": False,
            "logger": False, "enable_checkpointing": False,
        }
        models = {"MLP": (MLP, {"hidden_size": 64, "num_layers": 2}),
                  "NBEATS": (NBEATS, {"n_blocks": [1, 1, 1], "mlp_units": [[64, 64]] * 3}),
                  "NHITS": (NHITS, {"n_blocks": [1, 1, 1], "mlp_units": [[64, 64]] * 3})}
        architecture, params = models[name]
        model = NeuralForecast(models=[architecture(**options, **params)], freq="D")
        model.fit(df=train, verbose=False)
        forecast = model.predict(verbose=False)[name].to_numpy()
    if forecast.shape != (H,) or not np.isfinite(forecast).all():
        raise ValueError(f"{name} returned invalid predictions: {forecast}")
    return dates, forecast


def hypotheses(name):
    if name in GROUPS["ML"]:
        return ["short", "long"]
    if name in GROUPS["DL"]:
        return ["28", "56"]
    return ["fixed"]


def predict_window(stop, data, phase, configs):
    train = data.iloc[:stop].copy()
    future = data.iloc[stop:stop + H]
    cutoff = train["ds"].iloc[-1]
    history = train["y"].to_numpy()
    scale = np.abs(history[H:] - history[:-H]).mean()
    if scale <= 0:
        raise ValueError("Seasonal MASE is undefined with zero training scale.")
    records = []
    for name in METHODS:
        candidates = hypotheses(name) if phase == "validation" else [configs[name]]
        for config in candidates:
            before = perf_counter()
            dates, pred = fit_predict(train, name, config)
            seconds = perf_counter() - before
            if not np.array_equal(dates.to_numpy(), future["ds"].to_numpy()):
                raise AssertionError("Forecast dates differ from evaluation dates.")
            for lead, (day, y, yhat) in enumerate(zip(dates, future["y"], pred), 1):
                records.append((phase, cutoff, day, lead, name, config, y, yhat, scale, seconds))
    return records


def configure_logging():
    for name in ("pytorch_lightning", "lightning", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.WARNING)


def backtest(data, jobs=1):
    minimum_history = len(data) - H * sum(WINDOWS.values())
    if minimum_history < 730:
        raise ValueError("Backtesting requires at least two years of initial history.")
    records = []
    configs = {}
    start = minimum_history
    pool = ProcessPoolExecutor(jobs, initializer=configure_logging) if jobs > 1 else nullcontext()
    with pool as executor:
        mapper = executor.map if executor else map
        for phase, count in WINDOWS.items():
            evaluate_window = partial(predict_window, data=data, phase=phase, configs=configs)
            stops = range(start, start + H * count, H)
            for offset, window in enumerate(mapper(evaluate_window, stops), 1):
                records.extend(window)
                print(f"{phase} {offset}/{count} cutoff={window[0][1].date()}", flush=True)
            if phase == "validation":
                val = pd.DataFrame(records, columns=COLUMNS)
                scores = val.assign(ae=(val.y - val.yhat).abs()).groupby(["model", "config"]).ae.mean()
                configs = {name: scores.loc[name].idxmin() for name in METHODS}
            start += count * H
    return pd.DataFrame(records, columns=COLUMNS), configs


COLUMNS = ["phase", "cutoff", "ds", "lead", "model", "config", "y", "yhat", "scale", "seconds"]


def evaluate(predictions, configs):
    predictions["ae"] = (predictions.y - predictions.yhat).abs()
    validation = predictions.query("phase == 'validation'")
    validation_scores = validation.groupby(["model", "config"]).ae.mean().rename("mae").reset_index()
    validation_scores["selected"] = validation_scores.apply(
        lambda row: row["config"] == configs[row["model"]], axis=1
    )
    chosen = validation_scores.query("selected").set_index("model").mae
    winner = chosen.idxmin()
    calibration = predictions.query("phase == 'calibration'")
    n = WINDOWS["calibration"]
    rank = int(np.ceil((n + 1) * (1 - ALPHA)))
    widths = calibration.groupby(["model", "lead"]).ae.apply(lambda s: s.nsmallest(rank).iloc[-1])
    test = predictions.query("phase == 'test'").join(widths.rename("radius"), on=["model", "lead"])
    test["lo"] = test.yhat - test.radius
    test["hi"] = test.yhat + test.radius
    test["covered"] = (test.y >= test.lo) & (test.y <= test.hi)
    test["scaled_ae"] = test.ae / test.scale
    test["se"] = (test.y - test.yhat) ** 2
    test["width"] = test.hi - test.lo
    test["interval_score"] = test.width + 2 / ALPHA * (
        (test.lo - test.y).clip(lower=0) + (test.y - test.hi).clip(lower=0)
    )
    metrics = test.groupby("model").agg(
        mae=("ae", "mean"), rmse=("se", lambda s: np.sqrt(s.mean())),
        mase=("scaled_ae", "mean"), coverage=("covered", "mean"),
        mean_width=("width", "mean"), interval_score=("interval_score", "mean")
    )
    metrics["median_seconds"] = test.drop_duplicates(["model", "cutoff"]).groupby("model").seconds.median()
    metrics["group"] = {name: group for group, names in GROUPS.items() for name in names}
    metrics["config"] = pd.Series(configs)
    metrics["validation_mae"] = chosen
    weekly = test.pivot_table(index="cutoff", columns="model", values="ae", aggfunc="mean")
    comparison = {}
    if winner != BASELINE:
        diff = (weekly[winner] - weekly[BASELINE]).to_numpy()
        # Circular moving blocks preserve pairs and some dependence between neighboring weeks.
        rng = np.random.default_rng(SEED)
        starts = rng.integers(len(diff), size=(10000, 4))
        indices = (starts[:, :, None] + np.arange(4)) % len(diff)
        boot = diff[indices].mean(axis=(1, 2))
        comparison = {"delta_mae": float(diff.mean()),
                      "bootstrap_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
                      "weeks_won": int((diff < 0).sum()),
                      "wilcoxon_p_exploratory": float(wilcoxon(diff).pvalue)}
    diagnostics = {}
    for name in (BASELINE, chosen.loc[GROUPS["Stat"]].idxmin(), winner):
        errors = test.query("model == @name and lead == 1").sort_values("ds")
        residuals = errors.y - errors.yhat
        diagnostics[name] = {
            "bias_lead1": float(residuals.mean()),
            "acf_lag1_weekly": float(acf(residuals, nlags=1)[1]),
            "ljung_box_lag3_p": float(acorr_ljungbox(residuals, lags=[3], return_df=True).lb_pvalue.iloc[0]),
        }
    summary = {"winner": winner, "configs": configs, "comparison": comparison,
               "diagnostics": diagnostics, "radius": widths.loc[winner].tolist()}
    return validation_scores, test, metrics.sort_values("mae"), summary


def exploratory(data, results):
    y = data.set_index("ds").y
    stl = STL(y, period=7, robust=True).fit()
    trimmed = y.diff(H).dropna()
    weekday = y.groupby(y.index.dayofweek).mean()
    summary = {"rows": len(y), "start": str(y.index[0].date()), "end": str(y.index[-1].date()),
               "mean": y.mean(), "min": y.min(), "max": y.max(),
               "weekday_means": weekday.tolist(), "acf7": float(acf(y, nlags=7)[7]),
               "seasonal_strength": float(max(0, 1 - np.var(stl.resid) / np.var(stl.resid + stl.seasonal))),
               "adf_p_level": adfuller(y, regression="c", autolag="AIC")[1],
               "adf_p_diff7": adfuller(trimmed, regression="c", autolag="AIC")[1],
               "kpss_p_level": kpss(y, regression="c", nlags="auto")[1],
               "kpss_p_diff7": kpss(trimmed, regression="c", nlags="auto")[1]}
    weekdays = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    axes[0].plot(y, color="#97aebe", linewidth=0.6)
    axes[0].plot(y.rolling(28).mean(), color="#1e5371", linewidth=1.1)
    axes[0].set(title="Суточное потребление и среднее за 28 дней", ylabel="ГВт·ч")
    axes[1].bar(weekdays, weekday.to_numpy(), color="#1e5371")
    axes[1].set(title="Среднее по дням недели", ylabel="ГВт·ч")
    axes[2].plot(stl.seasonal.iloc[-56:], color="#23867f", linewidth=1.2)
    axes[2].set(title="Недельный компонент STL на последних 56 днях EDA", ylabel="ГВт·ч")
    fig.savefig(results / "eda.png", dpi=150)
    plt.close(fig)
    return summary


def plot_test(test, summary, results):
    cutoffs = sorted(test.cutoff.unique())
    subset = test[test.cutoff.isin(cutoffs[-4:])]
    fig, axes = plt.subplots(4, 4, figsize=(15, 10), sharex=True, sharey=True,
                             layout="constrained")
    for ax, name in zip(axes.flat, METHODS):
        rows = subset[subset.model == name]
        ax.fill_between(rows.ds, rows.lo, rows.hi, color="#cee7eb", alpha=0.85)
        ax.plot(rows.ds, rows.y, color="#263448", linewidth=1.1, label="Факт")
        ax.plot(rows.ds, rows.yhat, color="#d04a26", linewidth=1.1, label="Прогноз")
        ax.set_title(name)
        ax.tick_params(axis="x", labelrotation=25)
    axes.flat[len(METHODS)].legend(handles=axes.flat[0].lines, loc="center")
    for ax in list(axes.flat)[len(METHODS):]:
        ax.axis("off")
    # Show dates on the lowest active row of each column.
    for ax in axes.flat:
        if ax.axison:
            ax.tick_params(labelbottom=True, labelsize=7)
    fig.suptitle("Четыре последние тестовые недели · ГВт·ч · затенение — 80% интервал")
    fig.savefig(results / "test_forecasts.png", dpi=150)
    plt.close(fig)

    winner = summary["winner"]
    subset = test[test.model == winner].copy()
    subset["error"] = subset.y - subset.yhat
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].boxplot([subset.loc[subset.lead == lead, "error"] for lead in range(1, H + 1)])
    axes[0].axhline(0, color="#68788a", linewidth=0.8)
    axes[0].set(title=f"Ошибки {winner}", xlabel="День горизонта", ylabel="Факт − прогноз, ГВт·ч")
    coverage = subset.groupby("lead").covered.mean()
    axes[1].bar(coverage.index, coverage, color="#23867f")
    axes[1].axhline(0.8, color="#d04a26", linestyle="--")
    axes[1].set(title="Покрытие интервалов", xlabel="День горизонта", ylim=(0, 1.05))
    fig.savefig(results / "diagnostics.png", dpi=150)
    plt.close(fig)


def checks(data, predictions, test, configs):
    assert len(test) == WINDOWS["test"] * H * len(METHODS)
    assert test.groupby(["model", "ds"]).size().eq(1).all()
    assert test.groupby("ds").y.nunique().eq(1).all()
    assert (predictions.ds - predictions.cutoff).dt.days.eq(predictions.lead).all()
    assert predictions.groupby("phase").ds.min().loc["test"] > predictions.query("phase == 'calibration'").ds.max()
    assert predictions.groupby("phase").ds.min().loc["calibration"] > predictions.query("phase == 'validation'").ds.max()
    assert (test.lo <= test.yhat).all() and (test.yhat <= test.hi).all()
    assert test.config.eq(test.model.map(configs)).all()
    actual = data.set_index("ds").y
    expected = test.query("model == @BASELINE").ds.map(actual.shift(H))
    np.testing.assert_allclose(test.query("model == @BASELINE").yhat, expected)


def experiment(source, results, jobs=1):
    before = perf_counter()
    results.mkdir(parents=True, exist_ok=True)
    data = prepare(source)
    split = H * sum(WINDOWS.values())
    eda = exploratory(data.iloc[:-split], results)
    forecasts, configs = backtest(data, jobs)
    validation, test, metrics, summary = evaluate(forecasts, configs)
    checks(data, forecasts, test, configs)
    plot_test(test, summary, results)
    summary.update(eda=eda, rows_total=len(data), runtime_seconds=perf_counter() - before, jobs=jobs,
                   periods={phase: {"start": str(group.ds.min().date()), "end": str(group.ds.max().date())}
                            for phase, group in forecasts.groupby("phase")})
    data.to_csv(results / "prepared_data.csv", index=False)
    data.iloc[-H * WINDOWS["test"]:].to_csv(results / "test_data.csv", index=False)
    validation.to_csv(results / "validation.csv", index=False)
    forecasts.to_csv(results / "backtest.csv", index=False)
    test.to_csv(results / "test_predictions.csv", index=False)
    metrics.to_csv(results / "metrics.csv")
    (results / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(metrics.round(3).to_string())
    return summary


def operational_forecast(source, results, output):
    history = prepare(source)
    if len(history) < 730:
        raise ValueError("Forecasting requires at least two years of history.")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    last_test = pd.Timestamp(summary["periods"]["test"]["end"])
    if history.ds.iloc[-1] < last_test:
        raise ValueError(f"History must extend through {last_test.date()} or later.")
    name = summary["winner"]
    dates, point = fit_predict(history, name, summary["configs"][name])
    width = np.asarray(summary["radius"])
    pd.DataFrame({"unique_id": "DE", "ds": dates, "model": name,
                  "yhat": point, "lo80": point - width, "hi80": point + width}).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["experiment", "forecast"])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=ROOT / "next_week.csv")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel backtest windows.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    configure_logging()
    if args.command == "experiment":
        experiment(args.source, args.results, args.jobs)
    else:
        operational_forecast(args.source, args.results, args.output)


if __name__ == "__main__":
    main()
