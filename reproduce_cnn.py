"""Reproduce the CNN results in Tables 3–7 and S2 from the recorded responses.

Run with Python, NumPy, SciPy and pandas:
    python reproduce_cnn.py OUTPUT_DIRECTORY

The only input is reproducibility/cnn/results/all_training_responses.csv,
relative to this script. All regression variables come from physical settings.
Each output CSV retains unrounded numerical values. No networks are retrained.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


SOURCE = (Path(__file__).resolve().parent / "reproducibility" / "cnn"
          / "results" / "all_training_responses.csv")
DESIGNS = ("proposed", "uniform", "random")
SHARED = ["S1", "S2", "S3"]
BLOCKS = ["b1", "b2", "u1", "u2"]
TERMS = ["Intercept"] + SHARED + BLOCKS
TERMS += [f"{s}*{b}" for s in SHARED for b in BLOCKS]
TERMS += ["b1*b2", "u1*b2", "b1*u2", "u1*u2"]
MODELS = {"M1": (8, 2), "M2": (20, 8), "M3": (24, 12)}
BN_TERMS = [f"{s}*b1" for s in SHARED]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_records():
    data = pd.read_csv(SOURCE, float_precision="round_trip")
    require(set(data.design) == set(DESIGNS), "Unexpected design labels")
    require((data.attempts == 1).all() and data.final_accuracy.between(80, 100).all(),
            "Check the acceptance status of the recorded runs")
    require(data.fit_included.eq(True).all() and data.response_recorded.eq(True).all(),
            "A record lacks a usable outcome")
    for design in DESIGNS:
        rows = data.loc[data.design == design].sort_values("exp_id")
        np.testing.assert_array_equal(rows.exp_id, np.arange(1, 37))
        np.testing.assert_array_equal(rows.accepted_seed, 100 * rows.exp_id)
    return data


def encode(data):
    """Code batch size consistently across generators and zero inactive terms."""
    x = pd.DataFrame(index=data.index)
    x["Intercept"] = 1.0
    x["S2"] = data.batch_size.map({32: -1.0, 64: 1.0})
    for key, col in (("b1", "use_bn"), ("b2", "use_lr_decay")):
        x[key] = data[col].map({True: 1.0, False: -1.0})
    for key, col, lo, hi, switch in (
        ("S1", "lr", 0.0003, 0.003, None),
        ("S3", "momentum", 0.85, 0.95, None),
        ("u1", "bn_momentum", 0.90, 0.99, "b1"),
        ("u2", "decay_factor", 0.95, 0.99, "b2"),
    ):
        values = 2 * (data[col] - lo) / (hi - lo) - 1
        x[key] = values if switch is None else values.where(x[switch] == 1, 0.0)
    for term in TERMS[8:]:
        left, right = term.split("*")
        x[term] = x[left] * x[right]
    require((x.abs() <= 1 + 1e-12).all().all(), "Undefined or out-of-range input")
    return x[TERMS]


def fit(x, y, design, model):
    """Compute OLS by QR. HC3 uses a t reference as a sensitivity analysis."""
    p, exponent = MODELS[model]
    x = x[:, :p]
    n = len(y)
    df = n - p
    require(np.linalg.matrix_rank(x) == p, f"Singular matrix for {design} {model}")
    q, r = np.linalg.qr(x, mode="reduced")
    weights = np.linalg.solve(r, q.T)
    beta = weights @ y
    residual = y - x @ beta
    rss = residual @ residual
    tss = np.sum((y - y.mean()) ** 2)
    sigma = np.sqrt(rss / df)
    # The manuscript's penalties count the intercept and omit the variance.
    deviance = n * (np.log(2 * np.pi * rss / n) + 1)
    key = {"design": design, "model": model}
    fit_row = dict(**key, r_squared=1 - rss / tss,
                   adjusted_r_squared=1 - (rss / df) / (tss / (n - 1)),
                   aic=deviance + 2 * p, bic=deviance + p * np.log(n),
                   n=n, p=p, residual_df=df, residual_ss=rss, total_ss=tss)

    unit_se = np.linalg.norm(weights, axis=1)
    se = unit_se * sigma
    leverage = np.sum(q ** 2, axis=1)
    hc3_se = np.linalg.norm(weights * (residual / (1 - leverage)), axis=1)
    critical = t.ppf(0.975, df)
    p_value = 2 * t.sf(np.abs(beta / se), df)
    hc3_p = 2 * t.sf(np.abs(beta / hc3_se), df)
    vif = np.sum((x - x.mean(axis=0)) ** 2, axis=0) * unit_se ** 2
    vif[0] = np.nan
    coefficients = pd.DataFrame({
        **key, "term": TERMS[:p], "estimate": beta, "unit_se": unit_se,
        "std_error": se, "ci_low": beta - critical * se, "ci_high": beta + critical * se,
        "ci_width": 2 * critical * se, "p_value": p_value, "vif": vif,
        "hc3_se": hc3_se, "hc3_ci_low": beta - critical * hc3_se,
        "hc3_ci_high": beta + critical * hc3_se, "hc3_p_value": hc3_p,
        "column_norm_sq": np.sum(x ** 2, axis=0), "partial_information": 1 / unit_se ** 2,
    })
    logdet = 2 * np.log(np.abs(np.diag(r))).sum() - p * np.log(n)
    reference = exponent * np.log(16 / 27)
    if design == "proposed":
        np.testing.assert_allclose(logdet, reference, atol=1e-11, rtol=0)
    precision_row = dict(
        **key, d_eff_percent=100 * np.exp((logdet - reference) / p),
        max_vif=vif[1:].max(), residual_sd=sigma,
        median_unit_width=2 * critical * np.median(unit_se[1:]),
        median_fitted_width=2 * critical * np.median(se[1:]),
        significant_main=int((p_value[1:8] < 0.05).sum()), tested_main=7,
        significant_interactions=int((p_value[8:] < 0.05).sum()), tested_interactions=p - 8,
        determinant=np.exp(logdet), reference_determinant=np.exp(reference),
    )
    return fit_row, precision_row, coefficients


def bh_adjust(p_values):
    """Benjamini–Hochberg adjusted p-values for one complete family."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = len(p) * p[order] / np.arange(1, len(p) + 1)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return result


def observed_gains(data):
    """Compute matched gains directly from observations, without fitting a model."""
    opt = data.loc[data.design == "proposed"].copy()
    settings = ["lr", "batch_size", "momentum"]
    opt["schedule"] = opt.decay_factor.fillna(0)
    by_state = opt.groupby(settings + ["schedule", "use_bn"]).final_accuracy
    counts = by_state.size().unstack("use_bn")
    require(len(counts) == 12 and counts[False].eq(1).all() and counts[True].eq(2).all(),
            "Each SGD setting and decay state must have one off and two on observations")
    means = by_state.mean().unstack("use_bn").rename(columns={False: "bn_off", True: "bn_on"})
    means["gain"] = means.bn_on - means.bn_off
    gains = means.gain.unstack("schedule")[[0, 0.95, 0.99]]
    gains.columns = ["off", "gamma_0.95", "gamma_0.99"]
    table6 = means[["bn_off", "bn_on"]].groupby(level=settings).mean().join(gains)
    table6["mean_gain"] = gains.mean(axis=1)
    np.testing.assert_allclose(table6.mean_gain, table6.bn_on - table6.bn_off, atol=1e-12)
    table_s2 = gains.groupby(level="lr").mean().T
    table_s2.columns = ["low_rate_gain", "high_rate_gain"]
    table_s2["high_minus_low"] = table_s2.high_rate_gain - table_s2.low_rate_gain
    table_s2.loc["mean"] = table_s2.mean()
    return table6.reset_index(), table_s2.rename_axis("decay_state").reset_index()


def check_alternative(opt_x):
    """Reverse S1 in two whole cells and verify the prospective design algebra."""
    alt = opt_x.copy()
    change = alt.b2.eq(-1) & (alt.b1.eq(-1) | alt.u1.eq(-1))
    require(change.sum() == 8, "Expected two four-run cells")
    alt.loc[change, ["S1"] + [f"S1*{b}" for b in BLOCKS]] *= -1
    np.testing.assert_allclose(alt.to_numpy().T @ alt.to_numpy(),
                               opt_x.to_numpy().T @ opt_x.to_numpy(), atol=1e-11)
    return alt


def rank_row(label, x):
    extra = np.column_stack((x.S1 * x.S2, x.S1 * x.S3, x.S2 * x.S3))
    augmented = np.column_stack((x, extra))
    full = np.column_stack((augmented, x.S2 * x.S3 * x.b1))
    return {"design": label, "rank_24": np.linalg.matrix_rank(x),
            "rank_27": np.linalg.matrix_rank(augmented), "rank_28": np.linalg.matrix_rank(full)}


def reproduce(data):
    fits, precision, coefficients, counts, ranks = [], [], [], [], []
    for design in DESIGNS:
        rows = data.loc[data.design == design]
        x = encode(rows)
        ranks.append(rank_row(design, x))
        counts.append(dict(design=design, n=len(rows), bn_on=rows.use_bn.sum(),
                           decay_on=rows.use_lr_decay.sum(),
                           both_on=(rows.use_bn & rows.use_lr_decay).sum()))
        for model in MODELS:
            row3, row4, terms = fit(x.to_numpy(), rows.final_accuracy.to_numpy(), design, model)
            fits.append(row3)
            precision.append(row4)
            coefficients.append(terms)
        if design == "proposed":
            np.testing.assert_allclose(x.S1, x.S2 * x.S3, atol=1e-12)
            ranks.append(rank_row("prospective", check_alternative(x)))

    coeff = pd.concat(coefficients, ignore_index=True)
    product = coeff.loc[coeff.design == "proposed"]
    interaction = product.loc[(product.model == "M3") & product.term.str.contains("*", regex=False)].copy()
    require(len(interaction) == 16, "Expected 16 interaction tests in M3")
    interaction["bh_p_value"] = bh_adjust(interaction.p_value)
    interaction["bh_below_0.05"] = interaction.bh_p_value <= 0.05
    interaction["hc3_below_0.05"] = interaction.hc3_p_value < 0.05
    table5 = interaction.loc[interaction.p_value < 0.05].copy()
    order = BN_TERMS + ["S1*u2", "S1*b2", "b1*b2"]
    table5 = table5.sort_values("term", key=lambda col: col.map(dict(zip(order, range(len(order))))))

    table6, table_s2 = observed_gains(data)
    contrast = coeff.loc[(coeff.model == "M3") & (coeff.term == "S1*b1")].copy()
    scale = ["estimate", "ci_low", "ci_high", "unit_se", "std_error",
             "hc3_ci_low", "hc3_ci_high", "hc3_se"]
    table7 = contrast[["design"] + scale + ["p_value", "hc3_p_value"]].copy()
    table7[scale] *= 4
    table7 = table7.rename(columns={"estimate": "high_minus_low"})
    np.testing.assert_allclose(table_s2.iloc[-1].high_minus_low,
                               table7.iloc[0].high_minus_low, atol=1e-11)
    settings = table6[["lr", "batch_size", "momentum"]].to_numpy()
    signs = np.sign(settings - np.array([0.00165, 48, 0.90]))
    for model in ("M2", "M3"):
        estimates = product.loc[product.model == model].set_index("term").estimate
        np.testing.assert_allclose(signs.T @ table6.mean_gain.to_numpy() / 8,
                                   estimates.loc[BN_TERMS], atol=1e-11)

    comparisons = []
    for model in MODELS:
        subset = coeff.loc[(coeff.model == model) & (coeff.term != "Intercept")]
        unit = subset.pivot(index="term", columns="design", values="unit_se")
        for comparator in DESIGNS[1:]:
            comparisons.append(dict(model=model, comparator=comparator, terms=len(unit),
                                    smaller_proposed_unit_se=int((unit.proposed < unit[comparator]).sum())))
    return {
        "table3_model_fit": pd.DataFrame(fits),
        "table4_precision": pd.DataFrame(precision).sort_values("model", kind="stable"),
        "table5_interactions": table5,
        "table6_bn_gain": table6,
        "table7_bn_contrast": table7,
        "table_S2_bn_gain_by_decay": table_s2,
        "coefficients": coeff,
        "all_16_interactions": interaction,
        "branch_counts": pd.DataFrame(counts),
        "unit_se_comparison": pd.DataFrame(comparisons),
        "model_ranks": pd.DataFrame(ranks),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    output = parser.parse_args().output_directory
    tables = reproduce(load_records())
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Reproduced Tables 3–7 and S2 from 108 CNN records. Wrote {len(tables)} CSV files.")


if __name__ == "__main__":
    main()
