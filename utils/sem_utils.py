import logging
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from semopy import Model
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

import constants as c

log = logging.getLogger(__name__)

INDICES = ["StaticIndex", "VisualIndex", "DynamicIndex"]
INTERACTIONS = {"M6": "Static_x_Dynamic", "M7": "Visual_x_Dynamic", "M8": "Static_x_Visual"}
PREDICTOR_COVS = ["StaticIndex ~~ VisualIndex + DynamicIndex", "VisualIndex ~~ DynamicIndex"]

# M5: the static channel reaches affect only through the visual and dynamic channels
MEDIATION_MODEL = "\n".join([
    "VisualIndex ~ StaticIndex",
    "DynamicIndex ~ StaticIndex",
    "valence ~ VisualIndex + DynamicIndex",
    "arousal ~ VisualIndex + DynamicIndex",
    "valence ~~ arousal",
    "VisualIndex ~~ DynamicIndex",
])


# -------------------------------------------------------------------
# PREPROCESSING AND INDICES
# -------------------------------------------------------------------
def centre(df, cols):
    """Within-participant mean-centring."""
    return df[cols] - df.groupby(c.PARTICIPANT_ID)[cols].transform("mean")


def prepare(df, log_vars, responses, features):
    """log(x + 1), within-participant centring of responses, z-scores of features."""
    d = df.copy()
    d[log_vars] = np.log1p(d[log_vars].clip(lower=0))
    d[responses] = centre(d, responses)
    d[features] = d[features].astype(float).apply(stats.zscore)
    return d


def pc1_index(df, cols, ref):
    """First principal component of `cols`, signed so that it rises with `ref`."""
    pca = PCA(n_components=1, svd_solver="full").fit(df[cols])
    loadings = pd.Series(pca.components_[0], index=cols)
    sign = 1 if loadings[ref] >= 0 else -1

    score = pd.Series(sign * pca.transform(df[cols])[:, 0], index=df.index)
    return score, sign * loadings, pca.explained_variance_ratio_[0]


def channel_indices(df, channels):
    """The three channel indices of one scenario and their interactions, all centred
    within participant."""
    d = df.copy()
    for name, (cols, ref) in zip(INDICES, channels):
        d[name] = pc1_index(d, cols, ref)[0]

    d[INDICES] = centre(d, INDICES)
    d["Static_x_Dynamic"] = d["StaticIndex"] * d["DynamicIndex"]
    d["Visual_x_Dynamic"] = d["VisualIndex"] * d["DynamicIndex"]
    d["Static_x_Visual"] = d["StaticIndex"] * d["VisualIndex"]
    d[list(INTERACTIONS.values())] = centre(d, list(INTERACTIONS.values()))
    return d


# -------------------------------------------------------------------
# PATH MODELS
# -------------------------------------------------------------------
def direct_model(outcomes, interaction=None):
    """M1-M4, or M6-M8 when an interaction term is given."""
    rhs = " + ".join(INDICES + ([interaction] if interaction else []))
    lines = [f"{y} ~ {rhs}" for y in outcomes]
    lines += [f"{a} ~~ {b}" for a, b in combinations(outcomes, 2)]
    return "\n".join(lines + PREDICTOR_COVS)


def fit_indices(model):
    """ML fit indices from the full log-likelihood (semopy's own LogLik and DoF are not
    the standard ones). Only informative for non-saturated models (M5)."""
    n, s = model.n_samples, model.mx_cov
    sigma = model.calc_sigma()[0]
    p = s.shape[0]

    logdet_sigma, logdet_s = np.linalg.slogdet(sigma)[1], np.linalg.slogdet(s)[1]
    trace = np.trace(s @ np.linalg.inv(sigma))
    loglik = -n / 2 * (p * np.log(2 * np.pi) + logdet_sigma + trace)
    chi2 = max(n * (logdet_sigma + trace - logdet_s - p), 0)

    # Exogenous (co)variances count as parameters
    est = model.inspect()
    exo = model.vars["exogenous"] - model.vars["latent"]
    free_exo = ((est["op"] == "~~") & est["lval"].isin(exo) & est["rval"].isin(exo)).sum()
    k = len(model.param_vals) + len(exo) * (len(exo) + 1) // 2 - free_exo
    df = p * (p + 1) // 2 - k

    # Independence model, for CFI and TLI
    chi2_b, df_b = n * (np.log(np.diag(s)).sum() - logdet_s), p * (p - 1) // 2
    saturated = df == 0

    return {
        "df": df,
        "chi2": chi2,
        "chi2_p": np.nan if saturated else stats.chi2.sf(chi2, df),
        "CFI": 1 - max(chi2 - df, 0) / max(chi2_b - df_b, chi2 - df, 1e-12),
        "TLI": 1.0 if saturated else (chi2_b / df_b - chi2 / df) / (chi2_b / df_b - 1),
        "RMSEA": 0.0 if saturated else np.sqrt(max(chi2 - df, 0) / (df * (n - 1))),
        "AIC": 2 * k - 2 * loglik,
        "BIC": np.log(n) * k - 2 * loglik,
    }


def fit_path_model(desc, data):
    """Fit a path model with semopy (ML). Each equation is refitted with OLS for R2 and
    clip-clustered standard errors. Returns paths, R2 and the fitted model."""
    model = Model(desc)
    model.fit(data)
    est = model.inspect(std_est=True)
    paths = est.loc[est["op"] == "~", ["lval", "rval", "Estimate", "Est. Std"]].reset_index(drop=True)

    r2, rows = {}, []
    for y, grp in paths.groupby("lval", sort=False):
        fit = ols(f"{y} ~ {' + '.join(grp['rval'])}", data).fit(
            cov_type="cluster", cov_kwds={"groups": data[c.VIDEO_ID_COL]}, use_t=True
        )
        r2[y] = fit.rsquared
        for x in grp["rval"]:
            rows.append({
                "lval": y, "rval": x,
                "b_ols": fit.params[x], "se_cluster": fit.bse[x], "p_cluster": fit.pvalues[x],
            })
    paths = paths.merge(pd.DataFrame(rows), on=["lval", "rval"])

    gap = (paths["Estimate"] - paths["b_ols"]).abs().max()
    if gap > 1e-3:
        log.warning(f"semopy and OLS estimates differ by up to {gap:.4f}")

    return paths, r2, model


def holm(p):
    """Holm-adjusted p-values."""
    return multipletests(p, method="holm")[1]


# -------------------------------------------------------------------
# DESCRIPTIVES
# -------------------------------------------------------------------
def rating_reliability(df, y):
    """ICC(1) of single ratings and ICC(k) of clip means (one-way ANOVA)."""
    aov = sm.stats.anova_lm(ols(f"{y} ~ C({c.VIDEO_ID_COL})", df).fit(), typ=1)
    ms_b, ms_w = aov["mean_sq"].iloc[0], aov["mean_sq"].iloc[1]
    k = stats.hmean(df.groupby(c.VIDEO_ID_COL)[y].count())
    return (ms_b - ms_w) / (ms_b + (k - 1) * ms_w), (ms_b - ms_w) / ms_b


def shares_to_100(counts, decimals=1):
    """Percentages rounded so they still sum to 100 (largest remainder; ties go to the larger group)."""
    step = 10 ** -decimals
    pct = 100 * counts / counts.sum()
    out = np.floor(pct / step + 1e-9) * step
    left = int(round((100 - out.sum()) / step))
    rest = (pct - out).round(9)
    up = sorted(counts.index, key=lambda o: (-rest[o], -counts[o]))[:left]
    out[up] += step
    return out.round(decimals)


# -------------------------------------------------------------------
# HELD-OUT VALIDATION
# -------------------------------------------------------------------
def heldout_errors(df, channels, y):
    """Squared errors per clip when each clip is predicted from the other clips, for the model and
    for the participants' means. Scaling, PCA and participant means use the other clips only."""
    errors = {}
    for clip, test in df.groupby(c.VIDEO_ID_COL):
        train = df[df[c.VIDEO_ID_COL] != clip]

        X_train, X_test = train[[c.PARTICIPANT_ID, y]].copy(), test[[c.PARTICIPANT_ID, y]].copy()
        for name, (cols, _) in zip(INDICES, channels):
            pc1 = make_pipeline(StandardScaler(), PCA(n_components=1, svd_solver="full")).fit(train[cols])
            X_train[name], X_test[name] = pc1.transform(train[cols])[:, 0], pc1.transform(test[cols])[:, 0]

        means = X_train.groupby(c.PARTICIPANT_ID).mean()
        X_train, X_test = (X[means.columns] - means.loc[X[c.PARTICIPANT_ID]].to_numpy() for X in (X_train, X_test))

        fit = sm.OLS(X_train[y], X_train[INDICES]).fit()  # centred, so no intercept
        errors[clip] = {
            "model": ((X_test[y] - fit.predict(X_test[INDICES])) ** 2).sum(),
            "mean": (X_test[y] ** 2).sum(),
        }
    return pd.DataFrame(errors).T


def heldout_comparison(errors_a, errors_b, n_boot=5000, seed=1):
    """Held-out R2 of two models and the gain of model b over model a. CIs resample clips."""
    n, sst = len(errors_a), errors_a["mean"].to_numpy()
    diff = (errors_a["model"] - errors_b["model"]).to_numpy()
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    boot = diff[draws].sum(axis=1) / sst[draws].sum(axis=1)

    return {
        "cv_r2_a": 1 - errors_a["model"].sum() / sst.sum(),
        "cv_r2_b": 1 - errors_b["model"].sum() / sst.sum(),
        "delta_cv_r2": diff.sum() / sst.sum(),
        "ci_low": np.quantile(boot, .025),
        "ci_high": np.quantile(boot, .975),
    }
