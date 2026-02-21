# sim/scoring.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScoreParams:
    # Baseline prior (global purchase likelihood); keep small positive unless you want "observed-only score"
    p0: float = 0.05

    # Trust weights (purchase strongest, click weaker, subscription is "costly signal")
    w_purchase: float = 0.80
    w_click: float = 0.20
    w_sub: float = 0.30

    # Creator aggregation choices
    agg: str = "median"  # "mean" or "median"
    bayes_k: int | None = None  # if None, use median audience size
    prior_mean: float = 0.50  # if UPP is in [0,1], 0.5 is natural "uninformative" prior

    # Optional uncertainty penalty (set to 0 to disable)
    lambda_se: float = 0.0


def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.maximum(0.0, x))


def compute_upp(users: pd.DataFrame, sp: ScoreParams) -> pd.DataFrame:
    """
    Adds UPP in [0,1] + naive click-only baseline to the users dataframe.
    UPP is a trust-weighted adjustment around p0.
    """
    p0 = float(sp.p0)

    P = users["purchase"].to_numpy(dtype=float)
    C = users["click"].to_numpy(dtype=float)
    S = users["sub"].to_numpy(dtype=float)

    upp = p0 + sp.w_purchase * (P - p0) + sp.w_click * (C - p0) + sp.w_sub * (S - p0)

    users = users.copy()
    users["upp"] = _clamp01(upp)
    users["upp_percentile"] = users["upp"].rank(pct=True)  # 0..1

    # Naive baseline: treat click as the sole value signal (common failure mode)
    users["naive_click_score"] = C  # 0/1; intentionally crude
    users["naive_click_percentile"] = users["naive_click_score"].rank(pct=True)

    return users


def score_creators(
    users: pd.DataFrame, creators: pd.DataFrame, engagements: pd.DataFrame, sp: ScoreParams
) -> pd.DataFrame:
    """
    Returns per-creator scores:
      - raw_app (mean/median of user UPP over audience)
      - app_bayes (Bayesian-smoothed)
      - score (optionally app_bayes - lambda_se * SE)
      - percentiles
      - diagnostics: audience_size, bot_share, purchase_coverage, click_coverage, sub_coverage
    """
    # Merge audience with user signals
    aud = engagements.merge(
        users[["user_id", "upp", "is_bot", "purchase", "click", "sub"]],
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    # Compute aggregates per creator
    gb = aud.groupby("creator_id", sort=False)

    if sp.agg == "mean":
        raw_app = gb["upp"].mean()
    elif sp.agg == "median":
        raw_app = gb["upp"].median()
    else:
        raise ValueError("ScoreParams.agg must be 'mean' or 'median'")

    # Variance for SE (always from mean-based variance; acceptable for stability penalty)
    var = gb["upp"].var(ddof=1).fillna(0.0)
    n = gb.size().astype(float)

    bot_share = gb["is_bot"].mean().fillna(0.0)
    purchase_cov = gb["purchase"].mean().fillna(0.0)  # fraction with purchase=1
    click_cov = gb["click"].mean().fillna(0.0)
    sub_cov = gb["sub"].mean().fillna(0.0)

    out = pd.DataFrame(
        {
            "creator_id": raw_app.index.to_numpy(),
            "raw_app": raw_app.to_numpy(),
            "audience_n": n.to_numpy(),
            "upp_var": var.to_numpy(),
            "bot_share": bot_share.to_numpy(),
            "purchase_rate_in_audience": purchase_cov.to_numpy(),
            "click_rate_in_audience": click_cov.to_numpy(),
            "sub_rate_in_audience": sub_cov.to_numpy(),
        }
    )

    # Bayesian smoothing toward prior_mean
    if sp.bayes_k is None:
        # Use median audience size as k
        k = int(np.median(out["audience_n"]))
        k = max(1, k)
    else:
        k = max(1, int(sp.bayes_k))

    out["app_bayes"] = (out["audience_n"] * out["raw_app"] + k * float(sp.prior_mean)) / (
        out["audience_n"] + k
    )

    # Optional uncertainty penalty
    if sp.lambda_se and sp.lambda_se > 0:
        se = np.sqrt(out["upp_var"] / np.maximum(out["audience_n"], 1.0))
        out["score"] = out["app_bayes"] - float(sp.lambda_se) * se
    else:
        out["score"] = out["app_bayes"]

    # Percentiles for presentation
    out["score_percentile"] = out["score"].rank(pct=True)
    out["app_bayes_percentile"] = out["app_bayes"].rank(pct=True)

    # Attach creator metadata if present
    if "audience_size" in creators.columns:
        out = out.merge(creators[["creator_id", "audience_size"]], on="creator_id", how="left")

    return out.sort_values("score", ascending=False, ignore_index=True)