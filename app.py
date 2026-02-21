# app.py
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sim.generator import SimParams, simulate_users
from sim.scoring import ScoreParams, compute_upp


st.set_page_config(page_title="UPP Simulator", layout="wide")


def _normalize_weights(wp: float, wc: float, ws: float) -> tuple[float, float, float]:
    s = wp + wc + ws
    if s <= 0:
        return 0.0, 0.0, 0.0
    return wp / s, wc / s, ws / s


@st.cache_data(show_spinner=False)
def simulate_and_score(sim: SimParams, score: ScoreParams) -> pd.DataFrame:
    users = simulate_users(sim)
    users_scored = compute_upp(users, score)
    return users_scored


def plot_hist(series: pd.Series, title: str, bins: int = 40) -> plt.Figure:
    fig = plt.figure()
    plt.hist(series.to_numpy(), bins=bins)
    plt.title(title)
    plt.xlabel(series.name or "value")
    plt.ylabel("count")
    return fig


def plot_overlay_hist(
    a: pd.Series, b: pd.Series, labels: tuple[str, str], title: str, bins: int = 40
) -> plt.Figure:
    fig = plt.figure()
    plt.hist(a.to_numpy(), bins=bins, alpha=0.6, label=labels[0])
    plt.hist(b.to_numpy(), bins=bins, alpha=0.6, label=labels[1])
    plt.title(title)
    plt.xlabel(a.name or "value")
    plt.ylabel("count")
    plt.legend()
    return fig

def bot_share_in_top_pct(df: pd.DataFrame, score_col: str, top_pct: float) -> float:
    """
    Returns fraction of bots among the top `top_pct` of users by `score_col`.
    top_pct is in [0, 1], e.g. 0.01 for top 1%.
    """
    if len(df) == 0:
        return float("nan")
    top_pct = float(max(0.0, min(1.0, top_pct)))
    if top_pct <= 0:
        return float("nan")

    # Threshold at (1 - top_pct) quantile; include ties conservatively
    thresh = df[score_col].quantile(1.0 - top_pct)
    top = df[df[score_col] >= thresh]
    if len(top) == 0:
        return float("nan")
    return float(top["is_bot"].mean())

# -------------------------
# Sidebar controls + presets
# -------------------------
st.sidebar.header("Presets")

def apply_preset(p: dict) -> None:
    for k, v in p.items():
        st.session_state[k] = v

PRESETS = {
    "Baseline": {
        "n_users": 10_000,
        "purchase_rate": 0.05,
        "click_rate": 0.25,
        "sub_rate": 0.08,
        "bot_rate": 0.10,
        "bot_click_multiplier": 10.0,
        "bot_purchase_rate": 0.0,
        "bot_sub_rate": 0.0,
        "p0": 0.05,
        "wp": 0.8,
        "wc": 0.2,
        "ws": 0.3,
        "normalize": False,
        "seed": 7,
    },
    "Sparse purchase coverage": {
        "n_users": 10_000,
        "purchase_rate": 0.05,  # ~5% purchase coverage
        "click_rate": 0.25,
        "sub_rate": 0.08,
        "bot_rate": 0.10,
        "bot_click_multiplier": 10.0,
        "bot_purchase_rate": 0.0,
        "bot_sub_rate": 0.0,
        "p0": 0.05,
        "wp": 0.8,
        "wc": 0.2,
        "ws": 0.3,
        "normalize": False,
        "seed": 7,
    },
    "High click coverage": {
        "n_users": 10_000,
        "purchase_rate": 0.05,
        "click_rate": 0.30,  # 20-30% click coverage target
        "sub_rate": 0.08,
        "bot_rate": 0.10,
        "bot_click_multiplier": 10.0,
        "bot_purchase_rate": 0.0,
        "bot_sub_rate": 0.0,
        "p0": 0.05,
        "wp": 0.8,
        "wc": 0.2,
        "ws": 0.3,
        "normalize": False,
        "seed": 7,
    },
    "Bot attack": {
        "n_users": 10_000,
        "purchase_rate": 0.05,
        "click_rate": 0.25,
        "sub_rate": 0.08,
        "bot_rate": 0.30,
        "bot_click_multiplier": 25.0,
        "bot_purchase_rate": 0.005,  # bots can sometimes purchase
        "bot_sub_rate": 0.0,        # bots never subscribe
        "p0": 0.05,
        "wp": 0.8,
        "wc": 0.2,
        "ws": 0.3,
        "normalize": False,
        "seed": 7,
    },
}

for _k, _v in PRESETS["Baseline"].items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("top_pct", 1.0)

preset_name = st.sidebar.selectbox("Scenario preset", options=list(PRESETS.keys()), index=0)
if st.sidebar.button("Apply preset", use_container_width=True):
    apply_preset(PRESETS[preset_name])

st.sidebar.divider()
with st.sidebar.expander("Simulation", expanded=True):
    n_users = st.slider("Users", min_value=1000, max_value=50000, step=1000, key="n_users")
    purchase_rate = st.slider("Purchase rate", 0.0, 0.20, step=0.005, key="purchase_rate")
    click_rate = st.slider("Ad click rate", 0.0, 0.80, step=0.01, key="click_rate")
    sub_rate = st.slider("Subscription rate (Snapchat+ proxy)", 0.0, 0.50, step=0.01, key="sub_rate")

with st.sidebar.expander("Bots", expanded=True):
    bot_rate = st.slider("Bot share", 0.0, 0.60, step=0.01, key="bot_rate")
    bot_click_multiplier = st.slider("Bot click multiplier", 1.0, 50.0, step=1.0, key="bot_click_multiplier")
    bot_purchase_rate = st.slider("Bot purchase rate", 0.0, 0.05, step=0.001, key="bot_purchase_rate")
    bot_sub_rate = st.slider("Bot subscription rate", 0.0, 0.05, step=0.001, key="bot_sub_rate")

with st.sidebar.expander("UPP scoring", expanded=True):
    p0 = st.slider("Baseline prior p0", 0.0, 0.20, step=0.005, key="p0")
    wp = st.slider("Weight: purchase (wp)", 0.0, 1.0, step=0.05, key="wp")
    wc = st.slider("Weight: click (wc)", 0.0, 1.0, step=0.05, key="wc")
    ws = st.slider("Weight: subscription (ws)", 0.0, 1.0, step=0.05, key="ws")
    normalize = st.checkbox("Normalize weights to sum to 1", key="normalize")

with st.sidebar.expander("Other", expanded=False):
    seed = st.number_input("Random seed", min_value=0, max_value=10_000_000, step=1, key="seed")
    top_pct = st.slider("Top percentile bucket", 0.1, 10.0, step=0.1, key="top_pct") / 100.0  # 0.001..0.10

# Optionally normalize weights
if normalize:
    wp, wc, ws = _normalize_weights(wp, wc, ws)
st.sidebar.caption(f"Effective weights: wp={wp:.2f}, wc={wc:.2f}, ws={ws:.2f}")

sim_params = SimParams(
    n_users=int(n_users),
    purchase_rate=float(purchase_rate),
    click_rate=float(click_rate),
    sub_rate=float(sub_rate),
    bot_rate=float(bot_rate),
    bot_click_multiplier=float(bot_click_multiplier),
    bot_purchase_rate=float(bot_purchase_rate),
    bot_sub_rate=float(bot_sub_rate),
    seed=int(seed),
)

score_params = ScoreParams(
    p0=float(p0),
    w_purchase=float(wp),
    w_click=float(wc),
    w_sub=float(ws),
)

# -------------------------
# Run
# -------------------------
st.title("UPP Simulator")
st.caption("Stress-test a trust-weighted monetization signal under sparse purchases and bot-inflated clicks.")

users = simulate_and_score(sim_params, score_params)

bots = users[users["is_bot"] == 1]
humans = users[users["is_bot"] == 0]

bot_share_top_naive = bot_share_in_top_pct(users, "naive_click_score", top_pct)
bot_share_top_upp = bot_share_in_top_pct(users, "upp", top_pct)

overall = users[["purchase", "click", "sub", "upp"]].mean()
bot_frac = float(users["is_bot"].mean())

if len(humans) and len(bots):
    naive_gap = float(bots["naive_click_score"].mean() - humans["naive_click_score"].mean())
    upp_gap = float(bots["upp"].mean() - humans["upp"].mean())
else:
    naive_gap = np.nan
    upp_gap = np.nan

st.subheader("Top-Bucket Quality")
delta_top = bot_share_top_naive - bot_share_top_upp if np.isfinite(bot_share_top_naive) and np.isfinite(bot_share_top_upp) else np.nan
k1, k2, k3 = st.columns(3)
with k1:
    st.metric("Bots in top bucket (naive)", f"{bot_share_top_naive:.1%}" if np.isfinite(bot_share_top_naive) else "n/a")
with k2:
    st.metric("Bots in top bucket (UPP)", f"{bot_share_top_upp:.1%}" if np.isfinite(bot_share_top_upp) else "n/a")
with k3:
    st.metric("Improvement (naive - UPP)", f"{delta_top:.1%}" if np.isfinite(delta_top) else "n/a")

st.markdown(
    """
    <style>
    .context-strip {
      font-size: 0.82rem;
      color: #4b5563;
      background: #f8fafc;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 8px 10px;
      margin-top: 4px;
      margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    (
        '<div class="context-strip">'
        f'Users: <b>{len(users):,}</b> | '
        f'Bot share: <b>{bot_frac:.1%}</b> | '
        f'Purchase: <b>{overall["purchase"]:.2%}</b> | '
        f'Click: <b>{overall["click"]:.2%}</b> | '
        f'Sub: <b>{overall["sub"]:.2%}</b> | '
        f'p0: <b>{p0:.3f}</b> | '
        f'Weights (wp,wc,ws): <b>({wp:.2f}, {wc:.2f}, {ws:.2f})</b>'
        "</div>"
    ),
    unsafe_allow_html=True,
)

st.divider()

# -------------------------
# Charts
# -------------------------
st.subheader("Bot share among top users")
bar_df = pd.DataFrame({
    "method": ["Naive click-only", "UPP"],
    "bot_share_top": [bot_share_top_naive, bot_share_top_upp],
})
chart_col, _ = st.columns([2, 1])
with chart_col:
    fig0, ax0 = plt.subplots(figsize=(5.2, 2.8))
    ax0.bar(bar_df["method"], bar_df["bot_share_top"])
    ax0.set_ylim(0, 1)
    ax0.set_ylabel("Bot share")
    ax0.set_title(f"Bot share among top {top_pct*100:.1f}% users")
    st.pyplot(fig0, clear_figure=True, use_container_width=False)

left, right = st.columns(2)

with left:
    fig1 = plot_overlay_hist(
        humans["naive_click_score"].rename("score"),
        bots["naive_click_score"].rename("score"),
        labels=("humans", "bots"),
        title="Naive click-only score: humans vs bots",
        bins=2,
    )
    st.pyplot(fig1, clear_figure=True)

with right:
    fig2 = plot_overlay_hist(
        humans["upp"].rename("upp"),
        bots["upp"].rename("upp"),
        labels=("humans", "bots"),
        title="UPP: humans vs bots",
        bins=40,
    )
    st.pyplot(fig2, clear_figure=True)

st.divider()

with st.expander("Advanced diagnostics", expanded=False):
    st.metric("Naive bot-human gap (click)", f"{naive_gap:.3f}" if np.isfinite(naive_gap) else "n/a")
    st.metric("UPP bot-human gap", f"{upp_gap:.3f}" if np.isfinite(upp_gap) else "n/a")
    st.metric("Mean UPP", f"{overall['upp']:.3f}")

    left2, right2 = st.columns(2)
    with left2:
        fig3 = plot_hist(users["naive_click_percentile"].rename("percentile"), "Naive click percentile (all users)", bins=40)
        st.pyplot(fig3, clear_figure=True)
    with right2:
        fig4 = plot_hist(users["upp_percentile"].rename("percentile"), "UPP percentile (all users)", bins=40)
        st.pyplot(fig4, clear_figure=True)

    diag = pd.DataFrame(
        {
            "group": ["humans", "bots", "all"],
            "count": [len(humans), len(bots), len(users)],
            "purchase_rate": [
                humans["purchase"].mean() if len(humans) else np.nan,
                bots["purchase"].mean() if len(bots) else np.nan,
                users["purchase"].mean(),
            ],
            "click_rate": [
                humans["click"].mean() if len(humans) else np.nan,
                bots["click"].mean() if len(bots) else np.nan,
                users["click"].mean(),
            ],
            "sub_rate": [
                humans["sub"].mean() if len(humans) else np.nan,
                bots["sub"].mean() if len(bots) else np.nan,
                users["sub"].mean(),
            ],
            "mean_upp": [
                humans["upp"].mean() if len(humans) else np.nan,
                bots["upp"].mean() if len(bots) else np.nan,
                users["upp"].mean(),
            ],
            "p90_upp": [
                humans["upp"].quantile(0.9) if len(humans) else np.nan,
                bots["upp"].quantile(0.9) if len(bots) else np.nan,
                users["upp"].quantile(0.9),
            ],
        }
    )
    st.dataframe(diag, use_container_width=True)

st.caption(
    "Tip: Increase bot share and bot click multiplier to see how much bots move UPP. "
    "If bots start dominating, reduce wc or rely more on purchases/subscription."
)
