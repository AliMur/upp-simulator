from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimParams:
    n_users: int = 10_000

    # non-bot rates
    purchase_rate: float = 0.05
    click_rate: float = 0.25
    sub_rate: float = 0.08

    # bots
    bot_rate: float = 0.10
    bot_click_multiplier: float = 10.0
    bot_purchase_rate: float = 0.0
    bot_sub_rate: float = 0.0

    seed: int = 42


def simulate_users(params: SimParams) -> pd.DataFrame:
    rng = np.random.default_rng(params.seed)

    n = params.n_users
    is_bot = rng.random(n) < params.bot_rate

    # Non-bot signals
    purchase = rng.random(n) < params.purchase_rate
    click = rng.random(n) < params.click_rate
    sub = rng.random(n) < params.sub_rate

    # Override for bots
    bot_click_rate = min(1.0, params.click_rate * params.bot_click_multiplier)

    purchase = np.where(is_bot, rng.random(n) < params.bot_purchase_rate, purchase)
    click = np.where(is_bot, rng.random(n) < bot_click_rate, click)
    sub = np.where(is_bot, rng.random(n) < params.bot_sub_rate, sub)

    return pd.DataFrame({
        "user_id": np.arange(n),
        "is_bot": is_bot.astype(int),
        "purchase": purchase.astype(int),
        "click": click.astype(int),
        "sub": sub.astype(int)
    })