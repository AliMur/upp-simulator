# run_core.py
from sim.generator import SimParams, simulate_users
from sim.scoring import ScoreParams, compute_upp


def main() -> None:
    # Keep this small so it runs instantly (blog demo constraints)
    params = SimParams(
        n_users=10_000,
        purchase_rate=0.05,
        click_rate=0.25,
        sub_rate=0.08,
        bot_rate=0.15,
        bot_click_multiplier=20.0,
        bot_purchase_rate=0.0,
        bot_sub_rate=0.0,
        seed=7,
    )

    users = simulate_users(params)

    sp = ScoreParams(
        p0=0.05,
        w_purchase=0.8,
        w_click=0.2,
        w_sub=0.3,
    )

    users_scored = compute_upp(users, sp)

    # Quick sanity prints
    summary = users_scored[["is_bot", "purchase", "click", "sub", "upp"]].groupby("is_bot").mean()
    print("=== Mean rates and UPP by is_bot (0=human, 1=bot) ===")
    print(summary)

    print("\n=== UPP percentiles (overall) ===")
    print(users_scored["upp"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))

    # Optional: export for quick inspection
    # users_scored.to_csv("users_scored.csv", index=False)


if __name__ == "__main__":
    main()