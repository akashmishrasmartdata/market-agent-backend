"""
P3: data-driven trading edge discovery (the owner's P3 plan of 17 Dec 2026).

The question it answers: is there any intraday trading edge in Indian stocks or index futures that survives costs,
multiple testing and an untouched test? It does not trade, never places an order, never changes the agent's strategy:
its only output is reports and, if (and only if) a candidate passes every gate, one frozen candidate strategy that the
owner may then forward-test in shadow paper. If nothing passes, the verdict is NO VALID STRATEGY and autonomous trading
stays disabled (REQUIRE_VALIDATED_STRATEGY).

    store       Historical Market Data Engine: imports the downloaded 1-minute bars (untrusted files, validated), adjusts
                splits, checks quality, cuts the periods, refuses forward-test bars to research code
    features    Feature Engineering Engine: causal features (each value uses only bars up to and including its own)
    labels      Triple-barrier labelling: target before stop, stop first on a bar that reaches both, net of all charges
    stats       Statistical significance: day-block bootstrap, Benjamini-Hochberg, White's Reality Check / Hansen's SPA,
                deflated Sharpe, probability of backtest overfitting (CSCV)
    hypotheses  The pre-registered hypothesis library (14 research areas), counted for multiple testing
    edge        Trading Edge Discovery Engine: every hypothesis tested on training, the survivors on validation
    models      Trade outcome prediction models (logistic baseline, XGBoost, LightGBM, CatBoost, GARCH, HMM,
                IsolationForest, ensemble), purged walk-forward, calibration, contribution to net results
    candidates  Candidate strategies from the survivors, the cost-adjusted portfolio backtest with the trader's risk limits,
                the comparison with ATPS v1.0, random entries and simple baselines, single-strategy selection
    forward     Freezing a candidate (hash of its rules and models) and scoring it on forward bars only
    report      The reports

Periods (the owner's decision of 17 Dec 2026): 2024-2025 training and chronological validation; 2026 (already reviewed
in P2) research-and-development validation only; every bar from 18 December 2026 on is the independent forward test,
read only by `forward` for a frozen candidate.
"""
