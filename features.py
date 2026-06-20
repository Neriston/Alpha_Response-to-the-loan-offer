import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

NUMERIC = [
    "loan_amount_last", "overdraft_limit_min", "overdraft_limit_max", "offered_rate",
    "cb_rate", "corp_credit_products", "sum_deb_ul_90", "sum_deb_ul_30", "cnt_deb_loan_90",
    "cnt_deb_ul_ip_90", "cnt_deb_ul_ip_30", "balance_rur_amt_30_min", "cnt_cred_loan_90",
    "loan_rev_max_start_non_fin", "loan_rev_min_start_fin", "app_term_mean_360",
    "overdraft_app_term_max_360", "days_from_authperson_registration",
    "fl_hdb_bki_total_active_products", "corp_list", "count_all_corp_dashboard_events",
    "p75_time_spent_minutes", "sum_deb_investment_90",
]

CATEGORICAL = ["db_group_last", "fl_adminarea"]

CLIENT_COLS = [
    "sum_deb_ul_90", "sum_deb_ul_30", "cnt_deb_loan_90", "cnt_deb_ul_ip_90", "cnt_deb_ul_ip_30",
    "balance_rur_amt_30_min", "cnt_cred_loan_90", "days_from_authperson_registration",
    "fl_hdb_bki_total_active_products", "corp_list", "count_all_corp_dashboard_events",
    "p75_time_spent_minutes", "sum_deb_investment_90", "corp_credit_products",
]

def add_basic_features(df):
    df = df.copy()
    day = pd.to_datetime(df["decision_day"])
    df["dow"] = day.dt.dayofweek
    df["month"] = day.dt.month
    df["day_of_month"] = day.dt.day
    df["quarter"] = day.dt.quarter
    df["woy"] = day.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["day_index"] = (day - pd.Timestamp("2024-02-01")).dt.days

    df["rate_spread"] = df["offered_rate"] - df["cb_rate"]
    df["rate_ratio"] = df["offered_rate"] / (df["cb_rate"].abs() + 1e-3)

    df["limit_range"] = df["overdraft_limit_max"] - df["overdraft_limit_min"]
    df["limit_mid"] = 0.5 * (df["overdraft_limit_max"] + df["overdraft_limit_min"])
    df["amount_vs_lmax"] = df["loan_amount_last"] - df["overdraft_limit_max"]
    df["amount_vs_lmin"] = df["loan_amount_last"] - df["overdraft_limit_min"]
    df["amount_vs_lmid"] = df["loan_amount_last"] - df["limit_mid"]
    df["amount_over_range"] = df["amount_vs_lmid"] / (df["limit_range"].abs() + 1e-3)

    df["deb_ul_30_90"] = df["sum_deb_ul_30"] - df["sum_deb_ul_90"]
    df["cnt_ul_ip_30_90"] = df["cnt_deb_ul_ip_30"] - df["cnt_deb_ul_ip_90"]
    df["sum_deb_ul_ratio"] = df["sum_deb_ul_30"] / (df["sum_deb_ul_90"].abs() + 1e-3)
    df["act_score"] = df[
        ["count_all_corp_dashboard_events", "p75_time_spent_minutes", "corp_list", "corp_credit_products"]
    ].mean(axis=1)

    df["n_missing"] = df[NUMERIC].isna().sum(axis=1)
    df["n_missing_client"] = df[CLIENT_COLS].isna().sum(axis=1)
    offer_cols = ["loan_amount_last", "overdraft_limit_min", "overdraft_limit_max",
                  "offered_rate", "app_term_mean_360", "overdraft_app_term_max_360"]
    df["n_missing_offer"] = df[offer_cols].isna().sum(axis=1)

    for col in CATEGORICAL:
        df[col] = df[col].astype("category")
    return df


BASIC_FEATURES = [
    "dow", "month", "day_of_month", "quarter", "woy", "is_weekend", "day_index",
    "rate_spread", "rate_ratio", "limit_range", "limit_mid", "amount_vs_lmax",
    "amount_vs_lmin", "amount_vs_lmid", "amount_over_range", "deb_ul_30_90",
    "cnt_ul_ip_30_90", "sum_deb_ul_ratio", "n_missing", "n_missing_client", "n_missing_offer",
    "act_score",
]


def add_client_features(train, test):
    full = pd.concat([train, test], ignore_index=True, sort=False)
    full["client_key"] = full[CLIENT_COLS].fillna(-999).round(4).astype(str).agg("|".join, axis=1)
    grp = full.groupby("client_key")

    full["client_freq"] = grp["front_id"].transform("size")
    full["client_n_days"] = grp["day_index"].transform("nunique")
    full["client_day_span"] = grp["day_index"].transform(lambda s: s.max() - s.min())
    full["client_rate_mean"] = grp["offered_rate"].transform("mean")
    full["client_rate_std"] = grp["offered_rate"].transform("std")
    full["client_amt_mean"] = grp["loan_amount_last"].transform("mean")
    full["client_lmax_mean"] = grp["overdraft_limit_max"].transform("mean")
    full["rate_vs_cmean"] = full["offered_rate"] - full["client_rate_mean"]
    full["amt_vs_cmean"] = full["loan_amount_last"] - full["client_amt_mean"]

    full["order_in_client"] = grp["day_index"].rank(method="first")
    full["order_frac"] = full["order_in_client"] / full["client_freq"]
    full["is_first"] = (full["order_in_client"] == 1).astype(int)
    full["is_last"] = (full["order_in_client"] == full["client_freq"]).astype(int)
    full["days_since_first"] = full["day_index"] - grp["day_index"].transform("min")
    full["days_to_last"] = grp["day_index"].transform("max") - full["day_index"]

    cols = [
        "client_freq", "client_n_days", "client_day_span", "client_rate_mean", "client_rate_std",
        "rate_vs_cmean", "client_amt_mean", "amt_vs_cmean", "client_lmax_mean", "order_in_client",
        "order_frac", "is_first", "is_last", "days_since_first", "days_to_last",
    ]
    n = len(train)
    for col in cols:
        train[col] = full[col].values[:n]
        test[col] = full[col].values[n:]
    return cols

def target_encode(train, test, y, cols, alpha=30, n_splits=5, seed=1):
    prior = y.mean()
    new_cols = []
    for col in cols:
        name = col + "_te"
        oof = np.full(len(train), prior)
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        for fit_idx, val_idx in skf.split(train, y):
            enc = _smoothed_mean(train[col].iloc[fit_idx], y[fit_idx], prior, alpha)
            oof[val_idx] = train[col].iloc[val_idx].astype(object).map(enc).fillna(prior).values
        train[name] = oof

        enc = _smoothed_mean(train[col], y, prior, alpha)
        test[name] = test[col].astype(object).map(enc).fillna(prior).astype(float).values
        new_cols.append(name)
    return new_cols

def _smoothed_mean(values, target, prior, alpha):
    stats = pd.DataFrame({"k": values.astype(object).values, "y": target}).groupby("k")["y"].agg(["mean", "count"])
    return (stats["mean"] * stats["count"] + prior * alpha) / (stats["count"] + alpha)
