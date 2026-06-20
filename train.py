import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata

from features import (
    NUMERIC, CATEGORICAL, BASIC_FEATURES,
    add_basic_features, add_client_features, target_encode,
)

TRAIN_PATH = "train_apps.csv"
TEST_PATH = "test_apps.csv"
OUT_PATH = "submission.csv"

TE_COLS = ["fl_adminarea", "db_group_last", "dow", "month", "quarter"]

SEEDS = [42, 7, 2024]

BLEND = np.array([0.45, 0.10, 0.45])

LGB_PARAMS = dict(
    objective="binary", metric="auc", learning_rate=0.02,
    num_leaves=205, min_child_samples=257, feature_fraction=0.303,
    bagging_fraction=0.725, bagging_freq=1, lambda_l1=0.13, lambda_l2=0.0054,
    min_gain_to_split=0.074, max_depth=8, feature_pre_filter=False,
    n_jobs=-1, verbose=-1,
)

XGB_PARAMS = dict(
    objective="binary:logistic", eval_metric="auc", eta=0.02, max_depth=10,
    subsample=0.947, colsample_bytree=0.305, min_child_weight=17.5,
    reg_lambda=0.298, reg_alpha=7.89, gamma=0.47, tree_method="hist",
)

CAT_PARAMS = dict(
    iterations=6000, learning_rate=0.025, depth=7, l2_leaf_reg=5,
    loss_function="Logloss", eval_metric="AUC", thread_count=-1, verbose=False,
)

def load():
    train = add_basic_features(pd.read_csv(TRAIN_PATH))
    test = add_basic_features(pd.read_csv(TEST_PATH))
    for col in CATEGORICAL:
        union = pd.api.types.union_categoricals([train[col], test[col]]).categories
        train[col] = train[col].cat.set_categories(union)
        test[col] = test[col].cat.set_categories(union)
    return train, test


def best_rounds(train, y, feats, cat_feats):
    order = pd.to_datetime(train["decision_day"]).astype("int64").values
    cut = np.quantile(order, 0.88)
    tr, val = order <= cut, order > cut
    rounds = {}

    dtr = lgb.Dataset(train.loc[tr, feats["lgb"]], y[tr], categorical_feature=CATEGORICAL)
    dval = lgb.Dataset(train.loc[val, feats["lgb"]], y[val], reference=dtr)
    m = lgb.train(dict(LGB_PARAMS, seed=42), dtr, 6000, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    rounds["lgb"] = m.best_iteration

    a, b = _cat_frames(train.loc[tr], train.loc[val], feats["cat"])
    m = CatBoostClassifier(**dict(CAT_PARAMS, od_type="Iter", od_wait=200), random_seed=42)
    m.fit(Pool(a, y[tr], cat_features=CATEGORICAL), eval_set=Pool(b, y[val], cat_features=CATEGORICAL))
    rounds["cat"] = m.get_best_iteration()

    dtr = xgb.DMatrix(train.loc[tr, feats["xgb"]], label=y[tr], enable_categorical=True)
    dval = xgb.DMatrix(train.loc[val, feats["xgb"]], label=y[val], enable_categorical=True)
    m = xgb.train(dict(XGB_PARAMS, seed=42), dtr, 6000, evals=[(dval, "v")],
                  early_stopping_rounds=200, verbose_eval=False)
    rounds["xgb"] = m.best_iteration

    return {k: int(v * 1.1) for k, v in rounds.items()}


def _cat_frames(train_df, pred_df, feats):
    a, b = train_df[feats].copy(), pred_df[feats].copy()
    for col in CATEGORICAL:
        a[col] = a[col].astype(str)
        b[col] = b[col].astype(str)
    return a, b


def fit_predict(train, y, test, feats, rounds):
    preds = {"lgb": np.zeros(len(test)), "cat": np.zeros(len(test)), "xgb": np.zeros(len(test))}

    for seed in SEEDS:
        dtr = lgb.Dataset(train[feats["lgb"]], y, categorical_feature=CATEGORICAL)
        m = lgb.train(dict(LGB_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed),
                      dtr, rounds["lgb"])
        preds["lgb"] += m.predict(test[feats["lgb"]]) / len(SEEDS)

        a, b = _cat_frames(train, test, feats["cat"])
        m = CatBoostClassifier(**dict(CAT_PARAMS, iterations=rounds["cat"]), random_seed=seed)
        m.fit(Pool(a, y, cat_features=CATEGORICAL))
        preds["cat"] += m.predict_proba(b)[:, 1] / len(SEEDS)

        dtr = xgb.DMatrix(train[feats["xgb"]], label=y, enable_categorical=True)
        m = xgb.train(dict(XGB_PARAMS, seed=seed), dtr, rounds["xgb"])
        preds["xgb"] += m.predict(xgb.DMatrix(test[feats["xgb"]], enable_categorical=True)) / len(SEEDS)

    return preds


def blend(preds):
    ranks = np.vstack([rankdata(preds["lgb"]), rankdata(preds["cat"]), rankdata(preds["xgb"])]).T
    ranks /= len(preds["lgb"])
    return ranks @ BLEND


train, test = load()
y = train["target_value"].astype(int).values

client_cols = add_client_features(train, test)
te_cols = target_encode(train, test, y, TE_COLS)

gbm = NUMERIC + BASIC_FEATURES + client_cols + te_cols + CATEGORICAL
feats = {
    "lgb": gbm,
    "xgb": gbm,
    "cat": NUMERIC + BASIC_FEATURES + client_cols + CATEGORICAL,
}

rounds = best_rounds(train, y, feats, feats["cat"])

preds = fit_predict(train, y, test, feats, rounds)
test["target_value"] = blend(preds)

test[["front_id", "target_value"]].to_csv(OUT_PATH, index=False)
print("saved", OUT_PATH)
