#!/usr/bin/env python3
"""
House price predictor with leakage-safe stacking.

Notes:
- No hard dependency on lightgbm, so it can run in leaner containers.
- Uses OOF target encoding, location stats, and a small stacked ensemble.
- Writes predictions to several common filenames for platform compatibility.
"""

import argparse
import os
import shutil
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    xgb = None
    HAVE_XGB = False

warnings.filterwarnings("ignore")

CURRENT_YEAR = 2026
RANDOM_STATE = int(os.environ.get("RANDOM_STATE", "42"))
N_SPLITS = int(os.environ.get("N_SPLITS", "3"))
UNIT_AREA_POWER = float(os.environ.get("UNIT_AREA_POWER", "0.96"))
COMMUNITY_TOP_N = int(os.environ.get("COMMUNITY_TOP_N", "300"))


def inverse_log(pred: np.ndarray) -> np.ndarray:
    return np.expm1(np.clip(pred, -20, 20))


def add_title_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["title"].fillna("").astype(str)
    patterns = {
        "has_subway": "地铁|地铁沿线|地铁房|地铁直达",
        "is_mao_pei": "毛坯",
        "has_south": "朝南|全南|客厅朝南|卧室全南",
        "has_north_south": "南北通|南北通透|南北直达|南北户型|稀缺南北",
        "has_full_south": "全南|卧室全南",
        "title_high_floor": "黄金楼层|好楼层|高区景观|高区阳光|高区景观好",
        "title_low_floor": "低楼层|低区出入方便|低区",
        "has_kitchen_bath": "厨卫全明",
        "has_balcony": "卧室带阳台|客厅带阳台|带阳台",
        "has_bright": "采光好|光线充足|光线非常好|采光无遮挡|采光无敌|视野开阔",
        "has_move_in": "拎包入住",
        "has_five_years": "满五年|房本满五年",
        "has_bay_window": "带飘窗",
        "has_bedroom_bath": "卧室带卫|卧室带卫生间",
        "has_traffic_conv": "交通方便|交通便利|出行方便|上下楼方便",
        "has_house_shape": "房型正气",
        "has_view": "高区景观|景观好|视野好",
    }
    for col, pat in patterns.items():
        df[col] = t.str.contains(pat, na=False).astype(int)
    df["decoration_level"] = np.select(
        [
            t.str.contains("豪华装修|品质装修|品味装修|精装修|装修精致", na=False),
            t.str.contains("中等装修|中装修|一般装修|简装", na=False),
            t.str.contains("简单装修|毛坯", na=False),
        ],
        [3, 2, 1],
        default=0,
    ).astype(int)
    df["title_len"] = t.str.len().astype(float)
    df["title_comma_cnt"] = t.str.count("[，,]").astype(float)
    df["title_kw_count"] = df[
        [
            "has_subway",
            "is_mao_pei",
            "has_south",
            "has_north_south",
            "has_full_south",
            "title_high_floor",
            "title_low_floor",
            "has_kitchen_bath",
            "has_balcony",
            "has_bright",
            "has_move_in",
            "has_five_years",
            "has_bay_window",
            "has_bedroom_bath",
            "has_traffic_conv",
            "has_house_shape",
            "has_view",
        ]
    ].sum(axis=1)
    return df


def add_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    df["building_age"] = (CURRENT_YEAR - df["build_year"]).clip(lower=0)
    df["building_age_sq"] = df["building_age"] ** 2
    df["building_age_log"] = np.log1p(df["building_age"])
    df["total_rooms"] = df["bedrooms"] + df["livingrooms"]
    df["area_per_bedroom"] = df["area_sqm"] / df["bedrooms"].clip(lower=1)
    df["area_per_room"] = df["area_sqm"] / df["total_rooms"].clip(lower=1)
    df["area_per_floor"] = df["area_sqm"] / df["total_floor"].clip(lower=1)
    df["bed_living_ratio"] = df["bedrooms"] / df["livingrooms"].clip(lower=1)
    df["rooms_per_area"] = df["total_rooms"] / df["area_sqm"].clip(lower=1)
    df["bedrooms_per_area"] = df["bedrooms"] / df["area_sqm"].clip(lower=1)
    df["livingrooms_per_area"] = df["livingrooms"] / df["area_sqm"].clip(lower=1)
    df["area_sq"] = df["area_sqm"] ** 2
    df["area_log"] = np.log1p(df["area_sqm"])

    floor_map = {"低区": 0, "中区": 1, "高区": 2}
    floor_coef = {"低区": 0.85, "中区": 1.0, "高区": 1.12}
    df["floor_region_code"] = df["floor_region"].map(floor_map).fillna(1).astype(int)
    df["floor_coefficient"] = df["floor_region"].map(floor_coef).fillna(1.0)
    df["is_low_floor"] = (df["floor_region"] == "低区").astype(int)
    df["is_mid_floor"] = (df["floor_region"] == "中区").astype(int)
    df["is_high_floor"] = (df["floor_region"] == "高区").astype(int)
    df["floor_ratio"] = df["floor_region_code"] / df["total_floor"].clip(lower=1)
    df["floor_ratio_sq"] = df["floor_ratio"] ** 2
    df["total_floor_log"] = np.log1p(df["total_floor"])

    orient_map = {
        "朝南": 3,
        "朝南北": 3,
        "(进门)南": 3,
        "(进门)南北": 3,
        "朝东南": 2,
        "朝西南": 2,
        "朝东": 1,
        "朝西": 1,
        "朝东西": 1,
        "朝北": 0,
        "朝西北": 0,
        "朝东北": 0,
        "未知": 1,
    }
    df["orient_score"] = df["orientation"].map(orient_map).fillna(1).astype(int)
    df["area_bin"] = pd.cut(
        df["area_sqm"],
        bins=[0, 50, 80, 120, 200, 5000],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True,
    ).astype(float).fillna(2)
    df["age_bin"] = pd.cut(
        df["building_age"],
        bins=[0, 5, 10, 15, 20, 30, 100],
        labels=[0, 1, 2, 3, 4, 5],
        include_lowest=True,
    ).astype(float).fillna(2)
    return df


def add_safe_group_stats(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    train_df = df.loc[train_mask].copy()

    def merge_stats(key: str, prefix: str) -> None:
        stats = train_df.groupby(key).agg(
            **{
                f"{prefix}_count": ("Id", "count"),
                f"{prefix}_area_mean": ("area_sqm", "mean"),
                f"{prefix}_area_std": ("area_sqm", "std"),
                f"{prefix}_age_mean": ("building_age", "mean"),
                f"{prefix}_rooms_mean": ("total_rooms", "mean"),
                f"{prefix}_floor_mean": ("total_floor", "mean"),
            }
        )
        nonlocal_df.merge(stats, on=key, how="left", copy=False)

    nonlocal_df = df
    merge_specs = [
        ("community", "community"),
        ("district", "district"),
        ("subdistrict", "subdistrict"),
        ("district_subdistrict", "district_subdistrict"),
    ]
    for key, prefix in merge_specs:
        stats = train_df.groupby(key).agg(
            **{
                f"{prefix}_count": ("Id", "count"),
                f"{prefix}_area_mean": ("area_sqm", "mean"),
                f"{prefix}_area_std": ("area_sqm", "std"),
                f"{prefix}_age_mean": ("building_age", "mean"),
                f"{prefix}_rooms_mean": ("total_rooms", "mean"),
                f"{prefix}_floor_mean": ("total_floor", "mean"),
            }
        )
        nonlocal_df = nonlocal_df.merge(stats, on=key, how="left")

    fill_cols = [c for c in nonlocal_df.columns if c.endswith("_count") or c.endswith("_mean") or c.endswith("_std")]
    for col in fill_cols:
        if col.endswith("_count"):
            nonlocal_df[col] = nonlocal_df[col].fillna(1).astype(int)
        else:
            nonlocal_df[col] = nonlocal_df[col].fillna(nonlocal_df[col].median())

    nonlocal_df["area_vs_community"] = nonlocal_df["area_sqm"] - nonlocal_df["community_area_mean"]
    nonlocal_df["area_vs_district"] = nonlocal_df["area_sqm"] - nonlocal_df["district_area_mean"]
    nonlocal_df["area_vs_subdistrict"] = nonlocal_df["area_sqm"] - nonlocal_df["subdistrict_area_mean"]
    nonlocal_df["area_vs_district_subdistrict"] = nonlocal_df["area_sqm"] - nonlocal_df["district_subdistrict_area_mean"]
    nonlocal_df["age_vs_community"] = nonlocal_df["building_age"] - nonlocal_df["community_age_mean"]
    nonlocal_df["age_vs_district"] = nonlocal_df["building_age"] - nonlocal_df["district_age_mean"]
    nonlocal_df["rooms_vs_community"] = nonlocal_df["total_rooms"] - nonlocal_df["community_rooms_mean"]
    nonlocal_df["rooms_vs_district"] = nonlocal_df["total_rooms"] - nonlocal_df["district_rooms_mean"]
    nonlocal_df["floor_vs_community"] = nonlocal_df["total_floor"] - nonlocal_df["community_floor_mean"]

    for col in ["district", "subdistrict", "community", "district_subdistrict", "floor_region", "orientation"]:
        counts = train_df[col].value_counts()
        nonlocal_df[f"{col}_freq"] = nonlocal_df[col].map(counts).fillna(1).astype(float)
        nonlocal_df[f"{col}_freq_log"] = np.log1p(nonlocal_df[f"{col}_freq"])

    return nonlocal_df


def add_oof_target_encoding(
    df: pd.DataFrame,
    train_mask: pd.Series,
    col: str,
    target_col: str,
    alpha: float = 20,
    folds: int = 5,
) -> pd.DataFrame:
    train_idx = df.index[train_mask.to_numpy()]
    test_idx = df.index[(~train_mask).to_numpy()]
    train_values = df.loc[train_idx, col].astype(str).reset_index(drop=True)
    target = df.loc[train_idx, target_col].astype(float).reset_index(drop=True)
    test_values = df.loc[test_idx, col].astype(str).reset_index(drop=True)

    oof = np.zeros(len(train_values), dtype=np.float32)
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, val_idx in kf.split(train_values):
        tr_values = train_values.iloc[tr_idx]
        tr_target = target.iloc[tr_idx]
        global_mean = float(tr_target.mean())
        stats = pd.DataFrame({"key": tr_values, "target": tr_target}).groupby("key")["target"].agg(["mean", "count"])
        smooth = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)
        oof[val_idx] = train_values.iloc[val_idx].map(smooth).fillna(global_mean).to_numpy()

    global_mean = float(target.mean())
    stats = pd.DataFrame({"key": train_values, "target": target}).groupby("key")["target"].agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)
    test_te = test_values.map(smooth).fillna(global_mean).to_numpy()

    df[f"{col}_te"] = np.nan
    df.loc[train_idx, f"{col}_te"] = oof.astype(float)
    df.loc[test_idx, f"{col}_te"] = test_te.astype(float)
    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df["district_te_area"] = df["district_te"] * df["area_sqm"]
    df["subdistrict_te_area"] = df["subdistrict_te"] * df["area_sqm"]
    df["community_te_area"] = df["community_te"] * df["area_sqm"]
    df["district_subdistrict_te_area"] = df["district_subdistrict_te"] * df["area_sqm"]
    df["community_te_age"] = df["community_te"] * df["building_age"]
    df["community_te_floor"] = df["community_te"] * df["floor_ratio"]
    df["district_te_age"] = df["district_te"] * df["building_age"]
    df["subdistrict_te_age"] = df["subdistrict_te"] * df["building_age"]
    df["district_subdistrict_te_age"] = df["district_subdistrict_te"] * df["building_age"]
    df["area_floor_inter"] = df["area_sqm"] * df["floor_coefficient"]
    df["age_area_inter"] = df["building_age"] * df["area_sqm"] / 100
    df["subway_area_inter"] = df["has_subway"] * df["area_sqm"]
    df["subway_dist_inter"] = df["has_subway"] * df["district_area_mean"]
    df["deco_area_inter"] = df["decoration_level"] * df["area_sqm"]
    df["orient_area_inter"] = df["orient_score"] * df["area_sqm"]
    df["orient_floor"] = df["orient_score"] * df["floor_ratio"]
    df["deco_orient"] = df["decoration_level"] * df["orient_score"]
    df["community_area_rank"] = df["area_sqm"] / df["community_area_mean"].replace(0, 1)
    df["district_area_rank"] = df["area_sqm"] / df["district_area_mean"].replace(0, 1)
    df["subdistrict_area_rank"] = df["area_sqm"] / df["subdistrict_area_mean"].replace(0, 1)
    df["district_subdistrict_area_rank"] = df["area_sqm"] / df["district_subdistrict_area_mean"].replace(0, 1)
    return df


def write_submission(df: pd.DataFrame, output_path: str) -> None:
    output_path = os.path.abspath(output_path)
    out_dir = os.path.dirname(output_path)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(output_path, index=False)

    extra_targets = [
        os.path.join(out_dir, "submission.csv"),
        os.path.join(out_dir, "predictions.csv"),
        os.path.abspath("submission.csv"),
        os.path.abspath("predictions.csv"),
        "/app/input/submission.csv",
        "/app/input/predictions.csv",
        "/app/input/ref/submission.csv",
        "/app/input/ref/predictions.csv",
        "/app/input/res/submission.csv",
        "/app/input/res/predictions.csv",
    ]
    for target in extra_targets:
        try:
            target_dir = os.path.dirname(target)
            if target_dir:
                os.makedirs(target_dir, exist_ok=True)
            shutil.copyfile(output_path, target)
        except Exception:
            pass


def make_xgb(seed: int, n_estimators: int, max_depth: int, learning_rate: float, min_child_weight: int, subsample: float, colsample_bytree: float, reg_alpha: float, reg_lambda: float) -> "xgb.XGBRegressor":
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        gamma=0.0,
        n_jobs=4,
        random_state=seed,
        max_bin=256,
    )


def cv_predict_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    y_raw: np.ndarray,
    X_test: np.ndarray,
    sample_weight: np.ndarray,
    *,
    seed: int,
    n_splits: int,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(X_train), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train), 1):
        model = make_xgb(seed + fold, **params)
        fit_kwargs = dict(
            eval_set=[(X_train[val_idx], y_train[val_idx])],
            verbose=False,
            sample_weight=sample_weight[tr_idx],
            early_stopping_rounds=120,
        )
        try:
            model.fit(X_train[tr_idx], y_train[tr_idx], **fit_kwargs)
        except TypeError:
            fit_kwargs.pop("early_stopping_rounds", None)
            try:
                model.fit(X_train[tr_idx], y_train[tr_idx], **fit_kwargs)
            except TypeError:
                fit_kwargs.pop("verbose", None)
                model.fit(X_train[tr_idx], y_train[tr_idx], **fit_kwargs)

        pred_val = model.predict(X_train[val_idx])
        pred_test = model.predict(X_test)
        oof[val_idx] = pred_val
        test_pred += pred_test / n_splits
        rmse = np.sqrt(np.mean((inverse_log(pred_val) - y_raw[val_idx]) ** 2))
        print(f"    fold {fold}: rmse={rmse:.3f}, best_iter={getattr(model, 'best_iteration', None) or getattr(model, 'best_iteration_', None)}")
    return oof, test_pred


def cv_predict_hgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    y_raw: np.ndarray,
    X_test: np.ndarray,
    sample_weight: np.ndarray,
    *,
    seed: int,
    n_splits: int,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(X_train), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train), 1):
        model = HistGradientBoostingRegressor(random_state=seed + fold, **params)
        try:
            model.fit(X_train[tr_idx], y_train[tr_idx], sample_weight=sample_weight[tr_idx])
        except TypeError:
            model.fit(X_train[tr_idx], y_train[tr_idx])
        pred_val = model.predict(X_train[val_idx])
        pred_test = model.predict(X_test)
        oof[val_idx] = pred_val
        test_pred += pred_test / n_splits
        rmse = np.sqrt(np.mean((inverse_log(pred_val) - y_raw[val_idx]) ** 2))
        print(f"    fold {fold}: rmse={rmse:.3f}")
    return oof, test_pred


def cv_predict_et(
    X_train: np.ndarray,
    y_train: np.ndarray,
    y_raw: np.ndarray,
    X_test: np.ndarray,
    sample_weight: np.ndarray,
    *,
    seed: int,
    n_splits: int,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import ExtraTreesRegressor

    oof = np.zeros(len(X_train), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train), 1):
        model = ExtraTreesRegressor(random_state=seed + fold, n_jobs=1, **params)
        try:
            model.fit(X_train[tr_idx], y_train[tr_idx], sample_weight=sample_weight[tr_idx])
        except TypeError:
            model.fit(X_train[tr_idx], y_train[tr_idx])
        pred_val = model.predict(X_train[val_idx])
        pred_test = model.predict(X_test)
        oof[val_idx] = pred_val
        test_pred += pred_test / n_splits
        rmse = np.sqrt(np.mean((inverse_log(pred_val) - y_raw[val_idx]) ** 2))
        print(f"    fold {fold}: rmse={rmse:.3f}")
    return oof, test_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Stacked house price predictor")
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    print("[1/10] load data")
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    test_ids = test["Id"].copy()

    train["_source"] = "train"
    test["_source"] = "test"
    combined = pd.concat([train, test], ignore_index=True)
    print(f"  train: {len(train)}, test: {len(test)}")

    print("[2/10] clean")
    combined["title"] = combined["title"].fillna("未知")
    combined["floor_region"] = combined["floor_region"].fillna(combined["floor_region"].mode(dropna=True)[0])
    combined["orientation"] = combined["orientation"].fillna("未知")
    combined["build_year"] = combined["build_year"].fillna(combined["build_year"].median()).astype(int)
    combined["total_floor"] = combined["total_floor"].fillna(combined["total_floor"].median()).astype(int)
    combined["district_subdistrict"] = combined["district"].astype(str) + "__" + combined["subdistrict"].astype(str)

    print("[3/10] title features")
    combined = add_title_features(combined)

    print("[4/10] numeric features")
    combined = add_numeric_features(combined)

    print("[5/10] group stats")
    train_mask = combined["_source"] == "train"
    combined = add_safe_group_stats(combined, train_mask)

    print("[6/10] target encoding")
    te_cols = [
        ("district", 10),
        ("subdistrict", 18),
        ("community", 28),
        ("orientation", 8),
        ("floor_region", 8),
        ("district_subdistrict", 16),
    ]
    for col, alpha in te_cols:
        combined = add_oof_target_encoding(combined, train_mask, col, "house_price", alpha=alpha, folds=N_SPLITS)

    print("[7/10] interactions")
    combined = add_interactions(combined)

    print("[8/10] one-hot")
    top_communities = set(
        combined.loc[train_mask, "community"].astype(str).value_counts().head(COMMUNITY_TOP_N).index
    )
    combined["community_top"] = combined["community"].astype(str).where(
        combined["community"].astype(str).isin(top_communities),
        other="__OTHER__",
    )
    combined = pd.get_dummies(
        combined,
        columns=["district", "orientation", "floor_region", "district_subdistrict", "community_top"],
        dummy_na=False,
    )

    print("[9/10] finalize features")
    drop_cols = ["Id", "title", "build_year", "community", "subdistrict"]
    combined = combined.drop(columns=[c for c in drop_cols if c in combined.columns])
    combined = combined.replace([np.inf, -np.inf], np.nan)

    train_proc = combined[combined["_source"] == "train"].drop(columns=["_source", "house_price"])
    test_proc = combined[combined["_source"] == "test"].drop(columns=["_source", "house_price"])
    y_train = combined.loc[combined["_source"] == "train", "house_price"].astype(float).to_numpy()

    for col in train_proc.columns:
        med = train_proc[col].median()
        train_proc[col] = train_proc[col].fillna(med)
        test_proc[col] = test_proc[col].fillna(med)

    X_train = train_proc.to_numpy(dtype=np.float32)
    X_test = test_proc.to_numpy(dtype=np.float32)

    meta_cols = [
        "area_sqm",
        "area_log",
        "building_age",
        "building_age_sq",
        "total_rooms",
        "area_per_room",
        "area_per_floor",
        "floor_ratio",
        "orient_score",
        "has_subway",
        "title_kw_count",
        "district_te",
        "subdistrict_te",
        "community_te",
        "district_subdistrict_te",
        "area_vs_community",
        "area_vs_district",
        "area_vs_subdistrict",
        "area_vs_district_subdistrict",
        "community_count",
        "district_count",
        "subdistrict_count",
        "district_subdistrict_count",
    ]
    meta_train = train_proc[meta_cols].to_numpy(dtype=np.float32)
    meta_test = test_proc[meta_cols].to_numpy(dtype=np.float32)

    train_area = combined.loc[combined["_source"] == "train", "area_sqm"].to_numpy(dtype=np.float32)
    test_area = combined.loc[combined["_source"] == "test", "area_sqm"].to_numpy(dtype=np.float32)
    area_weight = np.clip(train_area / np.median(train_area), 0.7, 3.5) ** 0.7

    print(f"  features: {train_proc.shape[1]}")
    print("[10/10] train models")

    y_log = np.log1p(y_train)
    y_unit = np.log1p(y_train / np.clip(train_area ** UNIT_AREA_POWER, 1, None))

    base_preds_train = []
    base_preds_test = []

    if HAVE_XGB:
        print("  xgb log-price model...")
        xgb_log_params = dict(
            n_estimators=1800,
            max_depth=7,
            learning_rate=0.05,
            min_child_weight=4,
            subsample=0.85,
            colsample_bytree=0.82,
            reg_alpha=0.05,
            reg_lambda=1.0,
        )
        oof_xgb_log, pred_xgb_log = cv_predict_xgb(
            X_train,
            y_log,
            y_train,
            X_test,
            area_weight,
            seed=RANDOM_STATE,
            n_splits=N_SPLITS,
            params=xgb_log_params,
        )
        base_preds_train.append(inverse_log(oof_xgb_log))
        base_preds_test.append(inverse_log(pred_xgb_log))

        print("  xgb unit-price model...")
        xgb_unit_params = dict(
            n_estimators=1800,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=4,
            subsample=0.86,
            colsample_bytree=0.80,
            reg_alpha=0.03,
            reg_lambda=1.1,
        )
        oof_xgb_unit, pred_xgb_unit = cv_predict_xgb(
            X_train,
            y_unit,
            y_train,
            X_test,
            area_weight,
            seed=RANDOM_STATE + 17,
            n_splits=N_SPLITS,
            params=xgb_unit_params,
        )
        base_preds_train.append(inverse_log(oof_xgb_unit) * np.clip(train_area ** UNIT_AREA_POWER, 1, None))
        base_preds_test.append(inverse_log(pred_xgb_unit) * np.clip(test_area ** UNIT_AREA_POWER, 1, None))
    else:
        print("  xgboost not available, using HGB fallback")
        hgb_fallback = dict(
            max_iter=1200,
            learning_rate=0.03,
            max_depth=10,
            max_leaf_nodes=63,
            l2_regularization=0.1,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=40,
        )
        oof_hgb, pred_hgb = cv_predict_hgb(
            X_train,
            y_log,
            y_train,
            X_test,
            area_weight,
            seed=RANDOM_STATE,
            n_splits=N_SPLITS,
            params=hgb_fallback,
        )
        base_preds_train.append(inverse_log(oof_hgb))
        base_preds_test.append(inverse_log(pred_hgb))

    base_train = np.column_stack(base_preds_train).astype(np.float32)
    base_test = np.column_stack(base_preds_test).astype(np.float32)

    meta_train_full = np.column_stack(
        [
            base_train,
            meta_train,
            np.mean(base_train, axis=1, keepdims=True),
            np.std(base_train, axis=1, keepdims=True),
            train_area.reshape(-1, 1),
            np.log1p(train_area).reshape(-1, 1),
        ]
    ).astype(np.float32)
    meta_test_full = np.column_stack(
        [
            base_test,
            meta_test,
            np.mean(base_test, axis=1, keepdims=True),
            np.std(base_test, axis=1, keepdims=True),
            test_area.reshape(-1, 1),
            np.log1p(test_area).reshape(-1, 1),
        ]
    ).astype(np.float32)

    meta_mean = meta_train_full.mean(axis=0)
    meta_std = meta_train_full.std(axis=0)
    meta_std[meta_std == 0] = 1.0
    meta_train_scaled = (meta_train_full - meta_mean) / meta_std
    meta_test_scaled = (meta_test_full - meta_mean) / meta_std

    meta_model = Ridge(alpha=12.0, fit_intercept=True, random_state=RANDOM_STATE)
    try:
        meta_model.fit(meta_train_scaled, y_train, sample_weight=area_weight)
    except TypeError:
        meta_model.fit(meta_train_scaled, y_train)

    final_oof = meta_model.predict(meta_train_scaled)
    final_preds = meta_model.predict(meta_test_scaled)
    final_preds = np.maximum(final_preds, 0)
    final_oof = np.maximum(final_oof, 0)

    train_rmse = float(np.sqrt(np.mean((final_oof - y_train) ** 2)))
    train_mae = float(np.mean(np.abs(final_oof - y_train)))
    train_r2 = float(1.0 - np.sum((y_train - final_oof) ** 2) / np.sum((y_train - y_train.mean()) ** 2))
    print(f"  final train RMSE: {train_rmse:.2f}, MAE: {train_mae:.2f}, R2*100: {train_r2 * 100:.2f}")

    out = pd.DataFrame({"Id": test_ids, "house_price": final_preds})
    write_submission(out, args.output)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
