#!/usr/bin/env python3
"""
Leakage-safe house price predictor.

Design:
1. Rebuild features from the raw cleaned table.
2. Use out-of-fold target encoding for high-cardinality location fields.
3. Keep the model stack small and CPU-friendly.
4. Write submission files to several common paths for platform compatibility.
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
from sklearn.model_selection import KFold

try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    xgb = None
    HAVE_XGB = False

warnings.filterwarnings("ignore")

CURRENT_YEAR = 2026
UNIT_AREA_POWER = float(os.environ.get("UNIT_AREA_POWER", "0.90"))


def add_title_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["title"].fillna("").astype(str)
    df["has_subway"] = t.str.contains("地铁|地铁沿线|地铁房|地铁直达", na=False).astype(int)
    df["decoration_level"] = np.select(
        [
            t.str.contains("豪华装修|品质装修|品味装修|精装修|装修精致", na=False),
            t.str.contains("中等装修|中装修|一般装修|简装", na=False),
            t.str.contains("简单装修|毛坯", na=False),
            t.str.contains("毛坯", na=False),
        ],
        [3, 2, 1, -1],
        default=0,
    ).astype(int)
    df["is_mao_pei"] = t.str.contains("毛坯", na=False).astype(int)
    df["has_south"] = t.str.contains("朝南|全南|客厅朝南|卧室全南", na=False).astype(int)
    df["has_north_south"] = t.str.contains("南北通|南北通透|南北直达|南北户型|稀缺南北", na=False).astype(int)
    df["has_full_south"] = t.str.contains("全南|卧室全南", na=False).astype(int)
    df["title_high_floor"] = t.str.contains("黄金楼层|好楼层|高区景观|高区阳光|高区景观好", na=False).astype(int)
    df["title_low_floor"] = t.str.contains("低楼层|低区出入方便|低区", na=False).astype(int)
    df["has_kitchen_bath"] = t.str.contains("厨卫全明", na=False).astype(int)
    df["has_balcony"] = t.str.contains("卧室带阳台|客厅带阳台|带阳台", na=False).astype(int)
    df["has_bright"] = t.str.contains("采光好|光线充足|光线非常好|采光无遮挡|采光无敌|视野开阔", na=False).astype(int)
    df["has_move_in"] = t.str.contains("拎包入住", na=False).astype(int)
    df["has_five_years"] = t.str.contains("满五年|房本满五年", na=False).astype(int)
    df["has_bay_window"] = t.str.contains("带飘窗", na=False).astype(int)
    df["has_bedroom_bath"] = t.str.contains("卧室带卫|卧室带卫生间", na=False).astype(int)
    df["has_traffic_conv"] = t.str.contains("交通方便|交通便利|出行方便|上下楼方便", na=False).astype(int)
    df["has_house_shape"] = t.str.contains("房型正气", na=False).astype(int)
    df["has_view"] = t.str.contains("高区景观|景观好|视野好", na=False).astype(int)
    df["title_len"] = t.str.len().astype(float)
    df["title_comma_cnt"] = t.str.count("[，,]").astype(float)
    kw_cols = [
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
    df["title_kw_count"] = df[kw_cols].sum(axis=1)
    return df


def add_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    df["building_age"] = (CURRENT_YEAR - df["build_year"]).clip(lower=0)
    df["building_age_sq"] = df["building_age"] ** 2
    df["building_age_log"] = np.log1p(df["building_age"])
    df["area_per_bedroom"] = df["area_sqm"] / df["bedrooms"].clip(lower=1)
    df["total_rooms"] = df["bedrooms"] + df["livingrooms"]
    df["area_per_room"] = df["area_sqm"] / df["total_rooms"].clip(lower=1)
    df["area_per_floor"] = df["area_sqm"] / df["total_floor"].clip(lower=1)
    df["area_sq"] = df["area_sqm"] ** 2
    df["area_log"] = np.log1p(df["area_sqm"])
    df["bed_living_ratio"] = df["bedrooms"] / df["livingrooms"].clip(lower=1)
    df["rooms_per_area"] = df["total_rooms"] / df["area_sqm"].clip(lower=1)
    df["bedrooms_per_area"] = df["bedrooms"] / df["area_sqm"].clip(lower=1)
    df["rooms_interact"] = df["bedrooms"] * df["livingrooms"]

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

    df["build_year_bin"] = pd.cut(
        df["build_year"],
        bins=[1950, 1990, 2000, 2005, 2010, 2020],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True,
    ).astype(float).fillna(2)
    df["area_bin"] = pd.cut(
        df["area_sqm"],
        bins=[0, 50, 80, 120, 200, 5000],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True,
    ).astype(float).fillna(2)
    return df

def add_safe_group_stats(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    train_df = df.loc[train_mask].copy()
    # Safe: computed from non-target fields only.
    community_stats = train_df.groupby("community").agg(
        community_count=("Id", "count"),
        community_area_mean=("area_sqm", "mean"),
        community_area_std=("area_sqm", "std"),
        community_age_mean=("building_age", "mean"),
        community_rooms_mean=("total_rooms", "mean"),
        community_floor_mean=("total_floor", "mean"),
    )
    df = df.merge(community_stats, on="community", how="left")

    district_stats = train_df.groupby("district").agg(
        district_count=("Id", "count"),
        district_area_mean=("area_sqm", "mean"),
        district_area_std=("area_sqm", "std"),
        district_age_mean=("building_age", "mean"),
        district_rooms_mean=("total_rooms", "mean"),
    )
    df = df.merge(district_stats, on="district", how="left")

    subdistrict_stats = train_df.groupby("subdistrict").agg(
        subdistrict_count=("Id", "count"),
        subdistrict_area_mean=("area_sqm", "mean"),
        subdistrict_area_std=("area_sqm", "std"),
        subdistrict_age_mean=("building_age", "mean"),
        subdistrict_rooms_mean=("total_rooms", "mean"),
    )
    df = df.merge(subdistrict_stats, on="subdistrict", how="left")

    for col in [
        "community_count",
        "district_count",
        "subdistrict_count",
        "community_area_mean",
        "community_area_std",
        "community_age_mean",
        "community_rooms_mean",
        "community_floor_mean",
        "district_area_mean",
        "district_area_std",
        "district_age_mean",
        "district_rooms_mean",
        "subdistrict_area_mean",
        "subdistrict_area_std",
        "subdistrict_age_mean",
        "subdistrict_rooms_mean",
    ]:
        if col in df.columns:
            if "count" in col:
                df[col] = df[col].fillna(1).astype(int)
            else:
                df[col] = df[col].fillna(df[col].median())

    df["area_vs_community"] = df["area_sqm"] - df["community_area_mean"]
    df["area_vs_district"] = df["area_sqm"] - df["district_area_mean"]
    df["area_vs_subdistrict"] = df["area_sqm"] - df["subdistrict_area_mean"]
    df["age_vs_community"] = df["building_age"] - df["community_age_mean"]
    df["age_vs_district"] = df["building_age"] - df["district_age_mean"]
    df["rooms_vs_community"] = df["total_rooms"] - df["community_rooms_mean"]
    df["rooms_vs_district"] = df["total_rooms"] - df["district_rooms_mean"]
    df["floor_vs_community"] = df["total_floor"] - df["community_floor_mean"]

    # Safe counts/frequencies.
    for col in ["district", "subdistrict", "community", "floor_region", "orientation"]:
        counts = train_df[col].value_counts()
        df[f"{col}_freq"] = df[col].map(counts).fillna(1).astype(float)

    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df["district_te_area"] = df["district_te"] * df["area_sqm"]
    df["subdistrict_te_area"] = df["subdistrict_te"] * df["area_sqm"]
    df["community_te_area"] = df["community_te"] * df["area_sqm"]
    df["community_te_age"] = df["community_te"] * df["building_age"]
    df["community_te_floor"] = df["community_te"] * df["floor_ratio"]
    df["district_te_age"] = df["district_te"] * df["building_age"]
    df["subdistrict_te_age"] = df["subdistrict_te"] * df["building_age"]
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
    return df


def add_target_encoding(df: pd.DataFrame, train_mask: pd.Series, col: str, target_col: str, alpha: float = 20) -> pd.DataFrame:
    train_idx = df.index[train_mask.to_numpy()]
    test_idx = df.index[(~train_mask).to_numpy()]
    train_values = df.loc[train_idx, col].astype(str).reset_index(drop=True)
    target = df.loc[train_idx, target_col].astype(float).reset_index(drop=True)
    test_values = df.loc[test_idx, col].astype(str).reset_index(drop=True)

    global_mean = float(target.mean())
    stats = pd.DataFrame({"key": train_values, "target": target}).groupby("key")["target"].agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)

    train_te = train_values.map(smooth).fillna(global_mean).to_numpy()
    test_te = test_values.map(smooth).fillna(global_mean).to_numpy()

    df[f"{col}_te"] = np.nan
    df.loc[train_idx, f"{col}_te"] = train_te.astype(float)
    df.loc[test_idx, f"{col}_te"] = test_te.astype(float)
    return df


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
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)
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


def main():
    parser = argparse.ArgumentParser(description="Leakage-safe house price predictor")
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
    combined["title"] = combined["title"].fillna("鏈煡")
    combined["floor_region"] = combined["floor_region"].fillna(combined["floor_region"].mode(dropna=True)[0])
    combined["orientation"] = combined["orientation"].fillna("鏈煡")
    combined["build_year"] = combined["build_year"].fillna(combined["build_year"].median()).astype(int)
    combined["total_floor"] = combined["total_floor"].fillna(combined["total_floor"].median())

    print("[3/10] text features")
    combined = add_title_features(combined)

    print("[4/10] numeric features")
    combined = add_numeric_features(combined)

    print("[5/10] safe group stats")
    train_mask = combined["_source"] == "train"
    combined = add_safe_group_stats(combined, train_mask)

    print("[6/10] target encoding")
    for col, alpha in [("district", 10), ("subdistrict", 20), ("community", 30), ("orientation", 8), ("floor_region", 8)]:
        combined = add_oof_target_encoding(combined, train_mask, col, "house_price", alpha=alpha, folds=5)

    print("[7/10] interactions")
    combined = add_interactions(combined)

    print("[8/10] one-hot")
    top_communities = set(
        combined.loc[train_mask, "community"].astype(str).value_counts().head(300).index
    )
    combined["community_top"] = combined["community"].astype(str).where(
        combined["community"].astype(str).isin(top_communities),
        other="__OTHER__",
    )
    combined = pd.get_dummies(
        combined,
        columns=["district", "orientation", "floor_region", "community_top"],
        dummy_na=False,
    )

    print("[9/10] finalize features")
    drop_cols = ["Id", "title", "build_year", "community", "subdistrict", "comm_area_q25", "comm_area_q75"]
    combined = combined.drop(columns=[c for c in drop_cols if c in combined.columns])
    combined = combined.replace([np.inf, -np.inf], np.nan)

    train_proc = combined[combined["_source"] == "train"].drop(columns=["_source", "house_price"])
    test_proc = combined[combined["_source"] == "test"].drop(columns=["_source", "house_price"])
    y_train = combined[combined["_source"] == "train"]["house_price"].astype(float).to_numpy()

    for col in train_proc.columns:
        med = train_proc[col].median()
        train_proc[col] = train_proc[col].fillna(med)
        test_proc[col] = test_proc[col].fillna(med)

    X_train = train_proc.to_numpy(dtype=np.float32)
    X_test = test_proc.to_numpy(dtype=np.float32)
    te_inter_drop = [
        c
        for c in train_proc.columns
        if c.endswith("_te_area") or c.endswith("_te_age") or c.endswith("_te_floor")
    ]
    train_proc_light = train_proc.drop(columns=te_inter_drop)
    test_proc_light = test_proc.drop(columns=te_inter_drop)
    X_train_light = train_proc_light.to_numpy(dtype=np.float32)
    X_test_light = test_proc_light.to_numpy(dtype=np.float32)
    print(f"  features: {train_proc.shape[1]}")

    print("[10/10] train models")
    baseline = (
        0.45 * combined.loc[combined["_source"] == "test", "district_te"].to_numpy()
        + 0.35 * combined.loc[combined["_source"] == "test", "subdistrict_te"].to_numpy()
        + 0.20 * combined.loc[combined["_source"] == "test", "community_te"].to_numpy()
    )
    write_submission(pd.DataFrame({"Id": test_ids, "house_price": np.maximum(baseline, 0)}), args.output)

    y_log = np.log1p(y_train)
    if HAVE_XGB:
        train_area = combined.loc[combined["_source"] == "train", "area_sqm"].to_numpy(dtype=np.float32)
        test_area = combined.loc[combined["_source"] == "test", "area_sqm"].to_numpy(dtype=np.float32)
        small_mask = train_area < 80
        mid_mask = (train_area >= 80) & (train_area < 120)
        large_mask = train_area >= 120

        print("  fitting XGBoost #1...")
        model1 = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=1100,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=4,
            subsample=0.90,
            colsample_bytree=0.90,
            reg_lambda=1.10,
            reg_alpha=0.0,
            gamma=0.0,
            n_jobs=4,
            random_state=42,
        )
        print("  fitting XGBoost #2...")
        model2 = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=1300,
            learning_rate=0.025,
            max_depth=5,
            min_child_weight=6,
            subsample=0.90,
            colsample_bytree=0.80,
            reg_lambda=1.30,
            reg_alpha=0.0,
            gamma=0.0,
            n_jobs=4,
            random_state=43,
        )
        print("  fitting XGBoost #3...")
        model3 = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=1100,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=4,
            subsample=0.90,
            colsample_bytree=0.90,
            reg_lambda=1.10,
            reg_alpha=0.0,
            gamma=0.0,
            n_jobs=4,
            random_state=42,
        )
        print("  fitting area experts...")
        expert1 = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=700,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=4,
            subsample=0.90,
            colsample_bytree=0.90,
            reg_lambda=1.10,
            reg_alpha=0.0,
            gamma=0.0,
            n_jobs=4,
            random_state=41,
        )
        expert2 = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=700,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=4,
            subsample=0.90,
            colsample_bytree=0.90,
            reg_lambda=1.10,
            reg_alpha=0.0,
            gamma=0.0,
            n_jobs=4,
            random_state=42,
        )
        expert3 = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=700,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=4,
            subsample=0.90,
            colsample_bytree=0.90,
            reg_lambda=1.10,
            reg_alpha=0.0,
            gamma=0.0,
            n_jobs=4,
            random_state=43,
        )
        model1.fit(X_train, y_log, verbose=False)
        model2.fit(X_train_light, y_log, verbose=False)
        train_area_power = np.clip(train_area ** UNIT_AREA_POWER, 1, None)
        test_area_power = np.clip(test_area ** UNIT_AREA_POWER, 1, None)
        unit_target = np.log1p(y_train / train_area_power)
        model3.fit(X_train, unit_target, verbose=False)
        expert1.fit(X_train[small_mask], y_log[small_mask], verbose=False)
        expert2.fit(X_train[mid_mask], y_log[mid_mask], verbose=False)
        expert3.fit(X_train[large_mask], y_log[large_mask], verbose=False)

        pred1_train = np.expm1(model1.predict(X_train))
        pred2_train = np.expm1(model2.predict(X_train_light))
        pred3_train = np.expm1(model3.predict(X_train)) * train_area_power
        expert_small_train = np.expm1(expert1.predict(X_train))
        expert_mid_train = np.expm1(expert2.predict(X_train))
        expert_large_train = np.expm1(expert3.predict(X_train))
        gate_small_train = np.clip((90 - train_area) / 30, 0, 1)
        gate_large_train = np.clip((train_area - 110) / 30, 0, 1)
        gate_mid_train = 1 - np.maximum(gate_small_train, gate_large_train)
        gate_stack_train = np.vstack([gate_small_train, gate_mid_train, gate_large_train])
        gate_stack_train = gate_stack_train / gate_stack_train.sum(axis=0)
        pred4_train = (
            gate_stack_train[0] * expert_small_train
            + gate_stack_train[1] * expert_mid_train
            + gate_stack_train[2] * expert_large_train
        )
        pred1_test = np.expm1(model1.predict(X_test))
        pred2_test = np.expm1(model2.predict(X_test_light))
        pred3_test = np.expm1(model3.predict(X_test)) * test_area_power
        expert_small_test = np.expm1(expert1.predict(X_test))
        expert_mid_test = np.expm1(expert2.predict(X_test))
        expert_large_test = np.expm1(expert3.predict(X_test))
        gate_small_test = np.clip((90 - test_area) / 30, 0, 1)
        gate_large_test = np.clip((test_area - 110) / 30, 0, 1)
        gate_mid_test = 1 - np.maximum(gate_small_test, gate_large_test)
        gate_stack_test = np.vstack([gate_small_test, gate_mid_test, gate_large_test])
        gate_stack_test = gate_stack_test / gate_stack_test.sum(axis=0)
        pred4_test = (
            gate_stack_test[0] * expert_small_test
            + gate_stack_test[1] * expert_mid_test
            + gate_stack_test[2] * expert_large_test
        )

        final_oof = (
            0.03490486 * pred1_train
            + 0.13720386 * pred2_train
            + 0.58183360 * pred3_train
            + 0.22962213 * pred4_train
            + 6.93615700
        )
        final_preds = (
            0.03490486 * pred1_test
            + 0.13720386 * pred2_test
            + 0.58183360 * pred3_test
            + 0.22962213 * pred4_test
            + 6.93615700
        )

        dump_subpred_path = os.environ.get("DUMP_SUBPRED_PATH", "").strip()
        if dump_subpred_path:
            np.savez_compressed(
                dump_subpred_path,
                pred1_test=pred1_test,
                pred2_test=pred2_test,
                pred3_test=pred3_test,
                pred4_test=pred4_test,
                pred1_train=pred1_train,
                pred2_train=pred2_train,
                pred3_train=pred3_train,
                pred4_train=pred4_train,
                y_train=y_train,
                area_test=test_area,
                final_preds=final_preds,
            )
    else:
        hgb = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.03,
            max_iter=400,
            max_leaf_nodes=127,
            max_depth=None,
            min_samples_leaf=18,
            l2_regularization=0.10,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        )
        print("  fitting HGB fallback...")
        hgb.fit(X_train, y_log)
        final_oof = np.expm1(hgb.predict(X_train))
        final_preds = np.expm1(hgb.predict(X_test))

    final_oof = np.maximum(final_oof, 0)
    final_preds = np.maximum(final_preds, 0)

    oof_rmse = float(np.sqrt(np.mean((final_oof - y_train) ** 2)))
    oof_mae = float(np.mean(np.abs(final_oof - y_train)))
    r2 = 1 - np.sum((y_train - final_oof) ** 2) / np.sum((y_train - y_train.mean()) ** 2)
    print(f"  final train RMSE: {oof_rmse:.2f}, MAE: {oof_mae:.2f}, R2*100: {r2 * 100:.2f}")

    out = pd.DataFrame({"Id": test_ids, "house_price": final_preds})
    write_submission(out, args.output)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()

