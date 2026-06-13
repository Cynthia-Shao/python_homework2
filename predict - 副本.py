#!/usr/bin/env python3
"""
Pure sklearn house price predictor.

Goals:
1. Run on the platform without lightgbm / GPU.
2. Keep strong tabular feature engineering.
3. Use a small ensemble to keep RMSE competitive.
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

CURRENT_YEAR = 2026


def extract_decoration_level(title):
    if pd.isna(title):
        return 0
    title = str(title)
    if any(kw in title for kw in ["品质装修", "豪华装修", "品味装修", "装修精美", "装修精致", "豪装"]):
        return 3
    if any(kw in title for kw in ["精装修", "中等装修", "装修精", "精装"]):
        return 2
    if "简单装修" in title:
        return 1
    if "毛坯" in title:
        return -1
    return 0


def add_title_features(df):
    t = df["title"].fillna("").astype(str)

    df["has_subway"] = t.str.contains("地铁|地铁沿线|地铁房|地铁直达", na=False).astype(int)
    df["decoration_level"] = t.apply(extract_decoration_level)
    df["is_mao_pei"] = t.str.contains("毛坯", na=False).astype(int)
    df["has_south"] = t.str.contains("朝南|全南|客厅朝南|卧室全南", na=False).astype(int)
    df["has_north_south"] = t.str.contains("南北通|南北透|南北直通|南北户型|稀缺南北", na=False).astype(int)
    df["has_full_south"] = t.str.contains("全南|卧室全南", na=False).astype(int)
    df["title_high_floor"] = t.str.contains("黄金楼层|好楼层|楼层好|高区采光|高区景观|高区阳光", na=False).astype(int)
    df["title_low_floor"] = t.str.contains("低楼层|低区出入", na=False).astype(int)
    df["has_kitchen_bath"] = t.str.contains("厨卫全明", na=False).astype(int)
    df["has_balcony"] = t.str.contains("卧室带阳台|客厅带阳台|带阳台", na=False).astype(int)
    df["has_bright"] = t.str.contains("采光好|光线充足|光线非常好|采光无遮挡|视野开阔|视野很好", na=False).astype(int)
    df["has_move_in"] = t.str.contains("拎包入住", na=False).astype(int)
    df["has_five_years"] = t.str.contains("满五年|房本满", na=False).astype(int)
    df["has_bay_window"] = t.str.contains("带飘窗", na=False).astype(int)
    df["has_bedroom_bath"] = t.str.contains("卧室带卫", na=False).astype(int)
    df["has_traffic_conv"] = t.str.contains("交通方便|交通便利|出行方便", na=False).astype(int)
    df["has_house_shape"] = t.str.contains("房型正气", na=False).astype(int)
    df["has_view"] = t.str.contains("高区景观房|景观房", na=False).astype(int)
    df["title_len"] = t.str.len().astype(float)
    df["title_comma_cnt"] = t.str.count("，|,").astype(float)
    feature_cols = [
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
    df["title_kw_count"] = df[feature_cols].sum(axis=1)
    return df


def add_numeric_features(df):
    df["building_age"] = (CURRENT_YEAR - df["build_year"]).clip(lower=0)
    df["building_age_sq"] = df["building_age"] ** 2
    df["building_age_log"] = np.log1p(df["building_age"])
    df["area_per_bedroom"] = df["area_sqm"] / df["bedrooms"].clip(lower=1)
    df["total_rooms"] = df["bedrooms"] + df["livingrooms"]
    df["area_per_room"] = df["area_sqm"] / df["total_rooms"].clip(lower=1)
    df["area_sq"] = df["area_sqm"] ** 2
    df["area_log"] = np.log1p(df["area_sqm"])
    df["area_per_floor"] = df["area_sqm"] / df["total_floor"].clip(lower=1)
    df["bed_living_ratio"] = df["bedrooms"] / df["livingrooms"].clip(lower=1)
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


def add_category_counts(df):
    for col in ["district", "subdistrict", "community", "floor_region", "orientation"]:
        counts = df[col].value_counts()
        df[f"{col}_freq"] = df[col].map(counts).astype(float)
    return df


def add_oof_target_encoding(combined, train_mask, col, target_col, alpha=20, folds=5):
    train_idx = combined.index[train_mask.to_numpy()]
    test_idx = combined.index[(~train_mask).to_numpy()]
    train_values = combined.loc[train_idx, col].astype(str).reset_index(drop=True)
    target = combined.loc[train_idx, target_col].astype(float).reset_index(drop=True)
    test_values = combined.loc[test_idx, col].astype(str).reset_index(drop=True)

    oof = np.zeros(len(train_values), dtype=np.float32)
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)

    for tr_idx, val_idx in kf.split(train_values):
        tr_s = train_values.iloc[tr_idx]
        tr_y = target.iloc[tr_idx]
        global_mean = float(tr_y.mean())
        stats = pd.DataFrame({"key": tr_s, "y": tr_y}).groupby("key")["y"].agg(["mean", "count"])
        smooth = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)
        oof[val_idx] = train_values.iloc[val_idx].map(smooth).fillna(global_mean).to_numpy()

    global_mean = float(target.mean())
    stats = pd.DataFrame({"key": train_values, "y": target}).groupby("key")["y"].agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)
    test_te = test_values.map(smooth).fillna(global_mean).to_numpy()

    combined[f"{col}_te"] = np.nan
    combined.loc[train_idx, f"{col}_te"] = oof.astype(float)
    combined.loc[test_idx, f"{col}_te"] = test_te.astype(float)
    return combined


def add_group_stats(combined, train_mask):
    train_df = combined.loc[train_mask].copy()
    global_price_mean = float(train_df["house_price"].mean())

    comm_stats = train_df.groupby("community").agg(
        comm_price_mean=("house_price", "mean"),
        comm_price_std=("house_price", "std"),
        comm_price_med=("house_price", "median"),
        comm_count=("house_price", "count"),
        comm_area_mean=("area_sqm", "mean"),
        comm_area_std=("area_sqm", "std"),
        comm_age_mean=("building_age", "mean"),
        comm_bedrooms_mean=("bedrooms", "mean"),
        comm_total_floor_mean=("total_floor", "mean"),
    ).round(4)
    comm_stats["comm_unit_price"] = (
        train_df.groupby("community")["house_price"].sum() / train_df.groupby("community")["area_sqm"].sum()
    ).round(4)
    combined = combined.merge(comm_stats, on="community", how="left")

    combined["comm_price_mean"] = combined["comm_price_mean"].fillna(global_price_mean)
    combined["comm_price_std"] = combined["comm_price_std"].fillna(combined["comm_price_std"].median())
    combined["comm_price_med"] = combined["comm_price_med"].fillna(global_price_mean)
    combined["comm_count"] = combined["comm_count"].fillna(1).astype(int)
    combined["comm_area_mean"] = combined["comm_area_mean"].fillna(combined["area_sqm"])
    combined["comm_area_std"] = combined["comm_area_std"].fillna(0)
    combined["comm_age_mean"] = combined["comm_age_mean"].fillna(combined["building_age"])
    combined["comm_bedrooms_mean"] = combined["comm_bedrooms_mean"].fillna(combined["bedrooms"])
    combined["comm_total_floor_mean"] = combined["comm_total_floor_mean"].fillna(combined["total_floor"])
    combined["comm_unit_price"] = combined["comm_unit_price"].fillna(global_price_mean / combined["area_sqm"])

    combined["area_vs_comm"] = combined["area_sqm"] - combined["comm_area_mean"]
    combined["area_vs_comm_ratio"] = combined["area_sqm"] / combined["comm_area_mean"].replace(0, 1)
    combined["age_vs_comm"] = combined["building_age"] - combined["comm_age_mean"]
    combined["bedrooms_vs_comm"] = combined["bedrooms"] - combined["comm_bedrooms_mean"]
    combined["floor_vs_comm"] = combined["total_floor"] - combined["comm_total_floor_mean"]

    comm_area_q25 = train_df.groupby("community")["area_sqm"].quantile(0.25)
    comm_area_q75 = train_df.groupby("community")["area_sqm"].quantile(0.75)
    combined["comm_area_q25"] = combined["community"].map(comm_area_q25).fillna(combined["area_sqm"] * 0.8)
    combined["comm_area_q75"] = combined["community"].map(comm_area_q75).fillna(combined["area_sqm"] * 1.2)
    combined["area_rank_in_comm"] = (
        (combined["area_sqm"] - combined["comm_area_q25"])
        / (combined["comm_area_q75"] - combined["comm_area_q25"] + 1)
    ).clip(-2, 3)

    sub_stats = train_df.groupby("subdistrict").agg(
        sub_price_mean=("house_price", "mean"),
        sub_price_std=("house_price", "std"),
        sub_count=("house_price", "count"),
    ).round(4)
    combined = combined.merge(sub_stats, on="subdistrict", how="left")
    combined["sub_price_mean"] = combined["sub_price_mean"].fillna(global_price_mean)
    combined["sub_price_std"] = combined["sub_price_std"].fillna(combined["sub_price_std"].median())
    combined["sub_count"] = combined["sub_count"].fillna(1).astype(int)

    dist_stats = train_df.groupby("district").agg(
        dist_price_mean=("house_price", "mean"),
        dist_price_std=("house_price", "std"),
        dist_count=("house_price", "count"),
    ).round(4)
    combined = combined.merge(dist_stats, on="district", how="left")
    combined["dist_price_mean"] = combined["dist_price_mean"].fillna(global_price_mean)
    combined["dist_price_std"] = combined["dist_price_std"].fillna(combined["dist_price_std"].median())
    combined["dist_count"] = combined["dist_count"].fillna(1).astype(int)

    dist_unit_map = (
        train_df.groupby("district")["house_price"].sum() / train_df.groupby("district")["area_sqm"].sum()
    ).to_dict()
    combined["dist_unit_price"] = combined["district"].map(dist_unit_map).fillna(global_price_mean / combined["area_sqm"].mean())

    return combined


def add_interactions(combined):
    combined["est_price_by_comm"] = combined["comm_unit_price"] * combined["area_sqm"]
    combined["area_floor_inter"] = combined["area_sqm"] * combined["floor_coefficient"]
    combined["age_dist_inter"] = combined["building_age"] * combined["dist_price_mean"] / 1000
    combined["deco_area_inter"] = combined["decoration_level"] * combined["area_sqm"]
    combined["subway_dist_inter"] = combined["has_subway"] * combined["dist_price_mean"]
    combined["comm_vs_dist"] = combined["comm_price_mean"] / combined["dist_price_mean"].replace(0, 1)
    combined["comm_vs_sub"] = combined["comm_price_mean"] / combined["sub_price_mean"].replace(0, 1)
    combined["area_orient"] = combined["area_sqm"] * combined["orient_score"]
    combined["area_comm_price"] = combined["area_sqm"] * combined["comm_price_mean"] / 100
    combined["unit_price_area"] = combined["comm_unit_price"] * combined["area_sqm"]
    combined["dist_unit_price_area"] = combined["dist_unit_price"] * combined["area_sqm"]
    combined["age_area_inter"] = combined["building_age"] * combined["area_sqm"] / 100
    combined["orient_floor"] = combined["orient_score"] * combined["floor_ratio"]
    combined["deco_orient"] = combined["decoration_level"] * combined["orient_score"]
    combined["comm_count_log"] = np.log1p(combined["comm_count"])
    return combined


def fit_oof_hgb(name, params, X, y_log, X_test, splits):
    print(f"  [{name}] training...")
    oof = np.zeros(len(X), dtype=np.float32)
    preds = np.zeros(len(X_test), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(splits, 1):
        model = HistGradientBoostingRegressor(**params)
        model.fit(X[tr_idx], y_log[tr_idx])
        oof[val_idx] = model.predict(X[val_idx])
        preds += model.predict(X_test) / len(splits)
        print(f"    fold {fold}/{len(splits)} done")

    rmse = float(np.sqrt(np.mean((np.expm1(oof) - np.expm1(y_log)) ** 2)))
    mae = float(np.mean(np.abs(np.expm1(oof) - np.expm1(y_log))))
    print(f"  {name} OOF RMSE: {rmse:.2f}, MAE: {mae:.2f}")
    return oof, preds, rmse


def fit_oof_extra(name, params, X, y_log, X_test, splits):
    print(f"  [{name}] training...")
    oof = np.zeros(len(X), dtype=np.float32)
    preds = np.zeros(len(X_test), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(splits, 1):
        model = ExtraTreesRegressor(**params)
        model.fit(X[tr_idx], y_log[tr_idx])
        oof[val_idx] = model.predict(X[val_idx])
        preds += model.predict(X_test) / len(splits)
        print(f"    fold {fold}/{len(splits)} done")

    rmse = float(np.sqrt(np.mean((np.expm1(oof) - np.expm1(y_log)) ** 2)))
    mae = float(np.mean(np.abs(np.expm1(oof) - np.expm1(y_log))))
    print(f"  {name} OOF RMSE: {rmse:.2f}, MAE: {mae:.2f}")
    return oof, preds, rmse


def main():
    parser = argparse.ArgumentParser(description="House price prediction")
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
    combined["title"] = combined["title"].fillna("unknown")
    combined["floor_region"] = combined["floor_region"].fillna(combined["floor_region"].mode(dropna=True)[0])
    combined["orientation"] = combined["orientation"].fillna("unknown")
    combined["build_year"] = combined["build_year"].fillna(combined["build_year"].median()).astype(int)
    combined["total_floor"] = combined["total_floor"].fillna(combined["total_floor"].median())

    print("[3/10] text features")
    combined = add_title_features(combined)

    print("[4/10] numeric features")
    combined = add_numeric_features(combined)
    combined = add_category_counts(combined)

    print("[5/10] encoding")
    train_mask = combined["_source"] == "train"
    for col in ["district", "subdistrict", "community"]:
        combined = add_oof_target_encoding(combined, train_mask, col, "house_price", alpha={"district": 10, "subdistrict": 20, "community": 30}[col], folds=5)

    for col in ["district", "subdistrict", "orientation", "floor_region"]:
        combined[f"{col}_encoded"] = LabelEncoder().fit_transform(combined[col].astype(str))

    print("[6/10] group stats")
    combined = add_group_stats(combined, train_mask)

    print("[7/10] interactions")
    combined = add_interactions(combined)

    print("[8/10] one-hot small categories")
    combined = pd.get_dummies(
        combined,
        columns=["district", "subdistrict", "orientation", "floor_region"],
        dummy_na=False,
    )

    print("[9/10] finalize features")
    drop_cols = [
        "Id",
        "title",
        "build_year",
        "community",
        "comm_area_q25",
        "comm_area_q75",
    ]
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
    print(f"  features: {train_proc.shape[1]}")

    print("[10/10] train models")
    y_log = np.log1p(y_train)
    bins = pd.qcut(y_log, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X_train, bins))

    hgb1_oof, hgb1_preds, hgb1_rmse = fit_oof_hgb(
        "HGB-deep",
        {
            "loss": "squared_error",
            "learning_rate": 0.025,
            "max_iter": 1800,
            "max_leaf_nodes": 255,
            "max_depth": None,
            "min_samples_leaf": 20,
            "l2_regularization": 0.10,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 80,
            "random_state": 42,
        },
        X_train,
        y_log,
        X_test,
        splits,
    )

    hgb2_oof, hgb2_preds, hgb2_rmse = fit_oof_hgb(
        "HGB-mid",
        {
            "loss": "squared_error",
            "learning_rate": 0.035,
            "max_iter": 1500,
            "max_leaf_nodes": 127,
            "max_depth": None,
            "min_samples_leaf": 25,
            "l2_regularization": 0.20,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 80,
            "random_state": 43,
        },
        X_train,
        y_log,
        X_test,
        splits,
    )

    hgb3_oof, hgb3_preds, hgb3_rmse = fit_oof_hgb(
        "HGB-shallow",
        {
            "loss": "squared_error",
            "learning_rate": 0.05,
            "max_iter": 1200,
            "max_leaf_nodes": 63,
            "max_depth": 8,
            "min_samples_leaf": 30,
            "l2_regularization": 0.30,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 80,
            "random_state": 44,
        },
        X_train,
        y_log,
        X_test,
        splits,
    )

    et_oof, et_preds, et_rmse = fit_oof_extra(
        "ExtraTrees",
        {
            "n_estimators": 120,
            "max_depth": None,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": 0.45,
            "bootstrap": True,
            "max_samples": 0.85,
            "random_state": 45,
            "n_jobs": 1,
        },
        X_train,
        y_log,
        X_test,
        splits,
    )

    base_oof = np.column_stack(
        [np.expm1(hgb1_oof), np.expm1(hgb2_oof), np.expm1(hgb3_oof), np.expm1(et_oof)]
    )
    base_test = np.column_stack(
        [np.expm1(hgb1_preds), np.expm1(hgb2_preds), np.expm1(hgb3_preds), np.expm1(et_preds)]
    )

    blender = Ridge(alpha=2.0)
    blender.fit(base_oof, y_train)
    final_oof = np.maximum(blender.predict(base_oof), 0)
    final_preds = np.maximum(blender.predict(base_test), 0)

    oof_rmse = float(np.sqrt(np.mean((final_oof - y_train) ** 2)))
    oof_mae = float(np.mean(np.abs(final_oof - y_train)))
    r2 = 1 - np.sum((y_train - final_oof) ** 2) / np.sum((y_train - y_train.mean()) ** 2)
    print(
        f"  blend weights: [{blender.coef_[0]:.3f}, {blender.coef_[1]:.3f}, "
        f"{blender.coef_[2]:.3f}, {blender.coef_[3]:.3f}], intercept={blender.intercept_:.3f}"
    )
    print(f"  final OOF RMSE: {oof_rmse:.2f}, MAE: {oof_mae:.2f}, R2*100: {r2 * 100:.2f}")
    print(f"  single RMSE: HGB1={hgb1_rmse:.2f}, HGB2={hgb2_rmse:.2f}, HGB3={hgb3_rmse:.2f}, ET={et_rmse:.2f}")

    out = pd.DataFrame({"Id": test_ids, "house_price": final_preds})
    out.to_csv(args.output, index=False)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
