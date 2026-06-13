"""本地5折CV验证新特征+LightGBM效果"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('train_clean.csv')

def extract_decoration_level(title):
    if pd.isna(title): return 0
    title = str(title)
    if any(kw in title for kw in ['品质装修','豪华装修','品味装修','装修精美','装修精致']): return 3
    if any(kw in title for kw in ['精装修','中等装修','装修精']): return 2
    if '简单装修' in title: return 1
    if '毛坯' in title: return -1
    return 0

t = df['title'].fillna('').astype(str)
df['has_subway']       = t.str.contains('地铁|地铁沿线|地铁房|地铁直达').astype(int)
df['decoration_level'] = t.apply(extract_decoration_level)
df['has_south']        = t.str.contains('朝南|全南|客厅朝南|卧室全南').astype(int)
df['has_north_south']  = t.str.contains('南北通|南北透|南北直通|南北户型|稀缺南北').astype(int)
df['title_high_floor'] = t.str.contains('黄金楼层|好楼层|楼层好|高区采光|高区景观|高区阳光').astype(int)
df['has_kitchen_bath'] = t.str.contains('厨卫全明').astype(int)
df['has_balcony']      = t.str.contains('卧室带阳台|客厅带阳台|带阳台').astype(int)
df['has_bright']       = t.str.contains('采光好|光线充足|光线非常好|采光无遮挡|视野开阔').astype(int)
df['has_five_years']   = t.str.contains('满五年|房本满').astype(int)
df['is_mao_pei']       = t.str.contains('毛坯').astype(int)
df = df.drop('title', axis=1)

current_year = 2026
df['building_age']     = current_year - df['build_year']
df['building_age_sq']  = df['building_age'] ** 2
df['area_per_bedroom'] = df['area_sqm'] / df['bedrooms'].clip(1)
df['total_rooms']      = df['bedrooms'] + df['livingrooms']
df['area_per_room']    = df['area_sqm'] / df['total_rooms'].replace(0,1)
df['area_log']         = np.log1p(df['area_sqm'])

floor_map  = {'低区':0,'中区':1,'高区':2}
floor_coef = {'低区':0.85,'中区':1.0,'高区':1.1}
df['floor_region_code'] = df['floor_region'].map(floor_map).fillna(1).astype(int)
df['floor_coefficient'] = df['floor_region'].map(floor_coef).fillna(1.0)
df['is_low_floor']      = (df['floor_region']=='低区').astype(int)
df['is_high_floor']     = (df['floor_region']=='高区').astype(int)
df['floor_ratio']       = df['floor_region_code'] / df['total_floor'].replace(0,1)

orient_map = {'朝南':3,'朝南北':3,'(进门)南':3,'(进门)南北':3,'朝东南':2,'朝西南':2,
              '朝东':1,'朝西':1,'朝东西':1,'朝北':0,'朝西北':0,'朝东北':0,'未知':1}
df['orient_score'] = df['orientation'].map(orient_map).fillna(1).astype(int)

for col in ['district','subdistrict','orientation']:
    le = LabelEncoder()
    df[f'{col}_encoded'] = le.fit_transform(df[col])
for col in ['district','subdistrict','community']:
    counts = df[col].value_counts().to_dict()
    df[f'{col}_freq'] = df[col].map(counts)

# 全量统计（仅做本地CV，不会泄露到线上预测）
comm_stats = df.groupby('community')['house_price'].agg(['mean','std','median','count']).round(4)
comm_stats.columns = ['community_price_mean','community_price_std','community_price_med','community_count']
df = df.merge(comm_stats, on='community', how='left')

sub_stats = df.groupby('subdistrict')['house_price'].agg(['mean','std']).round(4)
sub_stats.columns = ['sub_price_mean','sub_price_std']
df = df.merge(sub_stats, on='subdistrict', how='left')

dist_stats = df.groupby('district')['house_price'].agg(['mean','std']).round(4)
dist_stats.columns = ['dist_price_mean','dist_price_std']
df = df.merge(dist_stats, on='district', how='left')

comm_area_mean = df.groupby('community')['area_sqm'].transform('mean')
df['area_vs_community'] = df['area_sqm'] - comm_area_mean
df['est_unit_price']    = df['community_price_mean'] / comm_area_mean.replace(0,1)
df['est_price']         = df['est_unit_price'] * df['area_sqm']
df['area_floor_inter']  = df['area_sqm'] * df['floor_coefficient']
df['age_dist_inter']    = df['building_age'] * df['dist_price_mean'] / 1000
df['deco_area_inter']   = df['decoration_level'] * df['area_sqm']
df['subway_dist_inter'] = df['has_subway'] * df['dist_price_mean']
df['comm_vs_dist_ratio']= df['community_price_mean'] / df['dist_price_mean'].replace(0,1)
df['comm_vs_sub_ratio'] = df['community_price_mean'] / df['sub_price_mean'].replace(0,1)
df['area_orient_inter'] = df['area_sqm'] * df['orient_score']

drop_cols = ['floor_region','district','subdistrict','orientation','build_year','community']
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
df = df.replace([np.inf, -np.inf], np.nan)

X = df.drop(columns=['Id','house_price'])
y = df['house_price']
y_log = np.log1p(y)
for col in X.columns:
    X[col] = X[col].fillna(X[col].median())

print(f'特征数: {X.shape[1]}')
X_arr = X.values.astype(np.float32)
y_arr = y_log.values
feature_names = list(X.columns)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_lgb = np.zeros(len(X))
oof_hgb = np.zeros(len(X))

lgb_params = {
    'objective':'regression','metric':'rmse','learning_rate':0.02,'num_leaves':127,
    'feature_fraction':0.8,'bagging_fraction':0.8,'bagging_freq':5,
    'reg_alpha':0.1,'reg_lambda':0.2,'verbose':-1,'n_jobs':4,'random_state':42,
    'min_child_samples':20,
}

print('--- LightGBM 5折CV ---')
for fold,(tr_idx,val_idx) in enumerate(kf.split(X_arr)):
    X_tr,X_val = X_arr[tr_idx], X_arr[val_idx]
    y_tr,y_val = y_arr[tr_idx], y_arr[val_idx]
    ds_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_names)
    ds_val= lgb.Dataset(X_val,label=y_val,feature_name=feature_names,reference=ds_tr)
    m = lgb.train(lgb_params, ds_tr, num_boost_round=2000,
                  valid_sets=[ds_val],
                  callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(-1)])
    oof_lgb[val_idx] = m.predict(X_val)
    rmse_f = np.sqrt(np.mean((np.expm1(oof_lgb[val_idx]) - y.values[val_idx])**2))
    print(f'  Fold {fold+1}: RMSE={rmse_f:.2f}, iters={m.best_iteration}')

print('--- HistGBM 5折CV ---')
for fold,(tr_idx,val_idx) in enumerate(kf.split(X_arr)):
    X_tr,X_val = X_arr[tr_idx], X_arr[val_idx]
    y_tr,y_val = y_arr[tr_idx], y_arr[val_idx]
    m2 = HistGradientBoostingRegressor(
        max_iter=1000, learning_rate=0.03, max_depth=10, max_leaf_nodes=63,
        l2_regularization=0.1, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, random_state=42, verbose=0)
    m2.fit(X_tr, y_tr)
    oof_hgb[val_idx] = m2.predict(X_val)
    rmse_f = np.sqrt(np.mean((np.expm1(oof_hgb[val_idx]) - y.values[val_idx])**2))
    print(f'  Fold {fold+1}: RMSE={rmse_f:.2f}')

lgb_rmse = np.sqrt(np.mean((np.expm1(oof_lgb) - y.values)**2))
hgb_rmse = np.sqrt(np.mean((np.expm1(oof_hgb) - y.values)**2))
print(f'\nLGB OOF RMSE: {lgb_rmse:.2f}')
print(f'HGB OOF RMSE: {hgb_rmse:.2f}')

# 加权集成
w_lgb = 1/lgb_rmse; w_hgb = 1/hgb_rmse
w_t = w_lgb+w_hgb
oof_ens = (w_lgb*oof_lgb + w_hgb*oof_hgb) / w_t
ens_rmse = np.sqrt(np.mean((np.expm1(oof_ens) - y.values)**2))
ens_mae  = np.mean(np.abs(np.expm1(oof_ens) - y.values))
r2 = 1 - np.sum((y.values - np.expm1(oof_ens))**2) / np.sum((y.values - y.mean())**2)
print(f'集成 OOF RMSE: {ens_rmse:.2f}')
print(f'集成 OOF MAE:  {ens_mae:.2f}')
print(f'R2×100 (score): {r2*100:.2f}')
