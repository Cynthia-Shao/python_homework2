#!/usr/bin/env python3
"""
房价预测 - CodaLab 竞赛提交脚本

用法: python3 predict.py --train train.csv --test test.csv --output predictions.csv

流程:
  1. 数据清洗 (缺失值处理)
  2. 特征工程 (文本特征提取 + 数值衍生 + 类别编码 + 小区统计 + 交叉特征)
  3. 模型训练 (HistGradientBoostingRegressor)
  4. 预测并输出结果
"""

import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

# ============================================================
# 辅助函数
# ============================================================

def extract_decoration_level(title):
    """从 title 提取装修等级: 0=未知, 1=简单, 2=精装/中等, 3=豪华/品质"""
    if pd.isna(title):
        return 0
    title = str(title)
    if any(kw in title for kw in ['品质装修', '豪华装修', '品味装修']):
        return 3
    if any(kw in title for kw in ['精装修', '中等装修']):
        return 2
    if '简单装修' in title:
        return 1
    return 0


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='房价预测')
    parser.add_argument('--train', required=True, help='训练数据路径')
    parser.add_argument('--test',  required=True, help='测试数据路径')
    parser.add_argument('--output', required=True, help='预测结果输出路径')
    args = parser.parse_args()

    # --------------------------------------------------------
    # Step 1: 读取数据
    # --------------------------------------------------------
    print('[1/7] 读取数据...')
    train = pd.read_csv(args.train)
    test  = pd.read_csv(args.test)

    # 保存测试集 Id（最终输出用）
    test_ids = test['Id'].copy()

    # 保存训练目标
    y_train = train['house_price'].copy()
    global_price_mean = y_train.mean()

    # 标记来源，方便后续分离
    train['_source'] = 'train'
    test['_source']  = 'test'
    combined = pd.concat([train, test], ignore_index=True)
    print(f'  训练集: {train.shape[0]} 条, 测试集: {test.shape[0]} 条')

    # --------------------------------------------------------
    # Step 2: 数据清洗 - 缺失值处理
    # --------------------------------------------------------
    print('[2/7] 数据清洗...')
    combined['title']        = combined['title'].fillna('未知')
    combined['floor_region'] = combined['floor_region'].fillna(
        combined['floor_region'].mode()[0]
    )
    combined['orientation']  = combined['orientation'].fillna('未知')
    combined['build_year']   = combined['build_year'].fillna(
        combined['build_year'].median()
    ).astype(int)
    combined['total_floor']  = combined['total_floor'].fillna(
        combined['total_floor'].median()
    )
    print('  缺失值处理完成')

    # --------------------------------------------------------
    # Step 3: 特征工程 - 文本特征（title）
    # --------------------------------------------------------
    print('[3/7] 特征工程...')

    # 地铁
    combined['has_subway'] = combined['title'].str.contains(
        '地铁|地铁沿线|地铁房', na=False
    ).astype(int)

    # 装修等级
    combined['decoration_level'] = combined['title'].apply(extract_decoration_level)

    # 户型关键词
    keywords = ['南北通', '房型正气', '厨卫全明', '全明', '采光好', '拎包入住', '满五年']
    for kw in keywords:
        combined[f'has_{kw}'] = combined['title'].str.contains(kw, na=False).astype(int)

    # 朝向
    combined['has_south'] = combined['title'].str.contains(
        '朝南|全南', na=False
    ).astype(int)

    key_count = len(keywords) + 3
    print(f'  从 title 提取 {key_count} 个文本特征')

    # 删除原始 title
    combined = combined.drop('title', axis=1)

    # --------------------------------------------------------
    # Step 4: 特征工程 - 数值衍生特征
    # --------------------------------------------------------
    current_year = 2026
    combined['building_age'] = current_year - combined['build_year']

    # 面积相关
    combined['area_per_bedroom'] = combined['area_sqm'] / (combined['bedrooms'] + 1)
    combined['total_rooms']      = combined['bedrooms'] + combined['livingrooms']
    combined['area_per_room']    = combined['area_sqm'] / combined['total_rooms'].replace(0, 1)

    # 楼层
    floor_map = {'低区': 0, '中区': 1, '高区': 2}
    combined['floor_region_code'] = combined['floor_region'].map(floor_map).fillna(1).astype(int)
    combined['is_low_floor']      = (combined['floor_region'] == '低区').astype(int)
    combined['is_high_floor']     = (combined['floor_region'] == '高区').astype(int)

    floor_coef_map = {'低区': 0.8, '中区': 1.0, '高区': 1.1}
    combined['floor_coefficient'] = combined['floor_region'].map(floor_coef_map).fillna(1.0)

    # 楼龄分组（用于后续分析，但最后会删除）
    combined['age_group'] = pd.cut(
        combined['building_age'], bins=[0, 5, 15, 50],
        labels=['new', 'medium', 'old']
    )
    print('  创建 7 个数值衍生特征')

    # --------------------------------------------------------
    # Step 5: 特征工程 - 类别编码
    # --------------------------------------------------------
    le_district     = LabelEncoder()
    le_subdistrict  = LabelEncoder()
    le_orientation  = LabelEncoder()

    combined['district_encoded']     = le_district.fit_transform(combined['district'])
    combined['subdistrict_encoded']  = le_subdistrict.fit_transform(combined['subdistrict'])
    combined['orientation_encoded']  = le_orientation.fit_transform(combined['orientation'])

    # 频次编码
    district_counts    = combined['district'].value_counts().to_dict()
    subdistrict_counts = combined['subdistrict'].value_counts().to_dict()
    combined['district_freq']    = combined['district'].map(district_counts)
    combined['subdistrict_freq'] = combined['subdistrict'].map(subdistrict_counts)

    print('  类别编码完成')

    # --------------------------------------------------------
    # Step 6: 特征工程 - 小区统计特征（仅从训练集计算，避免数据泄露）
    # --------------------------------------------------------
    train_mask = combined['_source'] == 'train'

    # 按小区统计训练集
    community_stats = combined[train_mask].groupby('community').agg(
        house_price   = ('house_price', 'mean'),
        price_std     = ('house_price', 'std'),
        count         = ('house_price', 'count'),
        area_mean     = ('area_sqm', 'mean'),
        age_mean      = ('building_age', 'mean'),
    ).round(2)

    community_stats.columns = [
        'community_price_mean', 'community_price_std',
        'community_count', 'community_area_mean', 'community_age_mean'
    ]

    combined = combined.merge(community_stats, left_on='community', right_index=True, how='left')

    # 填充缺失（测试集中未出现过的小区用全局均值）
    combined['community_price_mean'] = combined['community_price_mean'].fillna(global_price_mean)
    combined['community_price_std']   = combined['community_price_std'].fillna(0)
    combined['community_count']      = combined['community_count'].fillna(1)
    combined['community_area_mean']  = combined['community_area_mean'].fillna(combined['area_sqm'])
    combined['community_age_mean']   = combined['community_age_mean'].fillna(combined['building_age'])

    combined = combined.drop('community', axis=1)
    print('  小区统计特征完成')

    # --------------------------------------------------------
    # Step 7: 特征工程 - 交叉特征
    # --------------------------------------------------------
    # 区域均价（仅训练集计算）
    dist_sub_price = combined[train_mask].groupby(
        ['district_encoded', 'subdistrict_encoded']
    )['house_price'].mean().to_dict()

    combined['dist_sub_avg_price'] = combined.apply(
        lambda row: dist_sub_price.get(
            (row['district_encoded'], row['subdistrict_encoded']), global_price_mean
        ), axis=1
    )

    combined['age_district_interaction'] = combined['building_age'] * combined['district_encoded']
    combined['area_floor_interaction']   = combined['area_sqm'] * combined['floor_coefficient']
    print('  交叉特征完成')

    # --------------------------------------------------------
    # Step 8: 清理 - 删除不需要的列
    # --------------------------------------------------------
    drop_cols = ['floor_region', 'district', 'subdistrict', 'orientation',
                 'build_year', 'age_group']
    combined = combined.drop(columns=[col for col in drop_cols if col in combined.columns])

    # 处理无穷值 / NaN
    combined = combined.replace([np.inf, -np.inf], np.nan)

    # --------------------------------------------------------
    # Step 9: 分离训练集和测试集
    # --------------------------------------------------------
    train_processed = combined[combined['_source'] == 'train'].drop(
        columns=['_source', 'house_price']
    )
    test_processed  = combined[combined['_source'] == 'test'].drop(
        columns=['_source', 'house_price']
    )

    # 用训练集中位数填充测试集中的 NaN
    for col in train_processed.columns:
        col_median = train_processed[col].median()
        train_processed[col] = train_processed[col].fillna(col_median)
        test_processed[col]  = test_processed[col].fillna(col_median)

    print(f'  ⚠ 由于不包含 price_deviation_from_community（预测时无法计算），'
          f'特征数: {train_processed.shape[1]}')
    print(f'  训练集: {train_processed.shape}, 测试集: {test_processed.shape}')

    # --------------------------------------------------------
    # Step 10: 对数变换（缓解长尾分布，改善高价房预测）
    # --------------------------------------------------------
    print('[4/7] 对数变换 & 模型训练...')
    y_log = np.log1p(y_train)
    print(f'  原始房价范围: [{y_train.min():.0f}, {y_train.max():.0f}]')
    print(f'  对数变换后范围: [{y_log.min():.4f}, {y_log.max():.4f}]')

    # --------------------------------------------------------
    # Step 11: 模型训练（对数空间 + early_stopping 防过拟合）
    # --------------------------------------------------------
    model = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.03,
        max_depth=12,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=0
    )
    model.fit(train_processed, y_log)
    print(f'  训练完成, 实际迭代次数: {model.n_iter_}')

    # --------------------------------------------------------
    # Step 12: 预测（还原到原始房价空间）
    # --------------------------------------------------------
    print('[5/7] 预测...')
    predictions_log = model.predict(test_processed)
    predictions = np.expm1(predictions_log)

    # 确保预测值非负
    predictions = np.maximum(predictions, 0)

    # --------------------------------------------------------
    # Step 13: 输出
    # --------------------------------------------------------
    print('[6/7] 输出结果...')
    output = pd.DataFrame({
        'Id':         test_ids,
        'house_price': predictions
    })
    output.to_csv(args.output, index=False)
    print(f'  结果已保存至: {args.output}')
    print(f'  共 {len(output)} 条预测')
    print('[7/7] 完成!')


if __name__ == '__main__':
    main()
