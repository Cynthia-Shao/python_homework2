"""
超参数搜索 - 用于本地 notebook 调优
运行后将输出最优参数，填入 predict.py 即可
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, make_scorer
import warnings
warnings.filterwarnings('ignore')

# 读取特征工程后的数据
df = pd.read_csv('feature_engineered_data.csv')
X = df.drop(columns=['Id', 'house_price'])
y = df['house_price']

# 对数变换
y_log = np.log1p(y)

# 定义参数搜索空间
param_distributions = {
    'learning_rate': [0.01, 0.02, 0.03, 0.05, 0.08],
    'max_depth': [8, 10, 12, 15, 20, None],
    'max_leaf_nodes': [15, 31, 63, 127, None],
    'l2_regularization': [0.0, 0.01, 0.1, 0.5, 1.0],
    'max_iter': [300, 500, 800],
    'min_samples_leaf': [10, 20, 50]
}

# 使用负RMSE作为评分（scikit-learn默认越大越好，所以用负值）
def neg_rmse(y_true, y_pred):
    return -np.sqrt(mean_squared_error(np.expm1(y_true), np.expm1(y_pred)))

# 或者用R2（更稳定）
model = HistGradientBoostingRegressor(
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
    verbose=0
)

print("开始随机搜索（约5-10分钟）...")
random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_distributions,
    n_iter=30,  # 尝试30组随机组合
    cv=5,       # 5折交叉验证
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

random_search.fit(X, y_log)

print("\n" + "="*50)
print("【最优参数组合】")
print("="*50)
for k, v in random_search.best_params_.items():
    print(f"  {k}: {v}")

print(f"\n最佳CV得分 (负MSE): {random_search.best_score_:.4f}")

# 评估最优模型
best_model = random_search.best_estimator_
cv_rmse = np.sqrt(-random_search.best_score_)
print(f"估算RMSE: {cv_rmse:.4f}")

# 计算R2
cv_r2 = cross_val_score(best_model, X, y_log, cv=5, scoring='r2').mean()
print(f"R2: {cv_r2:.4f}")

print("\n" + "="*50)
print("【把这些参数填入 predict.py 的模型初始化部分】")
print("="*50)
print("model = HistGradientBoostingRegressor(")
for k, v in sorted(random_search.best_params_.items()):
    print(f"    {k}={repr(v)},")
print("    early_stopping=True,")
print("    validation_fraction=0.1,")
print("    n_iter_no_change=20,")
print("    random_state=42,")
print("    verbose=0")
print(")")
