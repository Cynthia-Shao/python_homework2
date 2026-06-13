# MEMORY.md - 长期记忆

## 项目概况
- **房价预测竞赛**：CodaLab 平台提交，用法 `python3 predict.py --train train.csv --test test.csv --output predictions.csv`
- 可用库：numpy, pandas, scikit-learn, lightgbm（requirements.txt 仅列前三个但 lightgbm 平台可用）
- 训练数据：60,000条，13个原始特征（Id, district, subdistrict, community, title, bedrooms, livingrooms, area_sqm, floor_region, total_floor, orientation, build_year, house_price）
- 9,648 个唯一小区, 198 个街道, 18 个区域，房价均值 557万，严重右偏

## 模型策略
- **对数变换**：np.log1p(target) 训练，np.expm1(pred) 还原
- **Target Encoding**：社区/街道/区域三级，smoothing alpha=30/20/10
- **小区单价**：comm_unit_price = 小区总价/总面积（仅训练集计算，无泄露）
- **三模型集成**：LGB深度树 + LGB浅树 + HistGB，按 OOF RMSE² 反比加权
- **StratifiedKFold**：按 log 价格 qcut 10 桶分层，5折
- **离群值过滤**：训练时过滤 price<30, 单价<0.5或>30, 面积<10或>1500 的样本

## 用户偏好
- 中文交流
- 通过截图反馈结果，重视实测而非理论检查
- 迭代反馈式开发：先整体分析 → 追问细节 → 聚焦执行
