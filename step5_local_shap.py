# ============================================================
# 第五章 §5.2：局部解释 — 典型违约样本 SHAP 微观剖析
# 脚本: step5_local_shap.py
# ============================================================

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

DATA_DIR = r"D:\王奇期末作业论文"

# ============================================================
# 1. 加载数据与模型
# ============================================================
print("=" * 60)
print("【步骤 1】加载测试集与 XGBoost 模型")

data = np.load(f"{DATA_DIR}\\processed_data.npz", allow_pickle=True)
X_test         = data["X_test"]
y_test         = data["y_test"]
feature_names  = data["feature_names"].tolist()

import joblib
models = joblib.load(f"{DATA_DIR}\\models.pkl")
xgb_model = models["XGBoost"]

print(f"  测试集: {X_test.shape}")
print(f"  特征数: {len(feature_names)}")

# 也需要加载原始数据和 scaler 以便还原原始值
df_orig = pd.read_csv(f"{DATA_DIR}\\final_p2p_credit_risk.csv")
scaler = joblib.load(f"{DATA_DIR}\\scaler.pkl")

# ============================================================
# 2. 筛选典型高风险违约样本
# ============================================================
print("\n" + "=" * 60)
print("【步骤 2】筛选典型高风险违约样本")

# 在测试集上预测概率
y_prob_all = xgb_model.predict_proba(X_test)[:, 1]
y_pred_all = xgb_model.predict(X_test)

# 创建筛选 DataFrame
df_test_eval = pd.DataFrame({
    "idx_in_test": np.arange(len(y_test)),
    "y_true": y_test,
    "y_prob": y_prob_all,
    "y_pred": y_pred_all,
})

# 条件: 实际违约 (y_true=1) + 预测概率极高 (>0.8)
high_risk = df_test_eval[(df_test_eval["y_true"] == 1) & (df_test_eval["y_prob"] > 0.8)].copy()
high_risk.sort_values("y_prob", ascending=False, inplace=True)

print(f"  测试集中实际违约样本: {(y_test==1).sum()} 个")
print(f"  其中预测概率 > 0.8 的样本: {len(high_risk)} 个")

if len(high_risk) == 0:
    # 降低阈值
    print("  未找到概率>0.8的样本，放宽至 >0.7...")
    high_risk = df_test_eval[(df_test_eval["y_true"] == 1) & (df_test_eval["y_prob"] > 0.7)].copy()
    high_risk.sort_values("y_prob", ascending=False, inplace=True)
    print(f"  预测概率 > 0.7 的样本: {len(high_risk)} 个")

if len(high_risk) == 0:
    # 取预测概率最高的违约样本
    high_risk = df_test_eval[df_test_eval["y_true"] == 1].copy()
    high_risk.sort_values("y_prob", ascending=False, inplace=True)
    print(f"  取预测概率最高的违约样本")

# 取第一名
sample_idx = int(high_risk.iloc[0]["idx_in_test"])
sample_prob = float(high_risk.iloc[0]["y_prob"])
sample_x = X_test[sample_idx:sample_idx+1]  # keep 2D shape

print(f"\n  ★ 选定典型高风险样本:")
print(f"     测试集索引: {sample_idx}")
print(f"     实际标签: 违约 (1)")
print(f"     XGBoost 预测违约概率: {sample_prob:.4f}")
print(f"     模型判定: {'违约' if xgb_model.predict(sample_x)[0] == 1 else '未违约'}")

# ============================================================
# 3. 还原原始特征值 → 借款人画像
# ============================================================
print("\n" + "=" * 60)
print("【步骤 3】典型高风险借款人画像")

# 从标准化值还原原始值
sample_x_orig = scaler.inverse_transform(sample_x)[0]

# 构建特征值字典
profile = dict(zip(feature_names, sample_x_orig))

# 标注关键特征
key_features = {
    "borrower_age": "借款人年龄",
    "annual_income": "年收入",
    "monthly_debt": "月负债",
    "debt_to_income": "债务收入比",
    "loan_amount": "贷款金额",
    "loan_term": "贷款期限",
    "interest_rate": "利率",
    "credit_score": "信用评分",
    "history_default_count": "历史逾期次数",
    "history_inquiry_6m": "近6月查询次数",
    "history_loan_count": "历史贷款次数",
    "days_on_platform": "平台注册天数",
    "num_successful_loan": "成功贷款次数",
    "work_years": "工作年限",
}

print(f"\n  {'特征':<25s} {'标准化值':>10s} {'原始值':>12s}  {'说明'}")
print(f"  {'-'*65}")
for fname in feature_names:
    raw_val = profile.get(fname, np.nan)
    std_val = sample_x[0][feature_names.index(fname)]
    desc = key_features.get(fname, "")
    # 格式化输出
    if fname.startswith(("gender_", "education_", "marriage_", "employment_type_", "loan_purpose_")):
        print(f"  {fname:<25s} {std_val:>10.4f} {raw_val:>12.0f}  {desc}(One-Hot)")
    elif raw_val == int(raw_val):
        print(f"  {fname:<25s} {std_val:>10.4f} {raw_val:>12.0f}  {desc}")
    else:
        print(f"  {fname:<25s} {std_val:>10.4f} {raw_val:>12.4f}  {desc}")

# ============================================================
# 4. SHAP 局部解释 (瀑布图) → fig7_shap_local_case.png
# ============================================================
print("\n" + "=" * 60)
print("【步骤 4】单样本 SHAP 局部解释")

import shap
shap.initjs()

explainer = shap.TreeExplainer(xgb_model)
shap_values_single = explainer.shap_values(sample_x)
expected_value = explainer.expected_value

# 如果 expected_value 是数组（多类），取正类
if isinstance(expected_value, (list, np.ndarray)):
    ev = expected_value[1] if len(expected_value) > 1 else expected_value[0]
else:
    ev = expected_value

print(f"  SHAP 基准值 (expected_value): {ev:.4f}")
print(f"  模型预测值: {ev + shap_values_single.sum():.4f}")
print(f"  实际预测概率: {sample_prob:.4f}")

# 绘制瀑布图 (waterfall)
fig, ax = plt.subplots(figsize=(12, 7))
shap.waterfall_plot(
    shap.Explanation(
        values=shap_values_single[0],
        base_values=ev,
        data=sample_x[0],
        feature_names=feature_names,
    ),
    show=False,
    max_display=12,
)
ax = plt.gca()
ax.set_title(
    f"典型高风险借款人 SHAP 局部解释\n(实际: 违约 | 预测概率: {sample_prob:.2%})",
    fontsize=14,
    fontweight="bold",
)
# 调整子图边距防止标签截断
plt.subplots_adjust(left=0.35, right=0.95)

fig_path7 = f"{DATA_DIR}\\fig7_shap_local_case.png"
plt.savefig(fig_path7, dpi=200, bbox_inches="tight")
plt.close()
print(f"  瀑布图已保存: {fig_path7}")

# ============================================================
# 5. 业务解读：Top 3 违约原因
# ============================================================
print("\n" + "=" * 60)
print("【步骤 5】业务解读 — 导致高危判定的 Top 3 原因")

# 构建 SHAP 贡献排序
shap_contributions = []
for i, fname in enumerate(feature_names):
    shap_val = shap_values_single[0][i]
    raw_val = profile[fname]
    shap_contributions.append({
        "feature": fname,
        "shap_value": shap_val,
        "raw_value": raw_val,
        "abs_shap": abs(shap_val),
    })

df_shap_contrib = pd.DataFrame(shap_contributions)

# 正向贡献（推高违约概率）排序
df_positive = df_shap_contrib[df_shap_contrib["shap_value"] > 0].sort_values(
    "shap_value", ascending=False
)

print(f"\n  推动违约概率上升的特征 (红色条):")
for i, (_, row) in enumerate(df_positive.head(5).iterrows(), 1):
    print(f"    {i}. {row['feature']:<30s} SHAP=+{row['shap_value']:.4f}  "
          f"原始值={row['raw_value']:.4f}")

# 负向贡献（降低违约概率）排序
df_negative = df_shap_contrib[df_shap_contrib["shap_value"] < 0].sort_values(
    "shap_value", ascending=True
)

print(f"\n  推动违约概率下降的特征 (蓝色条):")
for i, (_, row) in enumerate(df_negative.head(5).iterrows(), 1):
    print(f"    {i}. {row['feature']:<30s} SHAP={row['shap_value']:.4f}  "
          f"原始值={row['raw_value']:.4f}")

# === 业务语言解读 ===
print("\n" + "=" * 60)
print("【业务解读】该借款人被判定为高危的主要原因")
print("=" * 60)

# 提取 Top 3 正向 SHAP 特征（推高违约概率）
top3_drivers = df_positive.head(3)

# 建立业务语言映射
business_translation = {
    "loan_amount": ("贷款金额过高", "该借款人的贷款金额远超平台平均水平，过度借贷是违约的首要驱动因素"),
    "annual_income": ("年收入偏低", "年收入水平显著低于正常借款人，还款能力存在明显不足"),
    "debt_to_income": ("债务收入比过高", "月度债务负担相对于收入水平过高，存在严重的还款压力"),
    "monthly_debt": ("月负债偏高", "月负债水平较高，现金流紧张增加违约风险"),
    "interest_rate": ("利率偏高", "高利率加重了该借款人的还款负担"),
    "history_default_count": ("历史逾期记录多", "该借款人有多次逾期记录，历史行为表明还款意愿不足"),
    "credit_score": ("信用评分偏低", "综合信用评分较低，系统判断其信用风险较高"),
    "history_inquiry_6m": ("近期查询频繁", "近6个月内多次信贷查询，可能存在多头借贷风险"),
    "loan_term": ("贷款期限偏长", "较长贷款期限增加了不确定性风险"),
    "work_years": ("工作年限偏短", "工作稳定性不足，收入来源不够可靠"),
    "days_on_platform": ("平台注册时间短", "新用户信息不充分，历史行为证据不足"),
    "num_successful_loan": ("历史成功贷款少", "成功还款记录有限，还款能力证据不足"),
}

print(f"\n  ★ 数据基准: 该借款人 XGBoost 预测违约概率 = {sample_prob:.1%}")
print(f"  ★ SHAP 基准值 (人群平均违约概率) = {ev:.4f}")
print(f"  ★ 三个核心驱动因素:\n")

for i, (_, row) in enumerate(top3_drivers.iterrows(), 1):
    fname = row["feature"]
    shap_val = row["shap_value"]
    raw_val = row["raw_value"]
    info = business_translation.get(fname, (fname, f"特征值偏离正常范围"))
    title, detail = info if isinstance(info, tuple) else (fname, info)
    print(f"  [{i}] {title}")
    print(f"      — SHAP 贡献: +{shap_val:.4f} (将该借款人违约概率向上推高 {shap_val:.4f})")
    print(f"      — 业务解读: {detail}")
    print()

print("  [结论] 以上三大因素共同作用，使得该借款人从基准违约概率")
print(f"         {ev:.4f} 推升至最终高危预测值 {sample_prob:.4f}。")
print(f"         属于典型的'高负债-低信用-历史不良'复合型高风险客户。")

print("\n" + "=" * 60)
print("[DONE] 局部解释 (Local SHAP) 分析完成！")
print("=" * 60)
