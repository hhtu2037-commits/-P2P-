# ============================================================
# 第四章补充：进阶评估指标 — PR曲线 & KS统计量
# 脚本: step4_advanced_metrics.py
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
print("【步骤 1】加载数据与模型")

data = np.load(f"{DATA_DIR}\\processed_data.npz", allow_pickle=True)
X_test = data["X_test"]
y_test = data["y_test"]

import joblib
models = joblib.load(f"{DATA_DIR}\\models.pkl")

print(f"  测试集: {X_test.shape}, 违约率: {y_test.mean():.2%}")
print(f"  已加载 {len(models)} 个模型: {', '.join(models.keys())}")

# ============================================================
# 2. KS 统计量计算函数
# ============================================================
def calculate_ks(y_true, y_prob):
    """
    计算 KS (Kolmogorov-Smirnov) 统计量
    KS = max(|TPR - FPR|)
    其中 TPR = TP / (TP + FN), FPR = FP / (FP + TN)
    等价于 max(cumulative_good% - cumulative_bad%)
    """
    # 将样本按预测概率从低到高排序
    sorted_indices = np.argsort(y_prob)
    y_sorted = y_true.values if hasattr(y_true, 'values') else np.array(y_true)
    y_sorted = y_sorted[sorted_indices]

    n_pos = np.sum(y_sorted == 1)  # 违约
    n_neg = np.sum(y_sorted == 0)  # 未违约

    if n_pos == 0 or n_neg == 0:
        return 0.0

    # 累积分布
    cum_pos = np.cumsum(y_sorted == 1) / n_pos   # TPR 累积
    cum_neg = np.cumsum(y_sorted == 0) / n_neg   # FPR 累积

    ks = np.max(np.abs(cum_pos - cum_neg))
    return ks

# ============================================================
# 3. 计算四个模型的 KS 值 & AP 值
# ============================================================
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    auc,
)

print("\n" + "=" * 60)
print("【步骤 2】风控核心指标 KS 统计量")
print("=" * 60)

results = {}
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    ks_val = calculate_ks(y_test, y_prob)
    ap_val = average_precision_score(y_test, y_prob)
    results[name] = {
        "y_prob": y_prob,
        "y_pred": y_pred,
        "ks": ks_val,
        "ap": ap_val,
    }

# 按 KS 降序排列打印
sorted_by_ks = sorted(results.items(), key=lambda x: x[1]["ks"], reverse=True)
print(f"\n  {'模型':<25s} {'KS 值':>10s}  {'评价':>12s}  {'Average Precision':>18s}")
print("  " + "-" * 70)

ks_best_name = sorted_by_ks[0][0]
ks_best_val = sorted_by_ks[0][1]["ks"]

for name, res in sorted_by_ks:
    ks = res["ks"]
    ap = res["ap"]
    # KS 评级
    if ks >= 0.40:
        grade = "优秀"
    elif ks >= 0.30:
        grade = "可用"
    elif ks >= 0.20:
        grade = "一般"
    else:
        grade = "较差"
    marker = " ★ 最高" if name == ks_best_name else ""
    print(f"  {name:<25s} {ks:>10.4f}  {grade:>12s}  {ap:>18.4f}{marker}")

print(f"\n  >> KS 最高模型: {ks_best_name} (KS = {ks_best_val:.4f})")
print(f"  >> KS 解读: KS > 0.3 模型可用，KS > 0.4 模型优秀")

# ============================================================
# 4. PR 曲线对比图 → fig6_pr_curves.png
# ============================================================
print("\n" + "=" * 60)
print("【步骤 3】绘制 PR 曲线 (Precision-Recall Curve)")

colors = {
    "Logistic Regression": "#2E86AB",
    "Decision Tree": "#A23B72",
    "Random Forest": "#F18F01",
    "XGBoost": "#C73E1D",
}

fig, ax = plt.subplots(figsize=(10, 8))

# 按 AP 降序排列绘制
sorted_by_ap = sorted(results.items(), key=lambda x: x[1]["ap"], reverse=True)

for name, res in sorted_by_ap:
    precision, recall, _ = precision_recall_curve(y_test, res["y_prob"])
    ax.plot(
        recall, precision,
        color=colors[name],
        lw=2.5,
        label=f"{name} (AP = {res['ap']:.4f})",
    )

# 无技能基线 (随机分类器: precision = positive rate)
baseline = y_test.mean()
ax.axhline(
    y=baseline, color="gray", linestyle="--", lw=1.2, alpha=0.7,
    label=f"随机基线 (AP = {baseline:.4f})",
)

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
ax.set_xlabel("召回率 (Recall / 真正率)", fontsize=13)
ax.set_ylabel("精确率 (Precision)", fontsize=13)
ax.set_title("多算法信用风险 PR 曲线对比", fontsize=15, fontweight="bold")
ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.3)

fig_path6 = f"{DATA_DIR}\\fig6_pr_curves.png"
plt.tight_layout()
plt.savefig(fig_path6, dpi=150, bbox_inches="tight")
plt.close()
print(f"  PR 曲线图已保存: {fig_path6}")

# ============================================================
# 5. KS 曲线图（补充：KS 最高模型的 TPR/FPR 累积分布）→ fig6b
# ============================================================
print("\n【步骤 3b】绘制 KS 累积分布图 (最佳模型)")

best_name = ks_best_name
best_prob = results[best_name]["y_prob"]

# 排序
sorted_idx = np.argsort(best_prob)
y_sorted = np.array(y_test)[sorted_idx]
prob_sorted = best_prob[sorted_idx]

n_pos = np.sum(y_sorted == 1)
n_neg = np.sum(y_sorted == 0)

cum_pos = np.cumsum(y_sorted == 1) / n_pos
cum_neg = np.cumsum(y_sorted == 0) / n_neg
ks_vals = np.abs(cum_pos - cum_neg)
ks_max_idx = np.argmax(ks_vals)

# 分箱百分比
x_axis = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x_axis, cum_pos, color="#C73E1D", lw=2, label="违约累积占比 (TPR)")
ax.plot(x_axis, cum_neg, color="#2E86AB", lw=2, label="未违约累积占比 (FPR)")
ax.plot(x_axis, ks_vals, color="#333333", lw=1.5, linestyle="--", alpha=0.6, label=f"|TPR - FPR|")

# 标注 KS 最大点
ax.axvline(x=x_axis[ks_max_idx], color="green", lw=1.5, linestyle=":", alpha=0.8)
ax.annotate(
    f"KS = {ks_vals[ks_max_idx]:.4f}",
    xy=(x_axis[ks_max_idx], ks_vals[ks_max_idx]),
    xytext=(x_axis[ks_max_idx] + 0.08, ks_vals[ks_max_idx] - 0.05),
    fontsize=13,
    fontweight="bold",
    color="green",
    arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
)

ax.set_xlim([0, 1])
ax.set_ylim([0, 1.05])
ax.set_xlabel("样本累计占比 (按预测概率排序)", fontsize=13)
ax.set_ylabel("累积占比", fontsize=13)
ax.set_title(f"KS 累积分布图 — {best_name} (KS = {ks_vals[ks_max_idx]:.4f})",
             fontsize=14, fontweight="bold")
ax.legend(loc="upper left", fontsize=11)
ax.grid(True, alpha=0.3)

fig_path6b = f"{DATA_DIR}\\fig6b_ks_distribution.png"
plt.tight_layout()
plt.savefig(fig_path6b, dpi=150, bbox_inches="tight")
plt.close()
print(f"  KS 分布图已保存: {fig_path6b}")

# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
print("【汇总】风控进阶指标评估完成")
print("=" * 60)
print(f"  {'模型':<25s} {'KS':>8s}  {'AP':>8s}  {'评级':>8s}")
print(f"  {'-'*55}")
for name, res in sorted_by_ks:
    ks = res["ks"]
    ap = res["ap"]
    grade = "优秀" if ks >= 0.4 else ("可用" if ks >= 0.3 else ("一般" if ks >= 0.2 else "较差"))
    print(f"  {name:<25s} {ks:>8.4f}  {ap:>8.4f}  {grade:>8s}")
print(f"\n  生成图表: fig6_pr_curves.png, fig6b_ks_distribution.png")
print(f"\n[DONE] 进阶评估指标完成！")
