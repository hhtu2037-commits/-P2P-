# ============================================================
# 第五章：模型解释性分析 — 决策树规则 / XGBoost重要性 / SHAP
# 脚本: step3_model_interpretability.py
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

# 全局中文字体 & 负号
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
X_test         = data["X_test"]
y_test         = data["y_test"]
feature_names  = data["feature_names"].tolist()

import joblib
models = joblib.load(f"{DATA_DIR}\\models.pkl")

dt_model = models["Decision Tree"]
xgb_model = models["XGBoost"]

print(f"  测试集: {X_test.shape}")
print(f"  特征数: {len(feature_names)}")
print(f"  模型已加载: Decision Tree, XGBoost")

# ============================================================
# 2. 决策树业务规则可视化 → fig3_decision_tree_rules.png
# ============================================================
print("\n" + "=" * 60)
print("【步骤 2】决策树结构可视化")

from sklearn.tree import plot_tree

fig, ax = plt.subplots(figsize=(24, 10))

plot_tree(
    dt_model,
    max_depth=3,
    feature_names=feature_names,
    class_names=["未违约", "违约"],
    filled=True,
    rounded=True,
    proportion=True,
    fontsize=9,
    impurity=False,
    ax=ax,
)
ax.set_title("决策树信用风险评估规则 (max_depth=3)", fontsize=16, fontweight="bold")

fig_path3 = f"{DATA_DIR}\\fig3_decision_tree_rules.png"
plt.savefig(fig_path3, dpi=200, bbox_inches="tight")
plt.close()
print(f"  决策树图已保存: {fig_path3}")

# ============================================================
# 2b. 提取违约规则路径（文本）
# ============================================================
print("\n" + "=" * 60)
print("【步骤 2b】提取判定为 '违约(1)' 的业务规则路径")
print("=" * 60)

# 获取树结构
n_nodes = dt_model.tree_.node_count
children_left  = dt_model.tree_.children_left
children_right = dt_model.tree_.children_right
feature        = dt_model.tree_.feature
threshold      = dt_model.tree_.threshold
value          = dt_model.tree_.value  # shape: (n_nodes, 1, 2)
n_samples      = dt_model.tree_.n_node_samples

def find_leaf_paths(node_id, path_conditions, paths):
    """
    递归遍历决策树，收集所有到达叶节点的路径
    """
    if children_left[node_id] == children_right[node_id]:  # 叶节点
        # 判断该叶节点的预测类别
        node_value = value[node_id][0]
        predicted_class = np.argmax(node_value)
        total = node_value.sum()
        proportion = node_value[predicted_class] / total if total > 0 else 0
        paths.append({
            "conditions": path_conditions.copy(),
            "predicted_class": predicted_class,
            "proportion": proportion,
            "samples": n_samples[node_id],
            "value": node_value,
        })
        return

    # 左分支
    feat_name = feature_names[feature[node_id]]
    thresh = threshold[node_id]
    left_cond = f"{feat_name} <= {thresh:.3f}"
    find_leaf_paths(
        children_left[node_id],
        path_conditions + [left_cond],
        paths,
    )

    # 右分支
    right_cond = f"{feat_name} > {thresh:.3f}"
    find_leaf_paths(
        children_right[node_id],
        path_conditions + [right_cond],
        paths,
    )

# 收集所有路径
all_paths = []
find_leaf_paths(0, [], all_paths)

# 筛选违约类路径并排序
default_paths = [p for p in all_paths if p["predicted_class"] == 1]
default_paths.sort(key=lambda x: x["proportion"], reverse=True)

print(f"  共找到 {len(all_paths)} 条叶子规则路径")
print(f"  其中违约类路径: {len(default_paths)} 条\n")

# 打印前 5 条违约规则
for i, path in enumerate(default_paths[:5], 1):
    print(f"  ★ 违约规则 #{i} (违约概率={path['proportion']:.1%}, "
          f"样本数={path['samples']}, "
          f"值=[未违约:{path['value'][0]:.0f}, 违约:{path['value'][1]:.0f}])")
    for j, cond in enumerate(path["conditions"], 1):
        print(f"     条件{j}: {cond}")
    print()

# ============================================================
# 3. XGBoost 特征重要性 → fig4_xgb_feature_importance.png
# ============================================================
print("=" * 60)
print("【步骤 3】XGBoost 特征重要性分析")

# 获取多种重要性
importance_weight = xgb_model.get_booster().get_score(
    importance_type="weight"
)  # 被用作分裂节点的次数
importance_gain = xgb_model.get_booster().get_score(
    importance_type="gain"
)  # 平均增益

# 对齐到统一特征名列表
feat_importance = []
for i, fname in enumerate(feature_names):
    f_key = f"f{i}"  # XGBoost 内部用 f0, f1, ...
    w = importance_weight.get(f_key, 0)
    g = importance_gain.get(f_key, 0)
    feat_importance.append({
        "feature": fname,
        "weight": w,
        "gain": g,
    })

df_imp = pd.DataFrame(feat_importance)
df_imp.sort_values("gain", ascending=False, inplace=True)
df_top10 = df_imp.head(10).copy()
df_top10.sort_values("gain", ascending=True, inplace=True)  # 反转用于水平柱状图

print(f"  特征重要性 TOP 10 (按 Gain 排序):")
for _, row in df_imp.head(10).iterrows():
    print(f"    {row['feature']:<30s}  Weight={row['weight']:>6.0f}  Gain={row['gain']:.4f}")

# 绘制水平柱状图
fig, ax = plt.subplots(figsize=(10, 7))

bars = ax.barh(
    df_top10["feature"],
    df_top10["gain"],
    color=sns.color_palette("viridis", 10).as_hex(),
    edgecolor="white",
    linewidth=0.8,
)

# 在柱端标注数值
for bar, val in zip(bars, df_top10["gain"]):
    ax.text(
        bar.get_width() + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

ax.set_xlabel("平均增益 (Average Gain)", fontsize=13)
ax.set_title("XGBoost 模型特征重要性 TOP 10", fontsize=15, fontweight="bold")
ax.tick_params(axis="y", labelsize=10)

fig_path4 = f"{DATA_DIR}\\fig4_xgb_feature_importance.png"
plt.tight_layout()
plt.savefig(fig_path4, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  特征重要性图已保存: {fig_path4}")

# ============================================================
# 4. SHAP 全局解释 → fig5_shap_summary.png
# ============================================================
print("\n" + "=" * 60)
print("【步骤 4】SHAP 值全局解释 (TreeExplainer on XGBoost)")

import shap

# 初始化 SHAP 渲染样式
shap.initjs()

# 使用 TreeExplainer 解释 XGBoost
explainer = shap.TreeExplainer(xgb_model)

# 在测试集子集上计算 SHAP（全量 3000 条可能很慢，取 500 条代表性样本）
n_shap = min(500, X_test.shape[0])
X_test_sample = X_test[:n_shap]

print(f"  在 {n_shap} 条测试样本上计算 SHAP 值...")
shap_values = explainer.shap_values(X_test_sample)
print(f"  SHAP 值矩阵维度: {shap_values.shape}")

# 绘制 Summary Plot
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(
    shap_values,
    X_test_sample,
    feature_names=feature_names,
    show=False,
    max_display=15,       # 显示 TOP 15 特征
    plot_size=None,
)

# 调整标题和布局
ax = plt.gca()
ax.set_title("SHAP 特征影响摘要图 (XGBoost)", fontsize=15, fontweight="bold")
fig = plt.gcf()
fig.set_size_inches(11, 8)

fig_path5 = f"{DATA_DIR}\\fig5_shap_summary.png"
plt.tight_layout()
plt.savefig(fig_path5, dpi=200, bbox_inches="tight")
plt.close()
print(f"  SHAP 摘要图已保存: {fig_path5}")

# ============================================================
# 5. SHAP 条形图（均值绝对值）— 补充图
# ============================================================
print("\n" + "=" * 60)
print("【步骤 4b】SHAP 特征重要性条形图")

# 计算每个特征的 mean(|SHAP|) 并排序
shap_mean_abs = np.abs(shap_values).mean(axis=0)
df_shap = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": shap_mean_abs,
})
df_shap.sort_values("mean_abs_shap", ascending=False, inplace=True)

print("  SHAP 重要性 TOP 10:")
for _, row in df_shap.head(10).iterrows():
    print(f"    {row['feature']:<30s}  mean(|SHAP|) = {row['mean_abs_shap']:.6f}")

# 绘制水平柱状图
df_shap_top10 = df_shap.head(10).iloc[::-1]  # 倒序用于水平图

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(
    df_shap_top10["feature"],
    df_shap_top10["mean_abs_shap"],
    color=sns.color_palette("Reds_r", 10).as_hex(),
    edgecolor="white",
    linewidth=0.8,
)
for bar, val in zip(bars, df_shap_top10["mean_abs_shap"]):
    ax.text(
        bar.get_width() + 0.0003,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.5f}",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
ax.set_xlabel("mean(|SHAP value|) — 平均特征影响", fontsize=13)
ax.set_title("SHAP 特征重要性排名 (XGBoost)", fontsize=15, fontweight="bold")
ax.tick_params(axis="y", labelsize=11)

# 额外保存为 fig5b
fig_path5b = f"{DATA_DIR}\\fig5b_shap_bar.png"
plt.tight_layout()
plt.savefig(fig_path5b, dpi=150, bbox_inches="tight")
plt.close()
print(f"  SHAP 条形图已保存: {fig_path5b}")

# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
print("【汇总】模型解释性分析完成")
print("=" * 60)
print(f"  生成图表:")
print(f"    1. fig3_decision_tree_rules.png  — 决策树结构 + 业务规则")
print(f"    2. fig4_xgb_feature_importance.png — XGBoost Gain TOP 10")
print(f"    3. fig5_shap_summary.png         — SHAP 摘要图 (前沿方法)")
print(f"    4. fig5b_shap_bar.png            — SHAP 重要性条形图 (补充)")
print(f"\n  决策树违约规则共 {len(default_paths)} 条 (已打印前 5 条)")
print(f"\n[DONE] 第五章模型解释性分析完成！")
