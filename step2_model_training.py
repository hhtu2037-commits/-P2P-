# ============================================================
# 第四章：多算法信用风险模型训练与对比评估
# 脚本: step2_model_training.py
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

# ============================================================
# 1. 加载已处理数据
# ============================================================
DATA_DIR = r"D:\王奇期末作业论文"

data = np.load(f"{DATA_DIR}\\processed_data.npz", allow_pickle=True)
X_train_resampled = data["X_train_resampled"]       # SMOTE 后训练集 X
X_test             = data["X_test"]                  # 测试集 X (已标准化)
y_train_resampled  = data["y_train_resampled"]       # SMOTE 后训练集 y
y_test             = data["y_test"]                  # 测试集 y

print("=" * 60)
print("【数据加载】")
print(f"  训练集 X (SMOTE后): {X_train_resampled.shape}")
print(f"  训练集 y (SMOTE后): {y_train_resampled.shape}")
print(f"  测试集 X:           {X_test.shape}")
print(f"  测试集 y:           {y_test.shape}")
print(f"  训练集违约率:       {y_train_resampled.mean():.2%}")
print(f"  测试集违约率:       {y_test.mean():.2%}")

# ============================================================
# 2. 模型初始化
# ============================================================
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=4, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=6, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        eval_metric="logloss", random_state=42, n_jobs=-1
    ),
}

print("\n" + "=" * 60)
print("【模型初始化】")
for name, model in models.items():
    print(f"  {name}: {model.__class__.__name__}")

# ============================================================
# 3. 训练全部模型
# ============================================================
print("\n" + "=" * 60)
print("【模型训练中...】")

for name, model in models.items():
    model.fit(X_train_resampled, y_train_resampled)
    print(f"  {name} → 训练完成")

# ============================================================
# 4. 测试集评估：Classification Report
# ============================================================
from sklearn.metrics import (
    accuracy_score,
    roc_curve,
    auc,
    classification_report,
    precision_recall_curve,
)

results = {}  # 存储每个模型的评估结果

print("\n" + "=" * 60)
print("【测试集分类报告 (重点关注 违约类=1 的 Recall)】")
print("=" * 60)

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # 正类概率

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=["未违约 (0)", "违约 (1)"])

    # 精确提取违约类 (1) 的 recall
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    recall_default = report_dict["1"]["recall"]
    precision_default = report_dict["1"]["precision"]
    f1_default = report_dict["1"]["f1-score"]

    results[name] = {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": acc,
        "recall_default": recall_default,
        "precision_default": precision_default,
        "f1_default": f1_default,
    }

    print(f"\n--- {name} ---")
    print(f"  Accuracy:        {acc:.4f}")
    print(f"  违约类 Precision: {precision_default:.4f}")
    print(f"  ★ 违约类 Recall:   {recall_default:.4f}  ← 关键指标")
    print(f"  违约类 F1-score:  {f1_default:.4f}")
    print(f"\n  完整分类报告:\n{report}")

# ============================================================
# 5. ROC 曲线对比图 → fig2_roc_curves.png
# ============================================================
print("\n" + "=" * 60)
print("【绘制 ROC 曲线对比图】")

fig, ax = plt.subplots(figsize=(10, 8))

# 四条曲线的颜色
colors = {
    "Logistic Regression": "#2E86AB",
    "Decision Tree": "#A23B72",
    "Random Forest": "#F18F01",
    "XGBoost": "#C73E1D",
}

# 按 AUC 降序绘制（更好的曲线画在上面）
auc_sorted = []
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    roc_auc = auc(fpr, tpr)
    auc_sorted.append((name, fpr, tpr, roc_auc))

auc_sorted.sort(key=lambda x: x[3], reverse=True)

for name, fpr, tpr, roc_auc in auc_sorted:
    ax.plot(
        fpr, tpr,
        color=colors[name],
        lw=2.5,
        label=f"{name} (AUC = {roc_auc:.4f})",
    )

# 随机猜测对角线
ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5, label="随机猜测 (AUC = 0.5000)")

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
ax.set_xlabel("假正率 (False Positive Rate)", fontsize=13)
ax.set_ylabel("真正率 (True Positive Rate / Recall)", fontsize=13)
ax.set_title("多算法信用风险预测 ROC 曲线对比", fontsize=15, fontweight="bold")
ax.legend(loc="lower right", fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.3)

fig_path2 = f"{DATA_DIR}\\fig2_roc_curves.png"
plt.savefig(fig_path2, dpi=150, bbox_inches="tight")
plt.close()
print(f"  ROC 曲线图已保存: {fig_path2}")

# ============================================================
# 6. 汇总报告
# ============================================================
print("\n" + "=" * 60)
print("【汇总】四个模型核心指标对比")
print("=" * 60)
print(f"{'模型':<22s} {'AUC':>8s}  {'Accuracy':>10s}  {'违约Recall':>12s}  {'违约F1':>10s}")
print("-" * 70)

for name in ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]:
    fpr, tpr, _ = roc_curve(y_test, results[name]["y_prob"])
    roc_auc = auc(fpr, tpr)
    print(
        f"{name:<22s} {roc_auc:>8.4f}  "
        f"{results[name]['accuracy']:>10.4f}  "
        f"{results[name]['recall_default']:>12.4f}  "
        f"{results[name]['f1_default']:>10.4f}"
    )

# ============================================================
# 7. 模型持久化
# ============================================================
import joblib

models_path = f"{DATA_DIR}\\models.pkl"
joblib.dump(models, models_path)
print(f"\n  模型已保存: {models_path}")

print("\n" + "=" * 60)
print("[DONE] 模型训练与评估全部完成！")
print("=" * 60)
