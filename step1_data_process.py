# ============================================================
# 第二章 & 第三章：数据清洗与特征工程
# 脚本: step1_data_process.py
# ============================================================

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 全局图表设置：中文字体 & 负号显示
# ============================================================
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

# ============================================================
# 2. 数据加载与清洗
# ============================================================
DATA_DIR = r"D:\王奇期末作业论文"
data_path = f"{DATA_DIR}\\final_p2p_credit_risk.csv"
df = pd.read_csv(data_path)

print("=" * 60)
print("【步骤 1】数据加载完成")
print(f"  原始数据维度: {df.shape}")

# 剔除 5 个干扰特征
noise_cols = [f"noise_feature_{i}" for i in range(1, 6)]
df.drop(columns=noise_cols, inplace=True)

# 剔除借款人 ID（标识符，非特征）
df.drop(columns=["borrower_id"], inplace=True)

print(f"  剔除干扰特征 + ID 后维度: {df.shape}")
print(f"  剩余特征列: {list(df.columns)}")

# ============================================================
# 3. 目标变量分布图 -> fig1_target_distribution.png
# ============================================================
print("\n" + "=" * 60)
print("【步骤 2】绘制目标变量分布图")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：柱状图
counts = df["default"].value_counts().sort_index()
colors_bar = ["#2E86AB", "#A23B72"]
axes[0].bar(
    ["未违约 (0)", "违约 (1)"],
    counts.values,
    color=colors_bar,
    edgecolor="white",
    linewidth=1.5,
    width=0.5,
)
axes[0].set_title("P2P 借款人违约分布 (柱状图)", fontsize=14, fontweight="bold")
axes[0].set_ylabel("样本数量", fontsize=12)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 50, f"{v}\n({v/df.shape[0]*100:.1f}%)",
                 ha="center", fontsize=11, fontweight="bold")

# 右图：饼图
wedges, texts, autotexts = axes[1].pie(
    counts.values,
    labels=["未违约 (0)", "违约 (1)"],
    colors=colors_bar,
    autopct="%1.1f%%",
    startangle=90,
    explode=(0, 0.05),
    textprops={"fontsize": 12},
)
for at in autotexts:
    at.set_fontweight("bold")
    at.set_fontsize(13)
axes[1].set_title("P2P 借款人违约分布 (饼图)", fontsize=14, fontweight="bold")

plt.tight_layout()
fig_path1 = f"{DATA_DIR}\\fig1_target_distribution.png"
plt.savefig(fig_path1, dpi=150, bbox_inches="tight")
plt.close()
print(f"  图表已保存: {fig_path1}")

# ============================================================
# 4. 业务特征衍生：债务收入比
# ============================================================
print("\n" + "=" * 60)
print("【步骤 3】业务特征衍生")

df["debt_to_income"] = df["monthly_debt"] / (df["annual_income"] / 12 + 1)

print(f"  新增特征 'debt_to_income' (债务收入比)")
print(f"    - 均值: {df['debt_to_income'].mean():.4f}")
print(f"    - 中位数: {df['debt_to_income'].median():.4f}")
print(f"    - 最大值: {df['debt_to_income'].max():.4f}")
print(f"    - 最小值: {df['debt_to_income'].min():.4f}")

# ============================================================
# 5. 类别变量独热编码 (One-Hot Encoding)
# ============================================================
print("\n" + "=" * 60)
print("【步骤 4】类别变量 One-Hot 编码")

categorical_cols = ["gender", "education", "marriage",
                    "employment_type", "loan_purpose"]

# 确认待编码列存在且为整数类别
for col in categorical_cols:
    if col in df.columns:
        print(f"  {col}: {df[col].nunique()} 个类别, 值域 [{df[col].min()}, {df[col].max()}]")

df_before_encoding = df.shape[1]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=False,
                    prefix=categorical_cols, dtype=int)
df_after_encoding = df.shape[1]

print(f"  编码前特征数: {df_before_encoding}")
print(f"  编码后特征数: {df_after_encoding}")
print(f"  新增虚拟变量: {df_after_encoding - df_before_encoding}")

# ============================================================
# 6. 数据划分 (7:3)
# ============================================================
print("\n" + "=" * 60)
print("【步骤 5】数据集划分 (训练集:测试集 = 7:3)")

y = df["default"]
X = df.drop(columns=["default"])

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"  原始训练集 X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"  测试集     X_test:  {X_test.shape},  y_test:  {y_test.shape}")
print(f"  训练集违约率: {y_train.mean():.2%}")
print(f"  测试集违约率: {y_test.mean():.2%}")

# ============================================================
# 7. 标准化 (StandardScaler)
# ============================================================
print("\n" + "=" * 60)
print("【步骤 6】特征标准化")

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 保存特征名（标准化后为 numpy array，后续需要列名时可用）
feature_names = X_train.columns.tolist()

print(f"  训练集均值范围: [{X_train_scaled.min():.4f}, {X_train_scaled.max():.4f}]")
print(f"  测试集均值范围: [{X_test_scaled.min():.4f}, {X_test_scaled.max():.4f}]")

# ============================================================
# 8. SMOTE 处理样本不平衡（仅对训练集）
# ============================================================
print("\n" + "=" * 60)
print("【步骤 7】SMOTE 样本平衡处理")

from imblearn.over_sampling import SMOTE

train_before_0 = (y_train == 0).sum()
train_before_1 = (y_train == 1).sum()
print(f"  SMOTE 前训练集分布:")
print(f"    未违约 (0): {train_before_0}  ({train_before_0/len(y_train)*100:.1f}%)")
print(f"    违约   (1): {train_before_1}  ({train_before_1/len(y_train)*100:.1f}%)")
print(f"    不平衡比例: {train_before_0/train_before_1:.2f}:1")

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

train_after_0 = (y_train_resampled == 0).sum()
train_after_1 = (y_train_resampled == 1).sum()
print(f"\n  SMOTE 后训练集分布:")
print(f"    未违约 (0): {train_after_0}  ({train_after_0/len(y_train_resampled)*100:.1f}%)")
print(f"    违约   (1): {train_after_1}  ({train_after_1/len(y_train_resampled)*100:.1f}%)")
print(f"    平衡比例: {train_after_0/train_after_1:.2f}:1")
print(f"    新增合成样本: {train_after_1 - train_before_1}")

# ============================================================
# 9. 汇总打印 & 持久化保存
# ============================================================
print("\n" + "=" * 60)
print("【汇总】数据处理全流程维度变化")
print("=" * 60)
print(f"  原始数据集:                 {df_before_encoding + len(noise_cols) + 1} 列 (含 ID + 噪声 + 标签)")
print(f"  剔除噪声特征后:             {df_before_encoding} 列 (含标签)")
print(f"  One-Hot 编码后:             {df_after_encoding} 列 (含标签)")
print(f"  最终特征数 (X):             {len(feature_names)}")
print(f"  训练集 SMOTE 前:            {X_train_scaled.shape[0]} 样本")
print(f"  训练集 SMOTE 后:            {X_train_resampled.shape[0]} 样本")
print(f"  测试集 (不变):              {X_test_scaled.shape[0]} 样本")
print(f"  正负比 (SMOTE 前):          {train_before_0/train_before_1:.2f}:1")
print(f"  正负比 (SMOTE 后):          {train_after_0/train_after_1:.2f}:1")

# 持久化保存为 .npz 文件
npz_path = f"{DATA_DIR}\\processed_data.npz"
np.savez(
    npz_path,
    X_train_resampled=X_train_resampled,
    X_test=X_test_scaled,
    y_train_resampled=y_train_resampled,
    y_test=y_test.values,
    feature_names=np.array(feature_names, dtype=object),
)
print(f"\n  处理后的数据已保存: {npz_path}")

# 同时保存标准化器，供后续使用
import joblib
scaler_path = f"{DATA_DIR}\\scaler.pkl"
joblib.dump(scaler, scaler_path)
print(f"  StandardScaler 已保存: {scaler_path}")

print("\n" + "=" * 60)
print("[DONE] 数据清洗与特征工程全部完成！")
print("=" * 60)
