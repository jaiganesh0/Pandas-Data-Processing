"""Day 2 - Task 1: Pandas Data Pre-processing"""

# %% [markdown]
# # Day 2 - Task 1: Pandas Data Pre-processing
# **Goal:** pre-process tabular training data - clean outliers, encode categorical features and split the dataset (train / validation / test).
#
# The raw data is a synthetic *loan applicants* table created with a fixed seed. Missing values, duplicates, impossible ages, inconsistent text and income outliers were injected on purpose so that every cleaning step has something to fix.

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# %% [markdown]
# ## Step 0 - Create the raw (messy) dataset

# %%
rng = np.random.default_rng(7)
n = 600
age = rng.integers(21, 66, n).astype(float)
income = np.round(rng.normal(55000, 15000, n).clip(15000, None), 0)
credit = np.round(rng.normal(680, 70, n).clip(300, 850), 0)
loan = np.round(income * rng.uniform(0.2, 1.2, n), -2)
employment = rng.choice(["Salaried", "Self-Employed", "Business", "Unemployed"], n, p=[.5, .2, .2, .1])
education = rng.choice(["High School", "Graduate", "Postgraduate"], n, p=[.25, .55, .2])
city = rng.choice(["Chennai", "Madurai", "Coimbatore", "Trichy"], n)
score = 2.5 * (loan / income) - (credit - 600) / 80 + 1.2 * (employment == "Unemployed") - 2.0
defaulted = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

df = pd.DataFrame({"age": age, "income": income, "credit_score": credit, "loan_amount": loan,
                   "employment": employment, "education": education, "city": city, "defaulted": defaulted})

# ---- inject realistic mess ----
for col, k in [("income", 40), ("credit_score", 30), ("employment", 25), ("age", 20)]:
    df.loc[rng.choice(n, k, replace=False), col] = np.nan
idx = rng.choice(n, 12, replace=False)
df.loc[idx, "income"] = df.loc[idx, "income"] * rng.uniform(6, 12, 12)      # income outliers
idx = rng.choice(n, 8, replace=False)
df.loc[idx, "loan_amount"] = df.loc[idx, "loan_amount"] * 5                 # loan outliers
df.loc[rng.choice(n, 5, replace=False), "age"] = [150, 999, -4, 0, 210]     # impossible ages
m = rng.random(n) < 0.15
df.loc[m, "employment"] = df.loc[m, "employment"].str.upper()               # inconsistent case
m = rng.random(n) < 0.10
df.loc[m, "city"] = " " + df.loc[m, "city"] + " "                           # stray spaces
df = pd.concat([df, df.sample(18, random_state=1)], ignore_index=True)      # duplicate rows

df.to_csv("data/raw_training_data.csv", index=False)
print("Raw file saved ->", "data/raw_training_data.csv", "| shape:", df.shape)

# %% [markdown]
# ## Step 1 - Inspect the raw data

# %%
raw = pd.read_csv("data/raw_training_data.csv")
print("Shape:", raw.shape)
print("\nMissing values per column:\n", raw.isna().sum())
print("\nDuplicate rows:", raw.duplicated().sum())
raw.head(6)

# %%
raw.describe().round(1)

# %% [markdown]
# ## Step 2 - Clean: duplicates, text consistency, impossible values

# %%
df = raw.copy()

# 1. remove exact duplicate rows
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {before - len(df)} duplicate rows -> {len(df)} rows left")

# 2. make text consistent (strip spaces, same capitalisation)
for col in ["employment", "education", "city"]:
    df[col] = df[col].str.strip().str.title()
print("\nEmployment values after cleaning:\n", df["employment"].value_counts(dropna=False))

# 3. impossible ages -> treat as missing
bad_age = df["age"].notna() & ~df["age"].between(18, 100)
print("\nInvalid ages found:", int(bad_age.sum()), "->", df.loc[bad_age, "age"].tolist())
df.loc[bad_age, "age"] = np.nan

# 4. missing categories get an explicit label
df["employment"] = df["employment"].fillna("Unknown")
print("\nMissing values now:\n", df.isna().sum())

# %% [markdown]
# ## Step 3 - Encode categorical features

# %%
# ordinal encoding (education has a natural order)
edu_order = {"High School": 0, "Graduate": 1, "Postgraduate": 2}
df["education"] = df["education"].map(edu_order)

# one-hot encoding for nominal columns
df = pd.get_dummies(df, columns=["employment", "city"], drop_first=True, dtype=int)
print("Columns after encoding:\n", df.columns.tolist())
df.head(4)

# %% [markdown]
# ## Step 4 - Split into train / validation / test (70 / 15 / 15, stratified)

# %%
X = df.drop(columns="defaulted")
y = df["defaulted"]

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

for name, part, target in [("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)]:
    print(f"{name:10s} rows = {len(part):4d} | default rate = {target.mean():.3f}")

# %% [markdown]
# ## Step 5 - Impute, cap outliers (IQR rule) and scale using TRAIN statistics only (no data leakage)

# %%
num_cols = ["age", "income", "credit_score", "loan_amount"]

# median imputation (median learned from the training set)
medians = X_train[num_cols].median()
for part in (X_train, X_val, X_test):
    part[num_cols] = part[num_cols].fillna(medians)

# IQR outlier bounds learned from the training set
q1, q3 = X_train[num_cols].quantile(0.25), X_train[num_cols].quantile(0.75)
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outliers = ((X_train[num_cols] < lower) | (X_train[num_cols] > upper)).sum()
print("Outliers found in TRAIN per column (IQR rule):\n", outliers)

before_cap = X_train[["income", "loan_amount"]].copy()
for part in (X_train, X_val, X_test):
    for c in num_cols:
        part[c] = part[c].clip(lower[c], upper[c])
print("\nMax income before capping:", int(before_cap["income"].max()), "| after capping:", int(X_train["income"].max()))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col in zip(axes, ["income", "loan_amount"]):
    ax.boxplot([before_cap[col], X_train[col]])
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["before capping", "after capping"])
    ax.set_title(f"{col}: outliers handled with the IQR rule")
plt.tight_layout()
plt.savefig("charts/outliers_before_after.png", dpi=150)
plt.show()

# %%
scaler = StandardScaler().fit(X_train[num_cols])
for part in (X_train, X_val, X_test):
    part[num_cols] = scaler.transform(part[num_cols])

print("Scaled TRAIN means :", (X_train[num_cols].mean().round(3) + 0.0).to_dict())
print("Scaled TRAIN stds  :", X_train[num_cols].std().round(3).to_dict())

# %% [markdown]
# ## Step 6 - Save the processed datasets

# %%
os.makedirs("data/processed", exist_ok=True)
for name, Xp, yp in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
    out = Xp.copy()
    out["defaulted"] = yp
    out.to_csv(f"data/processed/{name}.csv", index=False)

print("Files saved:", sorted(os.listdir("data/processed")))
print("NaN values left:", int(X_train.isna().sum().sum() + X_val.isna().sum().sum() + X_test.isna().sum().sum()))
print("Final feature count:", X_train.shape[1])
X_train.head(4).round(3)

# %% [markdown]
# ## Summary
# Duplicates removed, text normalised, impossible ages fixed, missing values imputed, outliers capped with the IQR rule, categorical columns encoded (ordinal + one-hot), numeric columns scaled and the data split 70/15/15 with stratification. Imputation, capping and scaling statistics come from the training set only, which prevents data leakage.
