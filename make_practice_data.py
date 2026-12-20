"""
Creates the PRACTICE version of the Kaggle "Customer Shopping Trends" dataset.

Why: the original Kaggle file is already clean (0 missing values, 0 duplicates), so there is
nothing to clean in Section 1. The instructor's own practice file was also built by
*intentionally adding* missing values and duplicate rows. We do the same, in a reproducible way
(fixed random seed), and we keep the original Kaggle file untouched.

Input : shopping_trends.csv                    (original Kaggle file, never modified)
Output: customer_shopping_raw_practice.csv     (same data + intentionally added problems)
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(42)

df = pd.read_csv(HERE / "shopping_trends.csv")
n = len(df)

# 1) Age: some missing values and some invalid text ("unknown")
df["Age"] = df["Age"].astype(object)
idx = rng.permutation(n)
df.loc[idx[:60], "Age"] = np.nan
df.loc[idx[60:90], "Age"] = "unknown"

# 2) Review Rating: some missing values
df.loc[rng.choice(n, 50, replace=False), "Review Rating"] = np.nan

# 3) Purchase Amount (USD): a few missing values (this is the prediction target later)
df["Purchase Amount (USD)"] = df["Purchase Amount (USD)"].astype(float)
df.loc[rng.choice(n, 15, replace=False), "Purchase Amount (USD)"] = np.nan

# 4) Gender: inconsistent writing (spaces / upper / lower case)
g = rng.choice(n, 300, replace=False)
variants = {"Male": [" male ", "MALE", "male"], "Female": ["female ", "FEMALE", " female"]}
for i in g:
    df.loc[i, "Gender"] = rng.choice(variants[df.loc[i, "Gender"]])

# 5) Duplicate rows: 80 exact copies of random rows, mixed in at random positions
dups = df.sample(80, random_state=42)
df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv(HERE / "customer_shopping_raw_practice.csv", index=False)
print("saved", df.shape)
print(df.isna().sum()[lambda s: s > 0])
print("duplicates:", df.duplicated().sum())
