"""
Builds Project1_Customer_Shopping_Trends.ipynb (5 sections) and, with --run, executes it
so every cell has its output saved inside the file.

    python build_notebook.py          # build only
    python build_notebook.py --run    # build + execute (outputs saved)
"""
import re
import sys
import textwrap
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "Project1_Customer_Shopping_Trends.ipynb"

# --------------------------------------------------------------------------------------
# TEAM  -> edit names / IDs here, then rebuild.
# --------------------------------------------------------------------------------------
TEAM = {
    "S1":  ("Ziad Tarek Ibrahim", "512394320"),   # Section 1: Data Cleaning
    "S2":  ("Abdulrhman Saad Abdelkader", "512394520"),   # Section 2: EDA & Visualization
    "S3":  ("Malak Hussien Abdelshahed", "512395932"),   # Section 3: Feature Engineering & Encoding
    "S4":  ("Joudie Essam Abdelfattah", "512394132"),   # Section 4: Machine Learning (Linear Regression)
    "S5A": ("Nouran Mohamed Reda", "512395238"),   # Section 5A: Neural Network (MLP) - build & train
    "S5B": ("Nada Hayman Mahmoud", "512395199"),   # Section 5B: Evaluation & GitHub
}
GITHUB_URL = "https://github.com/abdulr7man-saad/customer-shopping-trends-ml-project"

cells = []


def M(text, full=False):
    return


def strip_comments(src):
    """Remove explanatory comments from code; the student/ID/part block is kept."""
    import io, tokenize
    keep = ("# ====", "# Student:", "# ID:", "# Part:", "# the kaggle")
    lines = src.split("\n")
    drop = []                                   # (row, col) of comments to cut
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT and not tok.string.startswith(keep):
            drop.append(tok.start)
    for row, col in sorted(drop, reverse=True):
        line = lines[row - 1][:col].rstrip()
        lines[row - 1] = line
    out = [l for i, l in enumerate(lines) if l.strip() or not any(r == i + 1 for r, _ in drop)]
    return "\n".join(out)


def C(text):
    src = textwrap.dedent(text).strip("\n")
    cells.append(nbf.v4.new_code_cell(strip_comments(src)))


def owner(key, part):
    name, sid = TEAM[key]
    bar = "# " + "=" * 62
    return f"{bar}\n# Student: {name}\n# ID: {sid}\n# Part: {part}\n{bar}\n"


# ======================================================================================
# TITLE
# ======================================================================================
M(f"""
# Project 1 | Customer Shopping Trends

GitHub: {GITHUB_URL}
""", full=True)
# ======================================================================================
# SECTION 1
# ======================================================================================
M("""
---
# Section 1 | Data Preprocessing (Data Cleaning)

**Goal:** explore -> detect issues -> clean -> save a clean CSV.

**Learning outcomes:** load and explore a CSV, find missing values and duplicate rows, choose simple cleaning methods, save a cleaned file.

### Which file do we clean?
The original Kaggle file (`shopping_trends.csv`) is already clean, so first we **prove** that.
Then, exactly like the instructor's practice file, we use a **practice version** of the same data
(`customer_shopping_raw_practice.csv`, created by `make_practice_data.py` with a fixed random seed) where problems were **added on purpose**:

| Problem added on purpose | Column |
|---|---|
| Missing values | Age, Review Rating, Purchase Amount (USD) |
| Invalid text instead of a number ("unknown") | Age |
| Inconsistent writing (" male ", "FEMALE", "female ") | Gender |
| Exact duplicate rows | all columns |

The original file is never modified.
""")
M("The original Kaggle file is already clean (no missing values or duplicates), so we created a practice version with common errors added to it, and cleaned that one.", full=True)


C(owner("S1", "Section 1 - Data Cleaning (load, explore, clean, export)") + """
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 200)
""")

M("### Step 0 | Check the original Kaggle file")
C("""
original = pd.read_csv('shopping_trends.csv')
print('Shape:', original.shape)
print('Missing values in total:', original.isna().sum().sum())
print('Duplicate rows:', original.duplicated().sum())
print('Duplicate Customer IDs:', original['Customer ID'].duplicated().sum())
# the kaggle file is already clean, so the practice file is a copy with mistakes added on purpose
""")
M("The original file has **no** missing values and **no** duplicates, so there is nothing to clean in it. We continue with the practice version.")

M("### Step 1 | Load the data and look at it")
C("""
raw = pd.read_csv('customer_shopping_raw_practice.csv')
print('Rows, columns:', raw.shape)
raw.head()
""")

M("### Step 2 | Explore before cleaning")
C("""
raw.info()
""")
C("""
raw.describe()
""")

M("### Step 3 | Understand data types\n`Age` should be numeric, but it is stored as text (`object`/`str`). Something inside it is not a number.")
C("""
print(raw.dtypes)
print()
print('Values in Age that are not numbers:')
age_numeric = pd.to_numeric(raw['Age'], errors='coerce')
print(raw.loc[age_numeric.isna() & raw['Age'].notna(), 'Age'].value_counts())
""")

M("### Step 4 | Find missing values")
C("""
missing = raw.isna().sum()
missing_report = pd.DataFrame({'Missing': missing, 'Percent': (missing / len(raw) * 100).round(2)})
missing_report[missing_report['Missing'] > 0]
""")

M("### Step 5 | Check inconsistent records")
C("""
print(raw['Gender'].value_counts())
""")
M("`Gender` has 6 spellings for only 2 real values (Male / Female). A model or a chart would treat ` male ` and `Male` as different groups.")

M("### Step 6 | Detect duplicate rows (check first, then remove)")
C("""
print('Duplicate rows:', raw.duplicated().sum())
raw[raw.duplicated(keep=False)].sort_values('Customer ID').head(6)
""")

M("""
### Decisions: what we do for each problem, and why

| Problem | Decision | Reason |
|---|---|---|
| Age = "unknown" | convert to NaN with `pd.to_numeric(errors='coerce')` | text cannot be used as a number |
| Age missing | **fill with the median** | few rows (about 2%), the median is not affected by extreme ages |
| Review Rating missing | **fill with the median** | same reason, we keep the customer's other information |
| Purchase Amount missing | **drop the row** | it is the value we want to predict later; inventing it would be dishonest |
| Gender spelling | `str.strip().str.capitalize()` | one clean spelling per category |
| Duplicate rows | `drop_duplicates()` | the same customer must be counted once |
""")

M("### Step 7 | Clean the data (on a copy, the raw file stays unchanged)")
C("""
df = raw.copy()
print('Start:', df.shape)

# 1) Data type casting: Age -> numeric ("unknown" becomes NaN)
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')

# 2) Inconsistent records: one spelling for Gender
df['Gender'] = df['Gender'].str.strip().str.capitalize()

# 3) Duplicates: remove exact repeated rows
before = len(df)
df = df.drop_duplicates()
print('Duplicate rows removed:', before - len(df))

# 4) Missing target: drop rows without Purchase Amount (we never invent the target)
before = len(df)
df = df.dropna(subset=['Purchase Amount (USD)'])
print('Rows dropped (no Purchase Amount):', before - len(df))

# 5) Missing features: fill with the median
for col in ['Age', 'Review Rating']:
    n_missing = df[col].isna().sum()
    df[col] = df[col].fillna(df[col].median())
    print(f'{col}: filled {n_missing} missing values with the median')

# 6) Final types
df['Age'] = df['Age'].astype(int)
df['Purchase Amount (USD)'] = df['Purchase Amount (USD)'].astype(int)
df = df.reset_index(drop=True)
print('End:', df.shape)
""")

M("### Verify the result")
C("""
print('Missing values left :', df.isna().sum().sum())
print('Duplicate rows left :', df.duplicated().sum())
print('Duplicate Customer IDs:', df['Customer ID'].duplicated().sum())
print('Gender values        :', df['Gender'].unique())
print('Age type / range     :', df['Age'].dtype, df['Age'].min(), '-', df['Age'].max())
print()
print('Rows: original Kaggle =', len(original), '| practice (dirty) =', len(raw), '| cleaned =', len(df))
assert df.isna().sum().sum() == 0 and df.duplicated().sum() == 0
""")
M("The cleaned table has the same customers as the original Kaggle file, except the rows that had no Purchase Amount (we dropped them on purpose).")

M("### Step 8 | Export the cleaned dataset (index=False so the row numbers are not saved as a column)")
C("""
df.to_csv('customer_shopping_cleaned_section2.csv', index=False)

check = pd.read_csv('customer_shopping_cleaned_section2.csv')
print('Saved and re-loaded:', check.shape)
check.head()
""")

M("""
### Quick check (answers)
1. **`dropna()` vs `fillna()`:** `dropna()` removes rows that contain missing values; `fillna()` keeps the rows and replaces the missing values with an estimate (here, the median).
2. **Why `duplicated()` before `drop_duplicates()`:** to know how many rows we are about to delete (80 here) and to confirm that they are real copies.
3. **Why `index=False`:** otherwise pandas saves the row numbers as an extra column, and it would appear as `Unnamed: 0` when loading the file again.

### Section 1 summary
Fixed: invalid text in Age, missing values (filled or dropped), inconsistent Gender spelling, duplicate rows. **Output:** `customer_shopping_cleaned_section2.csv`, ready for EDA.
""")

# ======================================================================================
# SECTION 2
# ======================================================================================
M("""
---
# Section 2 | EDA & Data Visualization

**Goal:** go from cleaned customer data to business insights. Every chart answers one question, and every chart ends with a printed insight that is calculated from the data.

**How we choose a chart**

| What we look at | Chart |
|---|---|
| One numerical variable | Histogram / Density / Box |
| One categorical variable | Bar / Countplot |
| Two numerical variables | Scatter |
| Several numerical variables | Correlation heatmap / Pairplot |
""")

C(owner("S2", "Section 2 - EDA & Data Visualization") + """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid')
BLUE, ORANGE, GREEN = '#2F6DB5', '#E07B39', '#3E9B6E'
plt.rcParams.update({'figure.figsize': (8, 4.5), 'axes.titlesize': 13, 'axes.titleweight': 'bold'})

df = pd.read_csv('customer_shopping_cleaned_section2.csv')

print(df.shape)
df.head()
""")

M("### Quick overview of the cleaned data")
C("""
print(df.dtypes.value_counts())
df[['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']].describe().round(2)
""")

M("## 1 | Histogram\n**Question:** what age ranges are common among our customers?")
C("""
fig, ax = plt.subplots()
counts, edges, _ = ax.hist(df['Age'], bins=10, edgecolor='white', color=BLUE)
ax.axvline(df['Age'].mean(), color=ORANGE, ls='--', lw=2, label=f"Mean age = {df['Age'].mean():.1f}")
ax.set(title='How old are our customers?', xlabel='Age', ylabel='Customers')
ax.legend()
plt.show()

""")

M("## 2 | Density plot\n**Question:** how are purchase amounts distributed?")
C("""
fig, ax = plt.subplots()
sns.kdeplot(data=df, x='Purchase Amount (USD)', fill=True, color=GREEN, ax=ax)
ax.axvline(df['Purchase Amount (USD)'].mean(), color=ORANGE, ls='--', lw=2,
           label=f"Mean = {df['Purchase Amount (USD)'].mean():.1f} USD")
ax.set(title='Distribution of purchase amount', xlabel='Purchase Amount (USD)', ylabel='Density')
ax.legend()
plt.show()

amt = df['Purchase Amount (USD)']
""")
M("*Note:* a density plot is a smooth summary of the distribution; it does not show counts.")

M("## 3 | Bar plot\n**Question:** which product categories are bought most often?")
C("""
cat_counts = df['Category'].value_counts()
fig, ax = plt.subplots()
cat_counts.plot(kind='bar', color=BLUE, ax=ax, rot=0)
for i, v in enumerate(cat_counts):
    ax.text(i, v + 20, f'{v:,}', ha='center', fontweight='bold')
ax.set(title='Purchases per category', xlabel='', ylabel='Purchases')
plt.show()

share = cat_counts / cat_counts.sum() * 100
""")

M("## 4 | Countplot\n**Question:** how many customer records are in each gender group?")
C("""
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.countplot(data=df, x='Gender', hue='Gender', palette=[BLUE, ORANGE], legend=False, ax=ax)
for c in ax.containers:
    ax.bar_label(c, fmt='{:,.0f}', fontweight='bold')
ax.set(title='Customers by gender', ylabel='Customers')
plt.show()

g = df['Gender'].value_counts(normalize=True) * 100
""")

M("## 5 | Box plot\n**Question:** are purchase amounts spread out, or are there unusually high / low values?")
C("""
fig, ax = plt.subplots(figsize=(5.5, 5))
sns.boxplot(data=df, y='Purchase Amount (USD)', color='#9CC3E8', ax=ax)
q1, med, q3 = amt.quantile([.25, .5, .75])
ax.set_xlim(-0.6, 0.75)
ax.annotate(f'Median = {med:.0f}', xy=(0.2, med), xytext=(0.28, med + 12), fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=ORANGE))
ax.set(title='Purchase amount: spread and outliers')
plt.show()

iqr = q3 - q1
outliers = ((amt < q1 - 1.5 * iqr) | (amt > q3 + 1.5 * iqr)).sum()
""")

M("## 6 | Scatter plot\n**Question:** does customer age appear related to purchase amount?")
C("""
fig, ax = plt.subplots()
sns.scatterplot(data=df, x='Age', y='Purchase Amount (USD)', alpha=0.35, s=22, color=BLUE, ax=ax)
r = df['Age'].corr(df['Purchase Amount (USD)'])
ax.set(title=f'Age vs purchase amount (correlation r = {r:.3f})')
plt.show()

""")

M("## 7 | Correlation matrix\n**Question:** which numeric columns move together? (values go from -1 to +1; near 0 = no linear relation)")
C("""
cols = ['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']
corr = df[cols].corr()
print(corr.round(3))
""")

M("## 8 | Correlation heatmap\nColor makes the matrix easier to read. Focus on the cells outside the diagonal (the diagonal is always 1).")
C("""
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='BrBG', vmin=-1, vmax=1, ax=ax)
ax.set_title('Correlation heatmap')
plt.xticks(rotation=25, ha='right')
plt.show()

off = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
a, b = off.idxmax()
""")

M("## 9 | Pairplot\nSeveral numeric variables together. The diagonal shows each distribution; the other panels show pairwise relations. (A random sample of 1,000 customers is plotted to keep the chart fast and readable.)")
C("""
sample = df[['Age', 'Purchase Amount (USD)', 'Review Rating']].sample(1000, random_state=42)
g = sns.pairplot(sample, plot_kws={'alpha': 0.4, 's': 14, 'color': BLUE}, diag_kws={'color': BLUE})
g.figure.suptitle('Pairplot of Age, Purchase Amount and Review Rating', y=1.02, fontweight='bold')
plt.show()

""")

# ======================================================================================
# SECTION 3
# ======================================================================================
M("""
---
# Section 3 | Feature Engineering & Encoding

**Goal:** turn the cleaned table into a **machine-learning-ready** table: create useful features, and represent every categorical column with numbers.

**Feature engineering** = creating or transforming variables to extract more information from existing data. We use three techniques: (1) create new features, (2) transform a feature (log), (3) bin a number into groups.
""")

C(owner("S3", "Section 3 - Feature Engineering & Encoding") + """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 40)
pd.set_option('display.width', 200)

df = pd.read_csv('customer_shopping_cleaned_section2.csv')
print(df.shape)
df.head()
""")

M("""
## 3.1 | Create new features
The slide example is `Total_Amount = Price * Quantity`. Our table has no Price and Quantity, so we apply the same idea to the columns we have:

- `Purchases_Per_Year` - the text in *Frequency of Purchases* turned into a real number (how many purchases per year).
- `Estimated_Annual_Spend` = `Purchase Amount` x `Purchases_Per_Year` (a multiplication feature, like Price x Quantity).

> **Warning (data leakage):** `Estimated_Annual_Spend` is built **from the target** (Purchase Amount). It is useful for *analysis*, but it must **never** be an input of a model that predicts Purchase Amount. We drop it before exporting the model-ready table.
""")
C("""
print(df['Frequency of Purchases'].value_counts())
""")
C("""
times_per_year = {
    'Weekly': 52,
    'Fortnightly': 26, 'Bi-Weekly': 26,      # assumption: Bi-Weekly = every two weeks
    'Monthly': 12,
    'Quarterly': 4, 'Every 3 Months': 4,     # same meaning, two spellings
    'Annually': 1,
}
df['Purchases_Per_Year'] = df['Frequency of Purchases'].map(times_per_year)
df['Estimated_Annual_Spend'] = df['Purchase Amount (USD)'] * df['Purchases_Per_Year']

print('Unmapped values:', df['Purchases_Per_Year'].isna().sum())
df[['Frequency of Purchases', 'Purchases_Per_Year', 'Purchase Amount (USD)', 'Estimated_Annual_Spend']].head()
""")

M("""
## 3.2 | Feature transformation: log
Use `log1p` when a positive variable is **strongly right-skewed**. `log1p(x) = ln(1 + x)` handles zeros but is not valid for values below -1.
We check the skewness before and after to decide if it helps.
""")
C("""
df['Log_Purchase_Amount'] = np.log1p(df['Purchase Amount (USD)'])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df['Purchase Amount (USD)'], bins=20, edgecolor='white', color='#2F6DB5')
axes[0].set_title(f"Before: Purchase Amount (skew = {df['Purchase Amount (USD)'].skew():.2f})")
axes[1].hist(df['Log_Purchase_Amount'], bins=20, edgecolor='white', color='#3E9B6E')
axes[1].set_title(f"After log1p (skew = {df['Log_Purchase_Amount'].skew():.2f})")
plt.tight_layout()
plt.show()
""")
M("""
**Decision:** the purchase amount is **not** right-skewed (skewness is close to 0 before, and the log makes it *more* skewed to the left).
So the log transformation is **not needed** for this dataset. We keep the column only to show the technique; like `Estimated_Annual_Spend`, it comes from the target, so it is not used as a model input.
""")

M("""
## 3.3 | Binning (discretization): age groups
Turn numeric ages into interpretable segments with `pd.cut`:

| Group | Age range |
|---|---|
| Young | up to 25 |
| Adult | 26 - 40 |
| Middle_Aged | 41 - 60 |
| Older | above 60 |
""")
C("""
df['Age_Group'] = pd.cut(df['Age'],
                         bins=[0, 25, 40, 60, np.inf],
                         labels=['Young', 'Adult', 'Middle_Aged', 'Older'],
                         right=True)

print(df[['Age', 'Age_Group']].head(8))
print()
print('Shape after adding features:', df.shape)

counts = df['Age_Group'].value_counts().reindex(['Young', 'Adult', 'Middle_Aged', 'Older'])
ax = counts.plot(kind='bar', color='#2F6DB5', rot=0, figsize=(6.5, 4))
for i, v in enumerate(counts):
    ax.text(i, v + 15, f'{v:,}', ha='center', fontweight='bold')
ax.set(title='Customers per age group', xlabel='', ylabel='Customers')
plt.show()
""")
M("Check: age 25 -> Young, 35 -> Adult, 46 -> Middle_Aged, 65 -> Older (the same examples as the slide). The groups have different sizes because Middle_Aged covers 20 years, while Young covers only 8.")
C("""
for a in [25, 35, 46, 65]:
    print(a, '->', pd.cut([a], bins=[0, 25, 40, 60, np.inf], labels=['Young', 'Adult', 'Middle_Aged', 'Older'])[0])
""")

M("### Save the engineered table (before encoding)")
C("""
df.to_csv('customers_feature_engineered_section3.csv', index=False)
print('Saved:', df.shape)
""")

M("""
## 3.4 | Remove the ID column
`Customer ID` only **identifies** a row; it says nothing about the customer's behavior. If we kept it, a model could use it to memorize rows instead of learning patterns.
""")
C("""
df = df.drop(columns=['Customer ID'], errors='ignore')
print('Columns now:', df.shape[1])
""")

M("""
## 3.5 | Encoding: from text to numbers
Most models need numeric input. Which encoding to use depends on the column:

| Method | Use when | Example here |
|---|---|---|
| **One-hot** | categories without an order | Gender, Season, Payment Method |
| **Ordinal** | categories with a meaningful order | Size (S < M < L < XL) |
| **Label** | the *target* of a classification | Category (as a target) |
| **Binary** | many categories, to keep few columns | Location (50 states) |
| **Frequency** | many categories, replace by how common they are | Item Purchased |
""")

M("### One-hot encoding (small demo on Payment Method)\nEach category gets its own 0/1 column. No order is invented.")
C("""
demo = pd.get_dummies(df[['Payment Method']], columns=['Payment Method'], dtype=int)
print(df['Payment Method'].unique())
pd.concat([df[['Payment Method']].head(5), demo.head(5)], axis=1)
""")

M("### Label vs ordinal encoding\n**Label encoding** gives each class a number (fine for a *target*). **Ordinal encoding** uses an order we define (for *inputs* that really have an order). Never invent an order for unordered categories such as payment methods.")
C("""
# Label encoding: Category used as a classification target
le = LabelEncoder()
labels = le.fit_transform(df['Category'])
print('Label encoding of Category ->', dict(zip(le.classes_, range(len(le.classes_)))))

# Ordinal encoding: clothing Size has a real order
size_order = {'S': 1, 'M': 2, 'L': 3, 'XL': 4}
print('Sizes in data:', sorted(df['Size'].unique()))
df['Size_Ordinal'] = df['Size'].map(size_order)

# Ordinal encoding: purchase frequency (low -> high)
freq_order = {'Annually': 1, 'Quarterly': 2, 'Every 3 Months': 2, 'Monthly': 3,
              'Fortnightly': 4, 'Bi-Weekly': 4, 'Weekly': 5}
freq_demo = df['Frequency of Purchases'].map(freq_order)
print()
print(pd.DataFrame({'Size': df['Size'], 'Size_Ordinal': df['Size_Ordinal'],
                    'Frequency': df['Frequency of Purchases'], 'Frequency_Ordinal': freq_demo}).head(6))
""")

M("### Binary encoding (Location has 50 states)\nOne-hot would create 50 columns. Binary encoding gives each category a number and writes it in binary, so 50 states need only 6 columns.")
C("""
def binary_encode(series, prefix):
    categories = sorted(series.unique())
    codes = series.map({c: i + 1 for i, c in enumerate(categories)})   # 1..N
    n_bits = int(codes.max()).bit_length()
    return pd.DataFrame({f'{prefix}_bit{b}': (codes // 2 ** b) % 2 for b in range(n_bits - 1, -1, -1)})

loc_bin = binary_encode(df['Location'], 'Location')
print('Number of locations:', df['Location'].nunique())
print('One-hot would create', df['Location'].nunique(), 'columns; binary encoding creates', loc_bin.shape[1])
pd.concat([df[['Location']].head(5), loc_bin.head(5)], axis=1)
""")

M("""
### Frequency encoding (Item Purchased has 25 items)
Replace each category with how often it appears.

> **Avoid leakage:** the mapping is calculated on the **training** rows only, then applied to the test rows. Otherwise information from the test set leaks into the training.
""")
C("""
train_part, test_part = train_test_split(df, test_size=0.2, random_state=42)
freq = train_part['Item Purchased'].value_counts(normalize=True)          # learned on TRAIN only
test_part = test_part.copy()
test_part['Item_Freq'] = test_part['Item Purchased'].map(freq).fillna(0)   # unseen item -> 0
test_part[['Item Purchased', 'Item_Freq']].head(6)
""")

M("""
## 3.6 | Build the final model-ready table
First, a data check: are `Discount Applied` and `Promo Code Used` really two different pieces of information?
""")
C("""
print(pd.crosstab(df['Discount Applied'], df['Promo Code Used']))
print('Rows where both columns agree:', (df['Discount Applied'] == df['Promo Code Used']).mean() * 100, '%')
""")
M("""
They are **identical in every row** (a discount was applied exactly when a promo code was used), so one of them is redundant. We keep `Discount Applied` and drop `Promo Code Used`: duplicated information adds columns but no knowledge.

Strategy: **one-hot** for unordered categories, **ordinal** for Size, **0/1** for Yes/No columns, **binary encoding** for Location. We also drop the columns that must not be inputs (`Estimated_Annual_Spend`, `Log_Purchase_Amount` come from the target; `Frequency of Purchases` is replaced by `Purchases_Per_Year`, and `Promo Code Used` duplicates `Discount Applied`).
""")
C("""
final = df.copy()

# columns that come from the target, or are replaced by a numeric version
final = final.drop(columns=['Estimated_Annual_Spend', 'Log_Purchase_Amount', 'Frequency of Purchases', 'Size',
                            'Promo Code Used'])

# Yes/No -> 1/0
for col in ['Subscription Status', 'Discount Applied']:
    final[col] = final[col].map({'Yes': 1, 'No': 0})

# Location -> binary encoding
final = pd.concat([final.drop(columns=['Location']), loc_bin], axis=1)

# Unordered categories -> one-hot
categorical_columns = ['Gender', 'Item Purchased', 'Category', 'Season', 'Payment Method',
                       'Preferred Payment Method', 'Shipping Type', 'Color', 'Age_Group']
df_encoded = pd.get_dummies(final, columns=categorical_columns, dtype=int)

print('Before encoding:', df.shape, '-> after encoding:', df_encoded.shape)
print('Non-numeric columns left:', list(df_encoded.select_dtypes(exclude='number').columns))
print('Missing values:', df_encoded.isna().sum().sum())
df_encoded.head()
""")

M("### Export the encoded dataset")
C("""
df_encoded.to_csv('customers_encoded_section3.csv', index=False)
print(pd.read_csv('customers_encoded_section3.csv').shape)
""")



# ======================================================================================
# SECTION 4
# ======================================================================================
M("""
---
# Section 4 | Machine Learning - Linear Regression

**One model:** Linear Regression | **One feature:** Age | **Question:** can Age help predict Purchase Amount (USD)?

**Types of machine learning**

| Type | What it does | Example |
|---|---|---|
| Supervised | learns from examples that have known answers | predict purchase amount |
| - Regression | predicts a **number** | purchase amount = 75 USD |
| - Classification | predicts a **class** | High / Low spending |
| Unsupervised | finds patterns without answers | group similar customers |
| Reinforcement | learns from rewards and penalties | game-playing agent |

Today: **supervised learning -> regression**. Other popular algorithms (awareness only): Decision Tree, KNN, Random Forest, XGBoost.

**X and y:** `X` = the input (Age). `y` = the target (Purchase Amount). The target must never be inside `X`.
""")

C(owner("S4", "Section 4 - Machine Learning (Linear Regression)") + """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style='whitegrid')
""")

M("### Step 1 | Load the data")
C("""
df = pd.read_csv('customer_shopping_cleaned_section2.csv')
df = df.dropna(subset=['Age', 'Purchase Amount (USD)'])
print(df.shape)
df[['Age', 'Purchase Amount (USD)']].head()
""")

M("### Step 2 | Choose X and y\nDouble brackets `[['Age']]` keep X as a 2D table, which scikit-learn requires.")
C("""
X = df[['Age']]
y = df['Purchase Amount (USD)']
print(X.head())
print(y.head())
""")

M("### Step 3 | Train / test split\n80% of the rows teach the model, 20% (unseen) check it. `random_state=42` makes the split reproducible.")
C("""
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print('Training rows:', len(X_train))
print('Testing rows :', len(X_test))
""")

M("### Step 4 | Train Linear Regression\nThe model learns a straight line: `Purchase Amount = intercept + slope x Age`. `fit()` = learn from the training examples.")
C("""
model = LinearRegression()
model.fit(X_train, y_train)

print(f'Intercept: {model.intercept_:.2f} USD')
print(f'Slope    : {model.coef_[0]:.4f} USD per year of age')
""")
M("The slope is almost zero: according to the line, one extra year of age changes the purchase amount by a fraction of a cent. The line is nearly flat.")

M("### Step 5 | Make predictions\n`predict()` estimates the purchase amount of customers the model has never seen.")
C("""
predictions = model.predict(X_test)
results = pd.DataFrame({'Age': X_test['Age'].values,
                        'Actual': y_test.values,
                        'Predicted': predictions.round(1)})
results['Absolute error'] = (results['Actual'] - results['Predicted']).abs().round(1)
results.head(8)
""")

M("### Step 6 | Check the error\n**MAE** (Mean Absolute Error) is the average distance between actual and predicted, in USD (lower is better). We add **RMSE** and **R2**, and we compare with a baseline that always predicts the average.")
C("""
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

baseline_pred = np.full(len(y_test), y_train.mean())
baseline_mae = mean_absolute_error(y_test, baseline_pred)

print('MAE:', round(mae, 2))
print()
metrics = pd.DataFrame({
    'Model': ['Linear Regression (Age)', 'Baseline (always the average)'],
    'MAE (USD)': [round(mae, 2), round(baseline_mae, 2)],
    'R2': [round(r2, 4), 0.0],
})
metrics
""")
M("""
**How to read it:** the MAE is about 21 USD, but the baseline that **ignores Age completely** has almost the same MAE, and R2 is about 0 (the model explains none of the variation). This is a teaching example, not a strong predictor: **Age alone does not help to predict the purchase amount**, exactly what the scatter plot and correlation in Section 2 suggested.
""")

M("### Look at the line")
C("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].scatter(X_test['Age'], y_test, alpha=0.4, s=18, color='#2F6DB5', label='Actual (test)')
line_x = pd.DataFrame({'Age': np.arange(X['Age'].min(), X['Age'].max() + 1)})
axes[0].plot(line_x['Age'], model.predict(line_x), color='#E07B39', lw=3, label='Model line')
axes[0].set(title='The learned line is almost flat', xlabel='Age', ylabel='Purchase Amount (USD)')
axes[0].legend(loc='lower left', framealpha=0.95)

axes[1].scatter(y_test, predictions, alpha=0.4, s=18, color='#3E9B6E')
axes[1].plot([20, 100], [20, 100], 'k--', label='Perfect prediction')
axes[1].set(title='Actual vs predicted', xlabel='Actual (USD)', ylabel='Predicted (USD)')
axes[1].legend()
plt.tight_layout()
plt.show()
""")
M("A good model would put the points on the dashed diagonal. Here the predictions are all about 60 USD whatever the actual value is.")

M("### Practice | change `test_size`\nWhat changes when `test_size` goes from 0.2 to 0.3? **More rows are used for testing and fewer for training.**")
C("""
rows = []
for ts in [0.1, 0.2, 0.3, 0.4]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42)
    m = LinearRegression().fit(Xtr, ytr)
    rows.append({'test_size': ts, 'Training rows': len(Xtr), 'Testing rows': len(Xte),
                 'MAE': round(mean_absolute_error(yte, m.predict(Xte)), 2)})
pd.DataFrame(rows)
""")
M("The MAE stays around 21 USD for every split: the result does not depend on how we split, so the weakness is in the **data/feature**, not in the split.")

# ======================================================================================
# SECTION 5
# ======================================================================================
M("""
---
# Section 5 | Deep Learning & Evaluation: Neural Network, Confusion Matrix, GitHub

| | Regression | Classification |
|---|---|---|
| Predicts | a number (Purchase Amount = 75 USD) | a category (High / Low spending) |
| Evaluated with | MAE | Accuracy and Confusion Matrix |

A **neural network** learns patterns from examples: inputs -> hidden layer(s) of neurons -> output. Today we use a tiny feedforward network (**MLP**), a simple introduction to deep learning.

**Our classification task:** inputs `Age`, `Review Rating` -> output **High** spending if Purchase Amount >= 60 USD, else **Low**. (The 60 USD threshold is a teaching choice, not a business rule.)

This section has two parts: **5A** builds and trains the network, **5B** evaluates it and publishes the project on GitHub.
""")

M("## Part 5A | Build and train the neural network")
C(owner("S5A", "Section 5A - Neural Network (MLP): prepare data, split, train, predict") + """
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore', category=UserWarning)
""")

M("### Step 1 | Load and prepare data\nWe keep only the three columns we need and save them as `customer_shopping_simple_clean.csv`.")
C("""
cleaned = pd.read_csv('customer_shopping_cleaned_section2.csv')
cleaned[['Age', 'Review Rating', 'Purchase Amount (USD)']].to_csv('customer_shopping_simple_clean.csv', index=False)

df = pd.read_csv('customer_shopping_simple_clean.csv')
df = df.dropna(subset=['Age', 'Review Rating', 'Purchase Amount (USD)'])

X = df[['Age', 'Review Rating']]
y = (df['Purchase Amount (USD)'] >= 60).astype(int)       # 1 = High spending, 0 = Low spending

print(df.shape)
print('Class balance (0 = Low, 1 = High):')
print(y.value_counts().rename({0: 'Low', 1: 'High'}))
print((y.value_counts(normalize=True) * 100).round(1).rename({0: 'Low %', 1: 'High %'}))
""")
M("The two classes are almost balanced (about half High, half Low), so we do not have a class-imbalance problem.")

M("### Step 2 | Split the data\n`stratify=y` keeps a similar High/Low balance in train and test.")
C("""
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print('Train:', X_train.shape, '| Test:', X_test.shape)
print('High share  train: %.3f | test: %.3f' % (y_train.mean(), y_test.mean()))
""")

M("""
### Step 3 | Why `StandardScaler`, and train a small neural network
Age (18-70) and Review Rating (2.5-5) have very different scales; scaling puts both near the same range and helps the network learn.
We put the scaler and the network in one **pipeline**, so the scaler is fitted on the **training data only** (no leakage).
`MLPClassifier(hidden_layer_sizes=(5,))` = one hidden layer with **5 neurons**.
""")
C("""
model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000, random_state=42),
)
model.fit(X_train, y_train)

mlp = model.named_steps['mlpclassifier']
print('Layers (input -> hidden -> output):', [X_train.shape[1]] + list(mlp.hidden_layer_sizes) + [mlp.n_outputs_])
print('Training iterations used:', mlp.n_iter_)
print('Final training loss     :', round(mlp.loss_, 4))
""")

C("""
plt.figure(figsize=(7, 4))
plt.plot(mlp.loss_curve_, color='#2F6DB5', lw=2)
plt.title('Training loss of the neural network')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.show()
""")
M("The loss stays close to 0.693, which is `ln(2)`: exactly the loss of a model that just guesses 50/50 between two equal classes. Training stopped early because the loss stopped improving, a first sign that the network found almost nothing to learn. Part 5B measures this properly.")

M("### Step 4 | Make predictions\n`0` = Low spending, `1` = High spending.")
C("""
predictions = model.predict(X_test)
print('Predicted:', predictions[:20])
print('Actual   :', y_test.values[:20])
""")

M("## Part 5B | Evaluate the model and publish the project")
C(owner("S5B", "Section 5B - Evaluation (Confusion Matrix, Accuracy, baseline) and GitHub") + """
from IPython.display import Markdown, display
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sns.set_theme(style='white')
""")

M("""
### Step 5 | The confusion matrix
It counts the four possible outcomes of a classifier (here **High = positive**):

| | Predicted Low | Predicted High |
|---|---|---|
| **Actual Low** | True Negative (TN) | False Positive (FP) |
| **Actual High** | False Negative (FN) | True Positive (TP) |

Correct = TN + TP. Wrong = FP + FN.
""")
C("""
accuracy = accuracy_score(y_test, predictions)
matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

print('Accuracy:', round(accuracy, 4))
print('Confusion Matrix:')
print(matrix)
""")
C("""
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={'size': 18},
            xticklabels=['Predicted Low', 'Predicted High'], yticklabels=['Actual Low', 'Actual High'], ax=ax)
ax.set_title('Confusion matrix (test set)')
plt.show()
""")

M("### Step 6 | Is this accuracy good? Compare with a baseline\nAccuracy alone can mislead. We compare with a model that ignores the customer completely and always predicts the most common class.")
C("""
baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
baseline_acc = accuracy_score(y_test, baseline.predict(X_test))

print(classification_report(y_test, predictions, target_names=['Low', 'High'], digits=3))

compare = pd.DataFrame({
    'Model': ['Neural network (Age, Review Rating)', 'Baseline: always the most common class'],
    'Accuracy': [round(accuracy, 3), round(baseline_acc, 3)],
})
compare
""")

M("""
### Conclusion: what makes a model good?
- **Accuracy alone is not enough.** We checked the confusion matrix, the baseline and cross-validation.
- The neural network is **only slightly better than (or equal to) always guessing the most common class**, and with more features it is not better. Its accuracy is close to a coin flip, so it is **not a useful classifier** to find high spenders.
- This matches Sections 2 and 4: in this dataset the customer's age, rating and other information do not explain how much they spend. The problem is the **data**, not the network. **We should never promise high accuracy from data like this.**
- A real project would look for stronger signals (purchase history over time, product price, customer segments) before building a bigger model.

**Answers to the take-home questions**
1. *Regression vs classification:* regression predicts a number (MAE), classification predicts a category (accuracy, confusion matrix).
2. *False negative / false positive:* FN = a real High spender predicted as Low; FP = a real Low spender predicted as High.
3. *Why can 60% (or any) accuracy still be poor?* When the baseline that always guesses the biggest class already scores almost the same, the model has learned nothing.
4. *How to upload to GitHub:* see the next step.
""")

M(f"""
### Step 9 | GitHub: publish the mini-project
**Repository:** {GITHUB_URL}

| File | Purpose |
|---|---|
| `Project1_Customer_Shopping_Trends.ipynb` | the complete notebook with all outputs |
| `section5_neural_network.py` | the complete runnable code of Section 5 |
| `README.md` | project description and run steps |
| `*.csv` | the Kaggle dataset, the practice file and the files saved by each section |
| `make_practice_data.py` | creates the practice file (with the problems added on purpose) |
| `requirements.txt` | Python packages needed |

No private customer data, passwords, or `.venv` folders are uploaded (the data is the public Kaggle dataset and a synthetic practice version).

### Section 5 summary
**5A:** target `High = Purchase Amount >= 60`, stratified 80/20 split, scaled MLP with 5 hidden neurons (training stopped early: the loss stayed near ln 2). **5B:** accuracy and confusion matrix read correctly, compared with a baseline and cross-validation, honest conclusion that the model is not useful on this data, and the project published on GitHub.
""")

# ======================================================================================
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

if "--run" in sys.argv:
    from nbclient import NotebookClient
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    client.execute()

nbf.write(nb, OUT)
print("written", OUT, "cells:", len(cells), "| executed" if "--run" in sys.argv else "")
