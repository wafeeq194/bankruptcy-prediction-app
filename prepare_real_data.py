"""
prepare_real_data.py
---------------------
Converts the REAL downloaded "Taiwanese Bankruptcy Prediction" CSV
(from UCI or Kaggle) into the format app.py / train_model.py expect,
and overwrites data/bankruptcy_data.csv with it.

Where to get the real file (pick one):
  - UCI (official):
    https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction
    -> click "Download" to get a .zip containing data.csv
  - Kaggle (same dataset, easier UI, needs a free account):
    https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction

Usage:
    python prepare_real_data.py path/to/downloaded_data.csv
"""

import sys

import pandas as pd

if len(sys.argv) != 2:
    print("Usage: python prepare_real_data.py path/to/downloaded_data.csv")
    sys.exit(1)

src_path = sys.argv[1]
df = pd.read_csv(src_path)

# The real file's columns have leading/trailing spaces and the target
# is called "Bankrupt?" — normalize both.
df.columns = [c.strip() for c in df.columns]

target_candidates = [c for c in df.columns if c.lower().replace("?", "") == "bankrupt"]
if not target_candidates:
    raise ValueError(
        "Couldn't find the target column (expected something like 'Bankrupt?'). "
        f"Columns found: {list(df.columns)[:5]}..."
    )
df = df.rename(columns={target_candidates[0]: "Bankrupt"})

# Keep the target last (matches what train_model.py expects, though it
# actually just requires a column literally named "Bankrupt").
cols = [c for c in df.columns if c != "Bankrupt"] + ["Bankrupt"]
df = df[cols]

df.to_csv("data/bankruptcy_data.csv", index=False)
print(f"✅ Saved real dataset: {len(df)} rows x {len(cols) - 1} features -> data/bankruptcy_data.csv")
print(df["Bankrupt"].value_counts(normalize=True).rename("proportion"))
print("\nNow re-run:  python train_model.py")
