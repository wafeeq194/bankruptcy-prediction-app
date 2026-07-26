"""
generate_data.py
-----------------
Generates a schema-authentic bankruptcy dataset: same 95 financial-ratio
columns, same target definition, and same class imbalance (~3.23%
bankrupt) as the real UCI/Kaggle "Taiwanese Bankruptcy Prediction"
dataset (Taiwan Economic Journal, 1999-2009, 6819 companies).

This is a FALLBACK/demo generator, used only if you haven't dropped in
the real CSV yet. To use the real data instead (recommended), see
"Using the real dataset" in README.md — it's a two-step process:
  1. Download the real file (official link in README.md)
  2. Run: python prepare_real_data.py path/to/downloaded_data.csv

Run:  python generate_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_SAMPLES = 6819
BANKRUPT_RATE = 220 / 6819  # matches the real dataset's exact ratio (3.23%)

n_bankrupt = round(N_SAMPLES * BANKRUPT_RATE)
n_healthy = N_SAMPLES - n_bankrupt

# The 95 real feature names used by the actual UCI/Kaggle dataset.
FEATURE_NAMES = [
    "ROA(C) before interest and depreciation before interest",
    "ROA(A) before interest and % after tax",
    "ROA(B) before interest and depreciation after tax",
    "Operating Gross Margin",
    "Realized Sales Gross Margin",
    "Operating Profit Rate",
    "Pre-tax net Interest Rate",
    "After-tax net Interest Rate",
    "Non-industry income and expenditure/revenue",
    "Continuous interest rate (after tax)",
    "Operating Expense Rate",
    "Research and development expense rate",
    "Cash flow rate",
    "Interest-bearing debt interest rate",
    "Tax rate (A)",
    "Net Value Per Share (B)",
    "Net Value Per Share (A)",
    "Net Value Per Share (C)",
    "Persistent EPS in the Last Four Seasons",
    "Cash Flow Per Share",
    "Revenue Per Share (Yuan)",
    "Operating Profit Per Share (Yuan)",
    "Per Share Net profit before tax (Yuan)",
    "Realized Sales Gross Profit Growth Rate",
    "Operating Profit Growth Rate",
    "After-tax Net Profit Growth Rate",
    "Regular Net Profit Growth Rate",
    "Continuous Net Profit Growth Rate",
    "Total Asset Growth Rate",
    "Net Value Growth Rate",
    "Total Asset Return Growth Rate Ratio",
    "Cash Reinvestment %",
    "Current Ratio",
    "Quick Ratio",
    "Interest Expense Ratio",
    "Total debt/Total net worth",
    "Debt ratio %",
    "Net worth/Assets",
    "Long-term fund suitability ratio (A)",
    "Borrowing dependency",
    "Contingent liabilities/Net worth",
    "Operating profit/Paid-in capital",
    "Net profit before tax/Paid-in capital",
    "Inventory and accounts receivable/Net value",
    "Total Asset Turnover",
    "Accounts Receivable Turnover",
    "Average Collection Days",
    "Inventory Turnover Rate (times)",
    "Fixed Assets Turnover Frequency",
    "Net Worth Turnover Rate (times)",
    "Revenue per person",
    "Operating profit per person",
    "Allocation rate per person",
    "Working Capital to Total Assets",
    "Quick Assets/Total Assets",
    "Current Assets/Total Assets",
    "Cash/Total Assets",
    "Quick Assets/Current Liability",
    "Cash/Current Liability",
    "Current Liability to Assets",
    "Operating Funds to Liability",
    "Inventory/Working Capital",
    "Inventory/Current Liability",
    "Current Liabilities/Liability",
    "Working Capital/Equity",
    "Current Liabilities/Equity",
    "Long-term Liability to Current Assets",
    "Retained Earnings to Total Assets",
    "Total income/Total expense",
    "Total expense/Assets",
    "Current Asset Turnover Rate",
    "Quick Asset Turnover Rate",
    "Working capital Turnover Rate",
    "Cash Turnover Rate",
    "Cash Flow to Sales",
    "Fixed Assets to Assets",
    "Current Liability to Liability",
    "Current Liability to Equity",
    "Equity to Long-term Liability",
    "Cash Flow to Total Assets",
    "Cash Flow to Liability",
    "CFO to Assets",
    "Cash Flow to Equity",
    "Current Liability to Current Assets",
    "Liability-Assets Flag",
    "Net Income to Total Assets",
    "Total assets to GNP price",
    "No-credit Interval",
    "Gross Profit to Sales",
    "Net Income to Stockholder's Equity",
    "Liability to Equity",
    "Degree of Financial Leverage (DFL)",
    "Interest Coverage Ratio (Interest expense to EBIT)",
    "Net Income Flag",
    "Equity to Liability",
]
assert len(FEATURE_NAMES) == 95

# A curated subset of ratios that are genuinely most predictive of
# bankruptcy in the literature (ROA, debt ratio, retained earnings,
# cash flow, working capital, net worth/assets, etc.) get a bigger
# class-separation signal; the rest get a small/near-zero signal —
# this mimics the real dataset, where most of the 95 columns carry
# only weak marginal signal and a handful of ratios dominate.
STRONG_SIGNAL = {
    "ROA(C) before interest and depreciation before interest": -0.12,
    "ROA(A) before interest and % after tax": -0.12,
    "ROA(B) before interest and depreciation after tax": -0.12,
    "Net worth/Assets": -0.15,
    "Debt ratio %": 0.18,
    "Retained Earnings to Total Assets": -0.15,
    "Working Capital to Total Assets": -0.12,
    "Current Ratio": -0.10,
    "Quick Ratio": -0.10,
    "Cash Flow to Total Assets": -0.10,
    "Net Income to Total Assets": -0.12,
    "Borrowing dependency": 0.12,
    "Interest Coverage Ratio (Interest expense to EBIT)": -0.10,
    "Total debt/Total net worth": 0.14,
    "Liability to Equity": 0.14,
    "Net Income Flag": 0.20,
    "Liability-Assets Flag": 0.10,
}


def simulate(n, bankrupt: bool):
    data = {}
    for name in FEATURE_NAMES:
        base_mean = np.random.uniform(0.35, 0.65)  # per-feature baseline
        std = np.random.uniform(0.08, 0.18)
        shift = STRONG_SIGNAL.get(name, np.random.uniform(-0.02, 0.02))
        mean = base_mean + (shift if bankrupt else -shift * 0.15)
        vals = np.random.normal(mean, std, n)
        data[name] = np.clip(vals, 0, 1)
    return pd.DataFrame(data)


healthy_df = simulate(n_healthy, bankrupt=False)
healthy_df["Bankrupt"] = 0

bankrupt_df = simulate(n_bankrupt, bankrupt=True)
bankrupt_df["Bankrupt"] = 1

df = pd.concat([healthy_df, bankrupt_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df = df.round(4)

df.to_csv("data/bankruptcy_data.csv", index=False)
print(f"Saved {len(df)} rows x {len(FEATURE_NAMES)} features to data/bankruptcy_data.csv")
print(df["Bankrupt"].value_counts(normalize=True))
