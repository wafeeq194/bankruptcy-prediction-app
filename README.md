# 💼 Bankruptcy Prediction App

A Streamlit web app that predicts a company's bankruptcy risk from
financial ratios, using a trained Random Forest classifier. Built in
the same layout style as [this employee attrition app](https://employee-attrition-prediction-063.streamlit.app):
a sidebar for inputs, a headline prediction result, and tabs for
deeper data/model exploration.

Uses the same **95-feature schema** as the real, well-known
**Taiwanese Bankruptcy Prediction** dataset (Taiwan Economic Journal,
1999–2009, 6,819 companies, ~3.23% bankrupt).

## Features
- 🔮 **Prediction tab** — adjust the 15 most predictive ratio sliders
  (or use a preset), fine-tune the other 80 in an "Advanced" expander,
  get a bankruptcy probability, a risk gauge, and the top drivers.
- 📈 **Data Insights tab** — class balance, feature distributions by
  class, and a correlation heatmap.
- 🧠 **Model Performance tab** — accuracy/precision/recall/F1/ROC-AUC,
  confusion matrix, ROC curve, model comparison, top-20 feature
  importances.
- ℹ️ **About tab** — explanation + how to plug in the real dataset.

## ⚠️ About the data — read this first
This project ships with a **schema-authentic demo dataset**: the real
95 column names and the real ~3.23% class imbalance, but the row
*values* are synthetically generated. The genuine 6,819-row file is
~7–11 MB, hosted on UCI/Kaggle, and wasn't downloadable in the
environment this project was built in. **Swapping in the real data
takes under a minute** — see below.

## Project structure
```
bankruptcy-prediction-app/
├── app.py                 # Streamlit app
├── train_model.py         # Trains and saves the model (works on any # of features)
├── generate_data.py       # Schema-authentic demo data generator
├── prepare_real_data.py   # Converts a real downloaded CSV into the app's format
├── data/
│   └── bankruptcy_data.csv
├── model/                 # Trained model + metrics (generated)
├── requirements.txt
└── README.md
```

## Setup in VS Code

1. **Open the folder in VS Code**
   ```
   code bankruptcy-prediction-app
   ```

2. **Create a virtual environment** (recommended). Open a VS Code
   terminal (`` Ctrl+` ``) and run:
   ```bash
   python -m venv venv
   ```
   Activate it:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

   In VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `venv`.

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app** (works immediately with the demo dataset)
   ```bash
   streamlit run app.py
   ```
   Opens at `http://localhost:8501`.

## 🔁 Switching to the real dataset (recommended)

1. **Download the real file** — pick either mirror, same dataset:
   - **UCI (official):** https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction
     → click **Download**, unzip it, you'll get `data.csv`.
   - **Kaggle** (same data, easier UI, free account required):
     https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction

2. **Convert it** into the format this project expects:
   ```bash
   python prepare_real_data.py path/to/downloaded_data.csv
   ```
   This renames the target column (`Bankrupt?` → `Bankrupt`), strips
   stray whitespace from column names, and overwrites
   `data/bankruptcy_data.csv`.

3. **Retrain:**
   ```bash
   python train_model.py
   ```

4. **Run the app** — no code changes needed:
   ```bash
   streamlit run app.py
   ```

The app and training script are fully generic over the feature set —
they read whatever columns are in `data/bankruptcy_data.csv`, so this
also works if you use a *different* real bankruptcy dataset (e.g. the
Polish Companies Bankruptcy dataset, or the American Stock Market
bankruptcy dataset) — just make sure the target column is named
`Bankrupt` (0/1) after conversion.

## Deploying to Streamlit Community Cloud
1. Push this folder to a GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the
   repo, and set the main file to `app.py`.
3. Streamlit Cloud installs `requirements.txt` automatically.
