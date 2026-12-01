# Diabetes Risk Prediction & Early Awareness System

An educational machine-learning project exploring early-stage diabetes risk patterns using symptom and demographic data. It includes exploratory data analysis, a Random Forest classifier, evaluation visualizations, and a Streamlit dashboard.

> **Disclaimer:** This project is for educational awareness only. It is not a medical diagnostic tool and must not be used for health decisions.

## Repository contents
- `main.py` — training, preprocessing, evaluation, and model/visualization generation
- `eda.py` — exploratory data analysis
- `app.py` — Streamlit dashboard
- `data/diabetes_data_upload.csv` — dataset
- `models/diabetes_rf_model.joblib` — trained model
- `outputs/` — generated charts

## Setup
1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR-USERNAME/Diabetes-Risk-Prediction.git
   cd Diabetes-Risk-Prediction
   ```
2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run
Train/recreate model and plots:
```bash
python main.py
```
Run exploratory analysis:
```bash
python eda.py
```
Launch dashboard:
```bash
streamlit run app.py
```

## Methodology
The project uses symptom/demographic features and a Random Forest classifier. See `main.py` for the implemented preprocessing, train/test split, training, and metrics.

## Disclaimer
Predictions are statistical estimates based on the dataset and should not be interpreted as medical advice or diagnosis.
