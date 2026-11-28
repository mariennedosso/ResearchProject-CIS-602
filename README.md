# Evaluating the Temporal Stability of Predictive Performance and Fairness in ML-Based Mortgage Lending Decisions

**Author:** Grace Dosso · CIS 602 – Research Seminar · Minnesota State University, Mankato · Fall 2026

## Overview

**Question:** does a mortgage-approval model trained on 2019 data keep its accuracy and fairness when it is used, without retraining, after mortgage rates rose sharply (from about 3–4% in 2019 to about 6–7% in 2023–2025)? And does a fairness correction made in 2019 still work later?

- **Data:** HMDA (Home Mortgage Disclosure Act) loan applications, Minnesota, home purchase. Training year 2019; test years 2023, 2024 and 2025.
- **Model:** XGBoost, trained on 2019 and then frozen (never retrained).
- **Fairness:** equal opportunity (true positive rate gap between White, Black, Hispanic and Asian applicants), plus four other fairness measures.
- **Bias correction:** Fairlearn ExponentiatedGradient (true positive rate parity), also frozen after 2019. Reweighting and ThresholdOptimizer are compared in notebook 05.
- **App:** a Streamlit decision-support app showing raw and bias-corrected scores, a SHAP explanation of each score, and the results by year.

**Race, ethnicity and sex are never model inputs.** They are used only to measure fairness and, for the corrected model, during training to apply the fairness rule.

## Folder structure

```
ResearchProject-CIS 602/
├── Data/              raw HMDA files (hmda_YYYY.csv) and cleaned files created by notebook 01 (not on GitHub)
├── notebooks/         the five analysis notebooks (run in order)
├── models/            saved models (created by notebooks 02, 04 and 05)
├── results/           result tables (.csv), charts (.png) and key_numbers.md
├── app/               app.py (Streamlit app)
├── requirements.txt   Python libraries and versions
└── README.md
```

## 1. Download the data

The raw data are not included (the files are large). Download them from the official source:

1. Go to the **HMDA Data Browser**: https://ffiec.cfpb.gov/data-browser/ and choose **Dataset Filtering**.
2. Select the **year** (2019), then **State: Minnesota**.
3. Add the filters **Loan Purpose: Home Purchase** and **Action Taken: Loan originated, Application approved but not accepted, Application denied**.
4. Click **Download Dataset** (CSV).
5. Rename the file `hmda_2019.csv` and put it in the `Data/` folder.
6. Repeat for **2023, 2024 and 2025** (`hmda_2023.csv`, `hmda_2024.csv`, `hmda_2025.csv`).

**Check:** notebook 01 should report **98,758** downloaded rows for 2019 and **75,745** rows after cleaning.

## 2. Install the libraries

Python 3.11 or newer is needed (the project used Anaconda). From the project folder:

```
pip install -r requirements.txt
```

## 3. Run the notebooks in this order

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_data_cleaning.ipynb` | Loads the four HMDA files, applies CFPB-style filters, cleans inputs, creates the target and group columns | `Data/clean_2019.csv` … `clean_2025.csv` |
| `02_rq1.ipynb` | **RQ1:** splits 2019 (80/20), compares logistic regression and XGBoost with 5-fold cross-validation, freezes XGBoost, tests it on every year with bootstrap 95% confidence intervals | `models/model_raw.joblib`, `models/features.joblib`, `Data/train_2019.csv`, `Data/test_2019.csv`, `results/rq1.csv`, `results/rq1_chart.png` |
| `03_rq2.ipynb` | **RQ2:** fairness of the frozen model by group and year (equal opportunity gap with confidence intervals) | `results/rq2.csv`, `results/rq2_gap.csv`, `results/rq2_*.png` |
| `04_rq3.ipynb` | **RQ3:** trains and freezes the bias-corrected model, compares raw vs corrected in every year; **SHAP** for 2019 vs 2024 | `models/model_corrected.joblib`, `results/rq3*.csv`, `results/rq3_gap.png`, `results/shap_*` |
| `05_extensions.ipynb` | Extra analyses: re-correction on 2023, shift by group, logistic regression vs XGBoost, five fairness measures, three types of fixes | `models/model_corrected_2023.joblib`, `models/model_reweighted.joblib`, `results/ext_*.csv`, `results/ext_fix_types.png` |

In VS Code or Jupyter, open each notebook and use **Restart**, then **Run All**. Each notebook needs the outputs of the previous ones.

**Check after running:** the raw model's 2019 equal opportunity gap should be **0.157** (notebooks 03 and 04), and the corrected model's 2019 gap **0.067**. All key numbers are listed in `results/key_numbers.md`.

## 4. Run the app

From the project folder:

```
python -m streamlit run app/app.py
```

On Windows with Anaconda, if `python` or `streamlit` is not found, use the full path to Anaconda's Python, for example:

```
& "C:\Users\<your-name>\anaconda3\python.exe" -m streamlit run app/app.py
```

The app opens in the browser. Press **Ctrl + C** in the terminal to stop it.

- **Predict tab:** enter an applicant's loan amount, income, loan type, debt-to-income and loan-to-value, then click **Get scores** to see the raw and corrected scores and a SHAP chart of what pushed the raw score up or down.
- **Model health tab:** performance and fairness for each year (2019, 2023, 2024, 2025).

## Notes

- Results are **associated with** the economic shift after 2019, not proven to be caused by it: home prices, inflation and other conditions also changed.
- The app is a **research prototype for decision support only**. It does not replace human judgment and must not be used to make real lending decisions.
- ThresholdOptimizer (notebook 05) needs race at decision time, which is not allowed in lending; it is included only for comparison.

## Use of AI tools

I used Claude (Anthropic), an AI assistant, during this project to help plan the work, write and debug parts of the Python code (the data analysis notebooks and the Streamlit application), explain methods, and draft and edit parts of the report, including English language corrections. I reviewed, ran and tested all code myself, checked every number against my own results, and made all research decisions (research questions, data, methods and interpretation). All results come from code I executed on the HMDA data. I am responsible for the content of this project.
