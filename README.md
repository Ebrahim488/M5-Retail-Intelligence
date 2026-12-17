# M5 Retail Intelligence

![M5 Retail Intelligence](dashboard/assets/m5_logo_banner.png)

Explore 28 days of retail demand across 30,490 item-store series. The Streamlit dashboard reads saved LightGBM forecasts for M5 days 1942–1969, so you can inspect products, flag unusual demand and test inventory scenarios without training a model.

## Run the dashboard

Install Python 3.11 or 3.12, Git and Git LFS. Sign in with a GitHub account that has access to this private repository.

```powershell
git lfs install
git clone https://github.com/Ebrahim488/M5-Retail-Intelligence.git
cd M5-Retail-Intelligence
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. On Windows, you can also run `run_app.bat` from an activated environment after installation.

If charts appear empty after a ZIP download, clone with Git LFS and run `git lfs fsck`. The gzip-compressed monthly history and 853,720 daily predictions require about 63 MB combined.

## Validation results

Mean weighted root mean squared scaled error (WRMSSE) across [four validation folds](reports/final_model_comparison.csv). Lower scores indicate better forecasts.

| Model | Mean WRMSSE |
| --- | ---: |
| LightGBM | 0.9932 |
| Event-aware baseline | 1.0258 |
| Seasonal naive baseline | 1.1254 |

LightGBM reduced mean error by 11.75% against seasonal naive. The event-aware baseline performed best on fold 3. These figures come from the saved validation report.

## Explore the project

- [Dashboard](dashboard/app.py) covers historical sales, forecast drill-downs, anomaly detection and inventory planning.
- [Production artifacts](data/processed/modeling/lightgbm_production_v1) include the model, feature importance and training metadata.
- [Forecast exports](data/processed/evaluation/production_forecast_v1) include series-level predictions and daily totals.
- [Research notebooks](notebooks) cover data inspection, feature engineering and hierarchical evaluation in numbered order. Outputs have been cleared.

## Data and reproducibility

The dashboard includes its calendar, monthly history and forecasts. A separate experiment that expects `data.csv` displays saved metrics only.

For research, obtain the [M5 Forecasting Accuracy files](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) under the competition terms and place them in `data/raw/`. Install JupyterLab, LightGBM and Matplotlib alongside the dashboard requirements. Review local Windows paths and generated artifact dependencies before running cells. Intermediate feature stores, training snapshots and the full raw sales and price tables are excluded. The notebooks document the experiments and may need path adjustments and regenerated inputs for retraining.

The [MIT license](LICENSE) covers project code. Dataset usage remains subject to the source terms.
