# Daily sales forecasting

Forecast aggregate sales from planned promotions, oil prices and calendar features. The Streamlit demo trains a random forest on the bundled CSV. The notebooks preserve the earlier neural network experiments.

## Run locally

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/Nishant2102/Sales-Forecasting.git
cd Sales-Forecasting
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest
streamlit run SalesForecasting-app.py
```

Start with [the included example](datasets/final_test_1.csv), or upload a UTF-8 CSV like this.

```csv
date,onpromotion,oil_prices
2017-08-16,30539,46.8
2017-08-17,7505,47.07
```

Supply unique dates after 2017-08-15. Separate year, month and day columns also work. The app validates rows, derives calendar features, predicts each row and exports a dated CSV. It assumes that future prices and promotions are known. Missing calendar days are not imputed.

## Evaluation

The first 961 of 1,202 observations train the comparison models. The final 241 observations measure error in sales units. Lower values are better.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Training mean | 246,919 | 277,203 |
| Random forest | 68,383 | 97,750 |

Results use scikit-learn 1.8, seed 42 and the included processed data. After evaluation, the app refits on the full history. The estimates describe this historical series only. Tree models extrapolate poorly to distant dates or new markets.

## Experiments

The [network experiments](CNN_RNN_LSTM_MLP.ipynb) and [preprocessing notebook](Final_Data_creation_train.ipynb) are separate from serving. See requirements-experiments.txt for additional packages. Earlier output CSVs and model snapshots are not used for live predictions.
