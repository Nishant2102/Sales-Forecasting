# Sales forecasting

I wanted to see how well I could estimate daily sales from the date, the number of items on promotion and the price of oil. I tried a few neural networks in the [notebook](CNN_RNN_LSTM_MLP.ipynb). The [Streamlit app](SalesForecasting-app.py) uses a random forest that trains on the CSV in this repo.

## How well did it work?

I kept the last 241 dates for evaluation and used the first 961 for training. For a baseline, I predicted the same value every day, the average sales over the training period.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Training mean | 246,919 | 277,203 |
| Random forest | 68,383 | 97,750 |

Both errors are in sales units. The app then refits on all 1,202 dates. It assumes you already have estimates for oil prices and promotions. I'd be cautious about using it far beyond the 2013–2017 data.

## Try it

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

Start with [the August 2017 sample](datasets/final_test_1.csv). Change the promotion count for one day and upload it again to see how the prediction changes.

```csv
date,onpromotion,oil_prices
2017-08-16,30539,46.8
2017-08-17,7505,47.07
```

Use one row per date after 2017-08-15. The app also accepts separate year, month and day columns. It only predicts the dates you supply.

The [data preparation notebook](Final_Data_creation_train.ipynb) and model experiments use the extra packages in `requirements-experiments.txt`. The scores above were calculated with scikit-learn 1.8 and a random seed of 42.
