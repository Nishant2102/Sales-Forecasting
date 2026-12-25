import pandas as pd
import streamlit as st
from forecast import SAMPLE, forecast, train

st.set_page_config(page_title="Daily sales forecast")
st.title("Daily sales forecast")
st.write("Estimate aggregate sales using calendar features, promotions and oil prices.")
model, cutoff, scores = st.cache_resource(train)()
st.caption(f"Training data ends {cutoff.date()}. Forecasts assume known future inputs. "
           "The model may be unreliable far beyond this period.")
st.download_button("Download sample CSV", SAMPLE.read_bytes(), "example.csv")
upload = st.file_uploader("Forecast dates, promotion counts and oil prices", type="csv")
if upload is None:
    st.info("Showing the included August 2017 example. Upload a CSV to replace it.")
try:
    rows = pd.read_csv(upload if upload is not None else SAMPLE)
    result = forecast(model, cutoff, rows)
except (ValueError, TypeError, OverflowError) as error:
    st.error(f"Check the uploaded CSV. {error}")
    st.stop()
st.metric("Total predicted sales", f"{result.predicted_sales.sum():,.0f}")
st.line_chart(result.set_index("date"))
st.dataframe(result, hide_index=True)
st.download_button("Download predictions", result.to_csv(index=False), "forecast.csv")
with st.expander("Model evaluation"):
    st.write("Final 20% of observations by date, before refitting on all dates. Lower is better.")
    st.dataframe(scores, hide_index=True)
