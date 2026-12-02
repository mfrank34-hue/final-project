# Charlotte next-day weather models

This repository uses daily Charlotte weather observations to study the following question:

How accurately can we predict tomorrow’s maximum temperature in Charlotte and whether or not it will rain using the previous seven days' temperature and rainfall data?

The modeling code is in [`WeatherNotebook2.html`](WeatherNotebook2.html) and [`Project3.ipynb`](Project3.ipynb). The code contains our dataset and cleaning, our baseline and models for predicting maximum temperature, our classification models for predicting rainfall, and all visuals and comparison graphics. 

## Data and preparation

[`loaddata.csv`](loaddata.csv) is our dataset for daily weather in Charlotte, North Carolina for 2021 to October 26, 2026. Our source for this data is Weather Unnderground website. [Weather Underground monthly history](https://www.wunderground.com/history/monthly/us/nc/charlotte/date/2021-1). Each row is a calendar day, from January 1, 2021 through October 26, 2026. The dataset had to be cleaned to account for any duplicates and extreme values. Our code removes those duplicates, converts temperature and precipitation fields to numbers, and only uses complete seven-day windows followed by the next calendar day. The source CSV stays unchanged and the cleaned dataset is in the notebooks.

The original CSV includes high and low temperatures, dew point, humidity, maximum wind, pressure, and precipitation. Our baseline model use the previous day maximum temperature to predict the next day. Our model uses the data from the previous 7 days to predict the next day maximum temperature. Our rainfall model uses a majority class baseline to predict if it will rain. We used a random forest to model and try and predict rainfall. 

## Modeling and validation

- ** Next day maximum temperature - Linear regression:** We compared Ordinary Least Squares (OLS), Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor against a persistence baseline (tomorrow's high equals today's high). Models were trained on 2021–2025 data using a 5-fold expanding time-series split (with feature scaling fit on training folds only) and tested on 2026 data. Evaluation metrics: MAE, RMSE, R², within-±3°F/±5°F hit rates, and max error.
- ** Next-day rainfall occurrence (classification): ** We compared class-balanced Logistic Regression, Random Forest Classifier, and Gradient Boosting Classifier against a majority-class baseline (predicting every day is dry). Evaluation metrics: accuracy, precision, recall, F1-score, and confusion matrix.
 
Targets through December 31, 2025 form the training set; January 1 through October 26, 2026 are held out for testing. This chronological split checks later weather without using 2026 labels to fit or select the models. 


## Reproduce the results

Use Python 3.10 or later:

Run the notebook script by downloading the dataset and loading it in place of the current path. To run the html file, download the file and input the code into Python. 



