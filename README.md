# Hourly Bike-Sharing Demand: Predicting Rentals from Time and Weather

Can the number of bicycles rented in a given hour be predicted from the calendar and the weather, and which of those conditions actually carries the information?

![Predicted vs actual demand](images/predicted_vs_actual.png)

## Data

[Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand) (Kaggle), hourly rental counts for Washington, DC from 1 January 2011 to 19 December 2012.

- 10,886 training rows, 12 columns
- Target: `count`, total rentals in the hour (mean 191.57, median 145, range 1-977)
- Predictors: calendar (hour, weekday, month, year, holiday, working day, season) and weather (temperature, humidity, wind speed, weather class)

The training file covers days 1-19 of each month, so the competition's test file covers days 20 onwards. That makes this a genuine forecasting problem rather than a random holdout problem.

## Approach

**Features.** `hour`, `dayofweek`, `month` and `year` are derived from the timestamp; `season` and `weather` are one-hot encoded with the first level dropped, giving 15 design columns.

**Leakage removed.** `casual` and `registered` sum exactly to `count`, so keeping them would hand the model the answer instead of asking it to predict. `atemp` is dropped too: it correlates 0.98 with `temp` and adds redundancy rather than information.

**Two validation designs, both reported.**

- A random 80/20 split, the usual convention.
- A time-ordered split: train on the first 80% of hours, test on the last 20% (cut at 2012-08-05 05:00). Rows are verified chronological before the positional cut.

**Three predictors.** A mean baseline, ordinary least squares, and a random forest of 300 trees.

## Results

Random 80/20 split:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (training mean) | 142.699 | 181.678 | -0.000 |
| Linear regression | 105.106 | 140.681 | 0.400 |
| Random forest | **24.385** | **39.550** | **0.953** |

Time-ordered split (last 20% held out):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (training mean) | 176.582 | 233.932 | -0.156 |
| Linear regression | 139.850 | 183.780 | 0.287 |
| Random forest | **48.621** | **75.381** | **0.880** |

## What the results show

**The hour of the day is the signal.** It takes 0.6045 of the forest's total feature importance, more than every weather variable combined. Temperature is a distant second at 0.0959, then `year` (0.0867), `workingday` (0.0586) and `month` (0.0565).

![Feature importance](images/feature_importance.png)

**Demand has two peaks, and they are not the same peak.** Rentals climb to a morning peak near 08:00 and a higher, narrower evening peak near 17:00, because morning commutes are spread across several start times while evening departures cluster into one hour.

![Hourly profile](images/hourly_profile.png)

**How you split decides how good the model looks.** The same forest scores R² 0.953 on a random split and 0.880 forward in time. In a random split a test hour almost always has close neighbours in training (the hour before it, the same hour the previous week), and a forest of thresholds can find them. The time-ordered split removes those neighbours, and the drop of 0.073 is larger than the forest's own train-to-test gap of 0.040. 0.880 is the number to trust for forecasting.

**The two models fail in opposite ways.** Linear regression has no train-test gap at all (-0.0045) but only reaches R² 0.40 on both sides: it underfits, because demand is not a straight-line function of the inputs. The forest reaches 0.9929 on training and 0.9526 on held-out data, a gap of 0.040: mild overfitting rather than memorisation.

**The baseline's negative R² on the time split is not a bug.** The last months of 2012 are busier than the twenty months before them, so predicting the historical mean is worse than predicting nothing at all. Demand drifts upward, and a model has to handle that.

## Limitations

- One city, two years. The seasonal and weekly patterns are those of Washington DC in 2011-2012.
- No station-level data: every observation is system-wide hourly demand, so this says nothing about which station runs out first.
- The weather variables describe the weather of the hour being predicted. An operational system would only have a forecast, and forecast error would add to the error reported here.
- `year` is a numeric feature and a tree cannot extrapolate beyond the range it has seen, so 0.880 is not a forecast for 2013 onward.
- One hour in the whole dataset has `weather = 4`, so that indicator cannot be estimated in any meaningful sense.
- Feature importance describes what the model used, not what causes demand.

## Running it

```bash
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [competition data page](https://www.kaggle.com/competitions/bike-sharing-demand/data) into this folder, then open `bike_sharing_demand.ipynb` and run all cells. The notebook is saved with its outputs, so the results and figures are visible without re-running.

## Files

- `bike_sharing_demand.ipynb` - the full analysis, executed
- `images/` - the figures used above
- `requirements.txt`
