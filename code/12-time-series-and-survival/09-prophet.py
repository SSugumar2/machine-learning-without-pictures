# Checks every number in 12-time-series-and-survival/09-prophet.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


T = list(range(1, 17))
SEASON = [10, -5, -15, 10]
NOISE = [2, -1, 0, 1, -2, 1, 0, -1, 1, 0, -2, 2, 0, 1, -1, 0]
Y = [100 + 5 * t + SEASON[(t - 1) % 4] + e for t, e in zip(T, NOISE)]

import logging
import numpy as np
import pandas as pd
logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet").disabled = True
# Fourier terms by hand, time in years, one point per quarter
years = [0, 0.25, 0.5, 0.75]
check("sin and cos of 2 pi t at 0, 0.25, 0.5, 0.75", [[r(math.sin(2 * math.pi * t), 3), r(math.cos(2 * math.pi * t), 3)] for t in years],[0, 1, 1, 0, 0, -1, -1, 0])
check("sin and cos of 4 pi t", [[r(math.sin(4 * math.pi * t), 3), r(math.cos(4 * math.pi * t), 3)] for t in years],[0, 1, 0, -1, 0, 1, 0, -1])
# a hand-made additive model: line + order 1 Fourier + cos(4 pi t), fitted by least squares
t_years = np.array([(k - 1) / 4 for k in T])
cols = lambda tt: np.column_stack([np.ones(len(tt)), tt, np.sin(2 * np.pi * tt), np.cos(2 * np.pi * tt), np.cos(4 * np.pi * tt)])
b, *_ = np.linalg.lstsq(cols(t_years[:12]), np.array(Y[:12], float), rcond=None)
check("hand model parts: start, growth per year, sin1, cos1, cos2", [r(v, 2) for v in b],[105.26, 19.87, -7.86, 12.97, -2.77])
season_hand = cols(t_years[:4])[:, 2:] @ b[2:]
check("hand model season for quarters 1 to 4", [r(v, 2) for v in season_hand],[10.2, -5.1, -15.73, 10.63])
fh = cols(t_years[12:]) @ b
check("hand model forecasts 13 to 16", [r(v, 2) for v in fh],[175.08, 164.75, 159.08, 190.42])
check("hand model mae", r(np.mean(np.abs(fh - np.array(Y[12:]))), 2),0.46)
from prophet import Prophet
df = pd.DataFrame({"ds": pd.date_range("2022-01-01", periods=16, freq="QS"), "y": Y})
m = Prophet(yearly_seasonality=2, weekly_seasonality=False, daily_seasonality=False, seasonality_mode="additive")
m.fit(df.iloc[:12])
fc = m.predict(df[["ds"]])
check("prophet forecasts 13 to 16", [r(v, 0) for v in fc["yhat"][12:]],[174, 165, 159, 191])
check("prophet mae", r(np.mean(np.abs(fc["yhat"][12:].values - np.array(Y[12:]))), 0),1)
check("prophet trend at quarter 1 and quarter 16", [r(fc["trend"][0], 0), r(fc["trend"][15], 0)],[106, 180])
check("trend + season equals the forecast", r(float(np.max(np.abs(fc["trend"] + fc["additive_terms"] - fc["yhat"]))), 6),0)
# a holiday effect: one extra feature that is 1 only in festival quarters
# a holiday effect: a column that is 1 only in festival quarters, fitted like any other part
hy = np.array([150, 151, 163, 150, 149, 162], float)
flag = np.array([0, 0, 1, 0, 0, 1], float)
hb, *_ = np.linalg.lstsq(np.column_stack([np.ones(6), flag]), hy, rcond=None)
check("holiday example: base level and festival effect", [r(v, 2) for v in hb],[150, 12.5])
check("check yourself", [r(math.sin(2 * math.pi * 0.25), 1), 120 + 8 - 3],[1, 125])

finish()
