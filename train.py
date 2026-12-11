# ================================================================
#  STEP 1: TRAIN THE MODEL AND SAVE IT
#  Run with:   python train.py
# ================================================================
import pandas as pd
import joblib
from sklearn.linear_model import Ridge

CSV_FILE = "weather_data.csv"
MIN_COL = "temp_min_c"
MAX_COL = "temp_max_c"
LOOKBACK = 3          # the model looks at the last 3 days

# ---- Read the diary ----
df = pd.read_csv(CSV_FILE)
temps = df[[MIN_COL, MAX_COL]].values
print(f"Loaded {len(df)} days.")

# ---- Make practice questions: (last 3 days) -> (next day) ----
X, y = [], []
for i in range(LOOKBACK, len(temps)):
    X.append(temps[i - LOOKBACK:i].flatten())
    y.append(temps[i])
print(f"Made {len(X)} practice questions.")

# ---- Hide the last 3 questions as a SURPRISE TEST ----
# (a student must be tested on questions they have never seen)
TEST_SIZE = 3
X_train, y_train = X[:-TEST_SIZE], y[:-TEST_SIZE]
X_test, y_test = X[-TEST_SIZE:], y[-TEST_SIZE:]

model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

err = abs(model.predict(X_test) - y_test).mean(axis=0)
print(f"Surprise test mistake: min {err[0]:.2f} C, max {err[1]:.2f} C")

# ---- Now study ALL the questions, then save the model ----
model.fit(X, y)
joblib.dump({"model": model, "lookback": LOOKBACK}, "weather_model.pkl")
print("Saved the trained model -> weather_model.pkl")
