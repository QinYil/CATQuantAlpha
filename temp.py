import pandas as pd
import glob

files = glob.glob("qlib_csv/*.csv")

for f in files:
    df = pd.read_csv(f)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df.to_csv(f, index=False)