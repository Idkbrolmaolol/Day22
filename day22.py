import pandas as pd

df = pd.read_csv("data/day22_interactions.csv")

df["f1_f2"] = df["feature1"] * df["feature2"]

df["f1_plus_f2"] = df["feature1"] + df["feature2"]

median_f1 = df["feature1"].median()
df["high_f1_flag"] = ((df["feature1"] > median_f1) & (df["flag"] == 1)).astype(int)

cols = ["feature1", "feature2", "f1_f2", "f1_plus_f2", "high_f1_flag", "target"]

corr = df[cols].corr()["target"]

print(corr.sort_values(ascending=False))