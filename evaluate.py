"""Post-internship evaluation. Run from the repository root."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

df = pd.read_csv("Dataset.csv")
out = Path("results")
out.mkdir(exist_ok=True)
rows = []
for group, data in [("All rows", df), ("Rated only", df[df["Rating text"] != "Not rated"])]:
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    y, actual = train["Aggregate rating"], test["Aggregate rating"]
    features = ["Latitude", "Longitude", "Price range", "Votes"]
    for name, extra in [("Train mean", None), ("Tree", []),
                        ("Tree + rating labels (leakage)", ["Rating text", "Rating color"])]:
        if extra is None:
            pred = [y.mean()] * len(test)
        else:
            x = pd.get_dummies(train[features + extra])
            z = pd.get_dummies(test[features + extra]).reindex(columns=x.columns, fill_value=0)
            pred = DecisionTreeRegressor(max_depth=6, random_state=42).fit(x, y).predict(z)
        rows.append([group, name, len(test), root_mean_squared_error(actual, pred), r2_score(actual, pred)])
scores = pd.DataFrame(rows, columns=["Sample", "Model", "Test rows", "RMSE", "R2"])
scores.to_csv(out / "ratings.csv", index=False, float_format="%.4f")
print(scores.round(4).to_string(index=False))

labels = df["Cuisines"].fillna(df["Cuisines"].mode()[0])
train, test = train_test_split(labels, test_size=0.2, random_state=42)
print("Most common label:", train.mode()[0], "baseline accuracy:", (test == train.mode()[0]).mean())
print("Unseen test rows:", (~test.isin(train)).sum(), "of", len(test))
print("Single-row classes:", (labels.value_counts() == 1).sum())
