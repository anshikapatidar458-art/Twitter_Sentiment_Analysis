import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("data/Texts.csv")

# Create balanced group-based splits
df["split"] = ""

for label in df["label"].unique():

    subset = df[df["label"] == label].copy()

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    folds = list(
        splitter.split(
            subset,
            subset["label"],
            groups=subset["group_id"]
        )
    )

    for fold_number, (train_idx, _) in enumerate(folds):
        subset.loc[
            subset.index.isin(subset.iloc[train_idx].index),
            "split"
        ] = "train"

    # Assign two groups to validation and two to test
    groups = subset["group_id"].unique()

    val_groups = groups[6:8]
    test_groups = groups[8:10]

    subset.loc[
        subset["group_id"].isin(val_groups), "split"
    ] = "validation"

    subset.loc[
        subset["group_id"].isin(test_groups), "split"
    ] = "test"

    df.loc[subset.index, "split"] = subset["split"]

df.to_csv("data/Texts_improved.csv", index=False)

print("New split distribution:")
print(df.groupby(["split", "label"]).size())