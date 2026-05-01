import json
from pathlib import Path
import pandas as pd

# Root directory containing exp / tfidf / zscore
root_dir = Path("results")

# Metrics we want
metrics = ["c_index", "AUC_1yr", "AUC_2yr", "AUC_3yr", "AUC_5yr", "mean_auc"]

# Prepare a list to collect all rows
rows = []

# Loop over sorting methods
for sort_dir in root_dir.iterdir():
    if not sort_dir.is_dir():
        continue
    
    # Loop over models inside each sorting method
    for model_dir in sort_dir.iterdir():
        if not model_dir.is_dir():
            continue

        # Look for prediction JSON files
        for json_file in model_dir.glob("*.json"):
            with open(json_file) as f:
                data = json.load(f)
            
            row = {
                "sort": sort_dir.name,
                "model": model_dir.name,
                "endpoint": data.get("endpoint", ""),
                "c_index": data.get("c_index", None),
                "AUC_1yr": data.get("time_dependent_auc", {}).get("365", None),
                "AUC_2yr": data.get("time_dependent_auc", {}).get("730", None),
                "AUC_3yr": data.get("time_dependent_auc", {}).get("1095", None),
                "AUC_5yr": data.get("time_dependent_auc", {}).get("1825", None),
                "mean_auc": data.get("mean_auc", None),
            }
            rows.append(row)

# Convert to DataFrame
df = pd.DataFrame(rows)

# Optional: sort nicely
df = df.sort_values(["sort", "model", "endpoint"])

# Save table
df.to_csv(root_dir / "all_metrics_table.csv", index=False)
print(df)