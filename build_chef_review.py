"""
Build a chef-friendly CSV summary of all recipes for review.
The chef reviews this CSV, marks corrections, and then those corrections
get applied back to the recipe JSON files.
"""

import csv
import json
from pathlib import Path

RECIPES_DIR = Path("recipes")
OUT = "chef_review.csv"

rows = []
for path in sorted(RECIPES_DIR.glob("*.json")):
    with open(path) as f:
        r = json.load(f)
    rows.append({
        "id": r["id"],
        "name": r["name"],
        "category": r["category"],
        "price": r.get("price_usd", ""),
        "available_during": r.get("available_during", "all day"),
        "ingredients": "; ".join(i["name"] for i in r["ingredients"]),
        "allergens_present": ", ".join(r["allergens_present"]),
        "allergens_may_contain": ", ".join(r["allergens_may_contain"]),
        "dietary_tags": ", ".join(r["dietary_tags"]),
        "chef_corrections": "",  # blank for chef to fill in
        "chef_approved": "",     # chef writes "yes" / "no"
    })

with open(OUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT}")
print("Share this CSV with the chef. They review each row and fill in 'chef_approved' = yes/no.")
