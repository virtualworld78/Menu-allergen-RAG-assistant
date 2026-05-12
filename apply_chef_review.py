"""
Apply chef CSV review back to recipe JSON files.

Workflow:
1. Run build_chef_review.py to create chef_review.csv
2. Chef opens it in Excel/Google Sheets, reviews each row
3. Chef writes "yes" or "no" in the chef_approved column
4. Chef writes notes/corrections in chef_corrections column if needed
5. Chef returns the updated CSV
6. Run this script — it flips verified=true on approved recipes
7. Re-run ingest.py to embed the newly-approved recipes
"""

import csv
import json
from datetime import date
from pathlib import Path
import sys

RECIPES_DIR = Path("recipes")
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "chef_review.csv"

if not Path(CSV_PATH).exists():
    print(f"❌ Can't find {CSV_PATH}")
    print("Usage: python apply_chef_review.py path/to/chef_review.csv")
    sys.exit(1)

today = date.today().isoformat()
approved = 0
rejected = 0
skipped = 0

with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    for row in reader:
        recipe_id = row["id"]
        approval = row.get("chef_approved", "").strip().lower()
        recipe_path = RECIPES_DIR / f"{recipe_id}.json"

        if not recipe_path.exists():
            print(f"  ⚠️  Recipe file not found for id={recipe_id}")
            continue

        with open(recipe_path) as f:
            recipe = json.load(f)

        if approval in {"yes", "y", "approved", "true"}:
            recipe["verified"] = True
            recipe["verified_by"] = row.get("chef_corrections", "Chef").strip() or "Chef"
            recipe["last_updated"] = today
            approved += 1
        elif approval in {"no", "n", "rejected", "false"}:
            recipe["verified"] = False
            rejected += 1
        else:
            skipped += 1
            continue

        with open(recipe_path, "w") as f:
            json.dump(recipe, f, indent=2, ensure_ascii=False)

print(f"\n✅ Done. Approved: {approved}, rejected: {rejected}, skipped: {skipped}")
print("Now run: python ingest.py")
