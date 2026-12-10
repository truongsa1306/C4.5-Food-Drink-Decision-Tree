# Dataset source and provenance

Canonical dataset page: https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews

Downloaded CSV mirror used for this run: https://huggingface.co/datasets/untitledwebsite123/food-recipes

The public mirror describes a CSV dataset with over 500,000 Food.com recipes and 28 fields. The downloaded data/raw/recipes.csv was read locally and verified to contain 522,517 rows, 28 source columns, the Food.com category values used by this project, and the expected recipe and nutrition fields. SHA-256 and byte size are recorded in outputs/run_metadata.json.

The project does not alter the raw file. It exports the cleaned four-category cohort and balanced modeling sample under data/processed/. Source licenses and original Food.com terms remain attached to the source; this project uses the file for coursework and research review.

## Running from a GitHub clone

The full raw CSV is about 704 MB and is excluded from Git. Obtain `recipes.csv` from the canonical dataset or the mirror above, and place it at `data/raw/recipes.csv` before rerunning the full pipeline. For the mirror used by this project, the direct download is:

https://huggingface.co/datasets/untitledwebsite123/food-recipes/resolve/main/recipes.csv?download=true

Example in PowerShell, from the project root:

```powershell
New-Item -ItemType Directory -Force data/raw
Invoke-WebRequest -Uri "https://huggingface.co/datasets/untitledwebsite123/food-recipes/resolve/main/recipes.csv?download=true" -OutFile data/raw/recipes.csv
Get-FileHash data/raw/recipes.csv -Algorithm SHA256
```

Compare the hash with `raw_sha256` in `outputs/run_metadata.json` to identify the exact source snapshot used for the stored results. A changed source snapshot can produce different results.

The repository includes the processed cohort, the balanced sample, trained demo trees, and evaluation tables. Notebook 04 can run its interactive demo from those included files. Notebook 01's source-row trace and `run.py` require the raw CSV.
