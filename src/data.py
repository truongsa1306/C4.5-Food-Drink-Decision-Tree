"""Food.com data loading and auditable six-step preprocessing."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


CLASS_MAP = {
    "Beverages": "Beverage",
    "Dessert": "Dessert",
    "Lunch/Snacks": "Lunch/Snacks",
    "One Dish Meal": "Main Dish",
}
CLASS_ORDER = list(CLASS_MAP.values())
FEATURES = [
    "Calories", "FatContent", "SaturatedFatContent", "CholesterolContent",
    "SodiumContent", "CarbohydrateContent", "FiberContent", "SugarContent",
    "ProteinContent", "PrepMinutes", "CookMinutes", "RecipeServings",
]
NUTRIENTS = [
    "Calories", "FatContent", "SaturatedFatContent", "CholesterolContent",
    "SodiumContent", "CarbohydrateContent", "FiberContent", "SugarContent",
    "ProteinContent", "RecipeServings",
]
SOURCE_COLUMNS = ["RecipeId", "Name", "RecipeCategory", "PrepTime", "CookTime", *NUTRIENTS]

DATA_DICTIONARY = [
    ("RecipeId", "Food.com recipe identifier", "source metadata", "not used as a feature"),
    ("Name", "Recipe name", "source metadata", "shown in examples only"),
    ("RecipeCategory", "Original Food.com recipe category", "source label", "mapped to Class"),
    ("Calories", "Recipe energy", "kcal as supplied by source", "model feature"),
    ("FatContent", "Total fat", "g as supplied by source", "model feature"),
    ("SaturatedFatContent", "Saturated fat", "g as supplied by source", "model feature"),
    ("CholesterolContent", "Cholesterol", "mg as supplied by source", "model feature"),
    ("SodiumContent", "Sodium", "mg as supplied by source", "model feature"),
    ("CarbohydrateContent", "Carbohydrate", "g as supplied by source", "model feature"),
    ("FiberContent", "Dietary fiber", "g as supplied by source", "model feature"),
    ("SugarContent", "Sugar", "g as supplied by source", "model feature"),
    ("ProteinContent", "Protein", "g as supplied by source", "model feature"),
    ("PrepMinutes", "Preparation duration parsed from PrepTime", "minutes", "model feature"),
    ("CookMinutes", "Cooking duration parsed from CookTime", "minutes", "model feature"),
    ("RecipeServings", "Number of servings", "servings as supplied by source", "model feature"),
    ("Class", "Four-class target derived from RecipeCategory", "category label", "target; excluded from X"),
]


def prepare_food_data(
    raw_csv: str | Path,
    project_root: str | Path,
    max_per_class: int = 500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create an eligible full cohort and a deterministic balanced modeling sample.

    Missing required model values are removed, rather than imputed from the full
    data. Decision trees do not need scaling. Extreme but nonnegative source
    values are retained and reported, so no data values are silently clipped.
    """
    if max_per_class < 1:
        raise ValueError("max_per_class must be positive")
    raw_csv = Path(raw_csv)
    project_root = Path(project_root)
    table_dir = project_root / "outputs" / "tables"
    data_dir = project_root / "data" / "processed"
    table_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    stage_examples: list[pd.DataFrame] = []

    def record_stage(step: int, name: str, frame: pd.DataFrame) -> None:
        """Keep a few genuine source rows so the notebook can show each transformation."""
        wanted = ["RecipeId", "Name", "RecipeCategory", "Class", "PrepTime", "CookTime", *FEATURES]
        preview = frame.loc[:, [column for column in wanted if column in frame.columns]].head(3).copy()
        preview.insert(0, "stage_name", name)
        preview.insert(0, "step", step)
        stage_examples.append(preview)

    if not raw_csv.is_file():
        raise FileNotFoundError(f"Food.com CSV not found: {raw_csv}")

    header = pd.read_csv(raw_csv, nrows=0).columns.tolist()
    missing_columns = sorted(set(SOURCE_COLUMNS) - set(header))
    if missing_columns:
        raise ValueError(f"CSV is missing required source columns: {missing_columns}")
    raw = pd.read_csv(raw_csv, usecols=SOURCE_COLUMNS, low_memory=False)
    raw_rows = len(raw)
    record_stage(1, "Source audit — raw rows", raw)

    # Step 1: profile the real source file before any cohort filtering.
    missingness = raw.isna().sum().rename("missing_count").to_frame()
    missingness["missing_percent"] = (missingness["missing_count"] / max(raw_rows, 1) * 100).round(3)
    missingness.to_csv(table_dir / "missingness_source_columns.csv", index_label="column")

    # Step 2: retain only the four explicitly named source categories.
    category = raw["RecipeCategory"].astype("string").str.strip()
    selected = raw.loc[category.isin(CLASS_MAP)].copy()
    selected["RecipeCategory"] = category.loc[selected.index].astype(str)
    selected["Class"] = selected["RecipeCategory"].map(CLASS_MAP)
    record_stage(2, "Target cohort — four categories and mapped labels", selected)
    category_counts = (
        selected["Class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        .rename_axis("Class").reset_index(name="source_category_rows")
    )
    category_counts.to_csv(table_dir / "source_class_counts.csv", index=False)

    # Step 3: duplicate recipe IDs cannot appear in separate folds.
    duplicate_rows = int(selected["RecipeId"].duplicated(keep="first").sum())
    selected = selected.drop_duplicates("RecipeId", keep="first").copy()
    record_stage(3, "Recipe ID deduplication", selected)

    # Step 4: convert ISO-8601 durations to numeric minutes and coerce nutrient
    # fields through pandas' numeric parser. Source values remain unscaled.
    prep_td = pd.to_timedelta(selected["PrepTime"], errors="coerce")
    cook_td = pd.to_timedelta(selected["CookTime"], errors="coerce")
    selected["PrepMinutes"] = prep_td.dt.total_seconds() / 60.0
    selected["CookMinutes"] = cook_td.dt.total_seconds() / 60.0
    for column in NUTRIENTS:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    record_stage(4, "Type conversion — durations in minutes, numeric features", selected)

    # Step 5: remove only rows that cannot be used by the selected numeric tree
    # experiment, plus physically invalid negative inputs or nonpositive servings.
    before_quality = len(selected)
    missing_model = selected[FEATURES].isna().any(axis=1)
    negative_model = (selected[FEATURES] < 0).any(axis=1)
    invalid_servings = selected["RecipeServings"].le(0)
    invalid = missing_model | negative_model | invalid_servings
    missing_rows = int(missing_model.sum())
    negative_rows = int(negative_model.sum())
    serving_rows = int(invalid_servings.sum())
    selected = selected.loc[~invalid].copy()
    record_stage(5, "Required-field quality filter — eligible rows", selected)
    eligible_counts = (
        selected["Class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        .rename_axis("Class").reset_index(name="eligible_rows")
    )
    eligible_counts.to_csv(table_dir / "eligible_class_counts.csv", index=False)

    # Step 6: retain all eligible rows for the data record, then choose up to
    # max_per_class per class with a fixed seed for comparable reruns.
    eligible = selected[["RecipeId", "Name", "RecipeCategory", "Class", *FEATURES]].copy()
    eligible = eligible.sort_values("RecipeId", kind="mergesort").reset_index(drop=True)
    eligible.to_csv(data_dir / "food_cleaned.csv", index=False)
    picked = []
    for label in CLASS_ORDER:
        group = eligible.loc[eligible["Class"].eq(label)]
        n = min(max_per_class, len(group))
        if n:
            picked.append(group.sample(n=n, random_state=random_state))
    if not picked:
        raise ValueError("No valid recipes remain for the four selected categories")
    sample = pd.concat(picked, ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)
    record_stage(6, "Balanced modeling sample", sample)
    if sample["Class"].nunique() < 2:
        raise ValueError("At least two target classes are required for evaluation")
    sample.to_csv(data_dir / "food_model_sample.csv", index=False)

    pd.DataFrame(DATA_DICTIONARY, columns=["column", "meaning", "unit_or_origin", "model_role"]).to_csv(
        table_dir / "data_dictionary.csv", index=False
    )

    sampled_counts = (
        sample["Class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        .rename_axis("Class").reset_index(name="model_sample_rows")
    )
    sampled_counts.to_csv(table_dir / "model_sample_class_counts.csv", index=False)

    audit_rows = [
        {"step": 1, "name": "Source audit", "rows_before": raw_rows, "rows_after": raw_rows,
         "rows_removed": 0, "detail": f"Read {raw_rows:,} real rows and {len(header)} source columns; source-level missingness exported."},
        {"step": 2, "name": "Target cohort", "rows_before": raw_rows, "rows_after": len(selected) + duplicate_rows + int(invalid.sum()),
         "rows_removed": raw_rows - (len(selected) + duplicate_rows + int(invalid.sum())),
         "detail": "Kept exact RecipeCategory values: Beverages, Dessert, Lunch/Snacks, One Dish Meal; mapped to four Class labels."},
        {"step": 3, "name": "Recipe ID deduplication", "rows_before": len(selected) + int(invalid.sum()) + duplicate_rows,
         "rows_after": len(selected) + int(invalid.sum()), "rows_removed": duplicate_rows,
         "detail": "Kept the first source row for each RecipeId before any train/test split."},
        {"step": 4, "name": "Type and duration conversion", "rows_before": before_quality, "rows_after": before_quality,
         "rows_removed": 0, "detail": "Parsed PrepTime and CookTime into minutes; nutrient and serving columns converted to numeric."},
        {"step": 5, "name": "Required-field quality filter", "rows_before": before_quality, "rows_after": len(eligible),
         "rows_removed": before_quality - len(eligible),
         "detail": f"Removed rows with any missing required feature ({missing_rows:,} rows flagged), any negative numeric feature ({negative_rows:,} flagged), or nonpositive servings ({serving_rows:,} flagged); flags may overlap."},
        {"step": 6, "name": "Balanced modeling sample", "rows_before": len(eligible), "rows_after": len(sample),
         "rows_removed": len(eligible) - len(sample),
         "detail": f"Random seed {random_state}; selected up to {max_per_class} eligible recipes per class; full eligible cohort preserved in food_cleaned.csv."},
    ]
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(table_dir / "preprocessing_audit.csv", index=False)
    pd.concat(stage_examples, ignore_index=True, sort=False).to_csv(
        table_dir / "preprocessing_stage_examples.csv", index=False
    )
    return sample, audit, eligible_counts
