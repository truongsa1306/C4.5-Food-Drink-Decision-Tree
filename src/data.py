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



def prepare_food_data(raw_csv, project_root, max_per_class=500, random_state=42):
    """Run the six stages in the lecturer's slides; implementation is auditable."""
    from .preprocessing_slides import prepare_food_data as prepare
    return prepare(raw_csv, project_root, max_per_class, random_state)
