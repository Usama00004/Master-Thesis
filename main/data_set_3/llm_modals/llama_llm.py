import json
import os
import re
from pathlib import Path
import kagglehub
import pandas as pd
import requests


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_SLUG = "tarekyahia/credit-g"
TARGET_COLUMN = "class"

OUTPUT_FILE = "llama_engineered_features.json"

# Local Ollama configuration
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1")

OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434"
)

# Choose: "short" or "long"
PROMPT_TYPE = "short"

# Number of attempts if the model returns invalid features
MAX_ATTEMPTS = 3

# Ollama request timeout (seconds)
REQUEST_TIMEOUT = 300


# ============================================================
# ARABIC COLUMN-NAME MAPPING
# ============================================================

ARABIC_COLUMN_NAMES = {
    "age": "العمر",
    "sex": "الجنس",
    "personal_status": "الحالة_الشخصية",
    "personal_status_and_sex": "الحالة_الشخصية_والجنس",
    "job": "الوظيفة",
    "housing": "السكن",
    "duration": "مدة_الائتمان",
    "duration_in_month": "مدة_الائتمان",
    "credit_amount": "مبلغ_الائتمان",
    "purpose": "الغرض_من_القرض",
    "checking_status": "حالة_الحساب_الجاري",
    "checking_account": "حالة_الحساب_الجاري",
    "checking_account_status": "حالة_الحساب_الجاري",
    "status_of_existing_checking_account": "حالة_الحساب_الجاري",
    "savings": "المدخرات",
    "saving": "المدخرات",
    "saving_account": "حساب_التوفير",
    "saving_accounts": "حسابات_التوفير",
    "savings_account": "حساب_التوفير",
    "savings_account_bonds": "حسابات_التوفير_والسندات",
    "present_employment_since": "مدة_العمل_الحالية",
    "employment": "مدة_العمل",
    "employment_duration": "مدة_العمل",
    "installment_rate": "نسبة_القسط",
    "installment_commitment": "نسبة_القسط",
    "installment_rate_in_percentage_of_disposable_income": "نسبة_القسط_من_الدخل_المتاح",
    "other_debtors": "مدينون_آخرون",
    "guarantors": "الضامنون",
    "other_debtors_guarantors": "المدينون_والضامنون_الآخرون",
    "present_residence_since": "مدة_الإقامة_الحالية",
    "residence_since": "مدة_الإقامة",
    "property": "الممتلكات",
    "other_installment_plans": "خطط_تقسيط_أخرى",
    "number_of_existing_credits": "عدد_القروض_الحالية",
    "number_of_existing_credits_at_this_bank": "عدد_القروض_الحالية_في_هذا_البنك",
    "existing_credits": "القروض_الحالية",
    "existing_credits_count": "عدد_القروض_الحالية",
    "num_credits": "عدد_القروض",
    "people_liable_for_maintenance": "عدد_الأشخاص_المعالين",
    "number_of_people_being_liable_to_provide_maintenance_for": "عدد_الأشخاص_المعالين",
    "num_dependents": "عدد_المعالين",
    "dependents": "عدد_المعالين",
    "telephone": "الهاتف",
    "foreign_worker": "عامل_أجنبي",
    "credit_history": "السجل_الائتماني",
    "credit_history_status": "حالة_السجل_الائتماني",
    "account_check_status": "حالة_الحساب_الجاري",
    "creditability": "الجدارة_الائتمانية",
    "credit_risk": "مخاطر_الائتمان",
    "risk": "مستوى_المخاطر",
    "credit_duration": "مدة_الائتمان",
    "credit_period": "مدة_الائتمان",
    "loan_duration": "مدة_القرض",
    "loan_amount": "مبلغ_القرض",
}


# ============================================================
# HELPER: NORMALIZE COLUMN NAMES
# ============================================================

def normalize_column_name(column):
    """Normalize column names for mapping lookup."""

    value = str(column).strip().lower()
    value = re.sub(r"[\-/]+", "_", value)
    value = re.sub(r"[^\w\s]", "", value)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value)

    return value.strip("_")


# ============================================================
# RENAME COLUMNS TO ARABIC
# ============================================================

def rename_columns_to_arabic(df, custom_mapping=None):
    """Translate predictor names while preserving target class."""

    mapping = dict(ARABIC_COLUMN_NAMES)

    if custom_mapping:
        mapping.update(custom_mapping)

    normalized_mapping = {
        normalize_column_name(key): value
        for key, value in mapping.items()
    }

    rename_map = {}
    untranslated = []

    for column in df.columns:

        # Never rename the target.
        if column == TARGET_COLUMN:
            continue

        normalized = normalize_column_name(column)

        arabic_name = normalized_mapping.get(normalized)

        if arabic_name:
            rename_map[column] = arabic_name
        else:
            untranslated.append(column)

    resulting_names = [
        rename_map.get(column, column)
        for column in df.columns
    ]

    if len(resulting_names) != len(set(resulting_names)):

        duplicates = pd.Index(resulting_names)[
            pd.Index(resulting_names).duplicated()
        ].unique().tolist()

        raise ValueError(
            f"Duplicate column names after renaming: {duplicates}. "
            "Update ARABIC_COLUMN_NAMES."
        )

    renamed_df = df.rename(columns=rename_map)

    print("\nARABIC COLUMN RENAMING:")

    for old_name, new_name in rename_map.items():
        print(f"{old_name} -> {new_name}")

    if untranslated:

        print("\nWARNING: These columns were not translated:")

        for column in untranslated:
            print(f"- {column}")

        print(
            "Add their Arabic translations to ARABIC_COLUMN_NAMES."
        )

    print("\nColumns after renaming:")
    print(renamed_df.columns.tolist())

    return renamed_df


# ============================================================
# 1. LOAD DATASET
# ============================================================

def load_dataset():

    print("DOWNLOADING GERMAN CREDIT DATASET...")

    dataset_path = Path(
        kagglehub.dataset_download(DATASET_SLUG)
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    supported_extensions = {
        ".csv",
        ".arff",
        ".xlsx",
        ".xls",
        ".parquet",
        ".data",
        ".txt"
    }

    files = [
        file for file in dataset_path.rglob("*")
        if file.is_file()
    ]

    candidates = [
        file for file in files
        if file.suffix.lower() in supported_extensions
    ]

    candidates += [
        file for file in files
        if file.suffix == "" and file.stat().st_size > 0
    ]

    candidates = list(dict.fromkeys(candidates))

    if not candidates:
        raise FileNotFoundError(
            f"No supported dataset file found in {dataset_path}"
        )

    preferred_words = (
        "german",
        "credit",
        "dataset",
        "data"
    )

    candidates.sort(
        key=lambda file: (
            not any(
                word in file.name.lower()
                for word in preferred_words
            ),
            str(file).lower()
        )
    )

    errors = []

    for data_file in candidates:

        try:

            suffix = data_file.suffix.lower()

            if suffix == ".csv":

                loaded = pd.read_csv(
                    data_file,
                    sep=None,
                    engine="python"
                )

            elif suffix in {".xlsx", ".xls"}:

                loaded = pd.read_excel(data_file)

            elif suffix == ".parquet":

                loaded = pd.read_parquet(data_file)

            elif suffix == ".arff":

                from scipy.io import arff

                raw, _ = arff.loadarff(data_file)

                loaded = pd.DataFrame(raw)

                for column in loaded.select_dtypes(
                    include=["object"]
                ).columns:

                    loaded[column] = loaded[column].apply(
                        lambda value: (
                            value.decode("utf-8")
                            if isinstance(value, bytes)
                            else value
                        )
                    )

            else:

                loaded = pd.read_csv(
                    data_file,
                    sep=r"\s+",
                    header=None,
                    comment="%"
                )

            if loaded.empty or loaded.shape[1] < 2:

                raise ValueError(
                    f"Unexpected dataset shape: {loaded.shape}"
                )

            print("\nDATASET LOADED")
            print("Dataset file:", data_file)
            print("Dataset shape:", loaded.shape)
            print("Original columns:", loaded.columns.tolist())
            print(loaded.head())

            return loaded

        except Exception as exc:

            errors.append(
                f"{data_file.name}: {exc}"
            )

    raise RuntimeError(
        "Could not load any dataset file:\n"
        + "\n".join(errors)
    )


# ============================================================
# 2. IDENTIFY TARGET — ONLY CLASS
# ============================================================

def identify_target_column(df):

    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            "Required target column 'class' was not found. "
            "No alternative target column will be used.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    print(f"\nTarget column identified: {TARGET_COLUMN}")

    return TARGET_COLUMN


# ============================================================
# 3. GET DATASET INFORMATION
# ============================================================

def get_dataset_info(df):

    info = {
        "number_of_rows": len(df),
        "number_of_columns": len(df.columns),
        "columns": []
    }

    for column in df.columns:

        info["columns"].append({

            "name": str(column),

            "dtype": str(df[column].dtype),

            "missing_values": int(
                df[column].isna().sum()
            ),

            "unique_values": int(
                df[column].nunique()
            ),

            "sample_values": (
                df[column].dropna().head(5).tolist()
            )

        })

    return info


# ============================================================
# 4. GENERATE LONG OR SHORT PROMPT
# ============================================================

def generate_feature_prompt(
    dataset_info,
    target_column,
    prompt_type="short"
):

    dataset_json = json.dumps(
        dataset_info,
        indent=2,
        default=str,
        ensure_ascii=False
    )

    short_prompt = f"""
You are an expert ML feature engineering agent.

Analyze the dataset and suggest EXACTLY 3 useful engineered features.

DATASET:
{dataset_json}

TARGET: "{target_column}"

RULES:
- Use only existing predictor columns listed in the dataset.
- Copy column names exactly as provided.
- Never use the target or identifier columns.
- Each feature must combine at least two existing columns.
- All 3 features must be different from one another.
- Never repeat feature names, formulas, or operations.
- Use valid pandas-compatible mathematical operations.
- Avoid duplicates, division by zero, and data leakage.
- Do not invent or modify column names.
- Use only information available at prediction time.
- Provide unique, descriptive Arabic feature names.
- Explain each feature's meaning in Arabic.
- Make sure all columns_used entries exist in the dataset.

OUTPUT:
Return ONLY valid JSON with exactly 3 features:

{{
  "features": [
    {{
      "feature_name": "اسم_الميزة",
      "columns_used": ["اسم_العمود_الأول", "اسم_العمود_الثاني"],
      "operation": "اسم_العمود_الأول / اسم_العمود_الثاني",
      "description": "شرح الميزة باللغة العربية."
    }}
  ]
}}
"""

    long_prompt = f"""
You are an expert machine learning feature engineering agent.

Analyze the German Credit dataset and propose EXACTLY 3
meaningful engineered features to improve prediction.

DATASET INFORMATION:
{dataset_json}

TARGET VARIABLE:
"{target_column}"

DETAILED RULES:

1. Suggest EXACTLY 3 engineered features.
2. Use only predictor columns listed in the dataset information.
3. Copy all Arabic column names exactly.
4. Never use the target directly or indirectly.
5. Never use identifier columns.
6. Each feature must combine at least two existing columns.
7. Consider ratios, differences, averages, aggregations,
   multiplication, addition, and interactions.
8. Avoid duplicate or highly redundant features.
9. Avoid meaningless mathematical operations.
10. Avoid division by zero and invalid calculations.
11. Use mathematically valid pandas-compatible operations.
12. Do not invent or modify column names.
13. Do not use information unavailable at prediction time.
14. Make all three features measure different aspects
    of the customer's financial situation.
15. Feature names must be unique and descriptive in Arabic.
16. Explain each feature's business meaning in Arabic.
17. Check that every source column exists in the dataset.
18. Never repeat feature names, formulas, or operations.

Consider available German Credit characteristics such as:
credit amount, credit duration, savings, employment duration,
age, installment rate, existing credits, housing, and
financial obligations.

OUTPUT:
Return EXACTLY 3 features and ONLY valid JSON:

{{
  "features": [
    {{
      "feature_name": "اسم_الميزة",
      "columns_used": ["اسم_العمود_الأول", "اسم_العمود_الثاني"],
      "operation": "اسم_العمود_الأول / اسم_العمود_الثاني",
      "description": "شرح معنى الميزة وقيمتها التنبؤية المحتملة."
    }}
  ]
}}
"""

    prompt_type = prompt_type.lower().strip()

    if prompt_type == "short":

        print("\nSHORT PROMPT SELECTED")

        return short_prompt

    if prompt_type == "long":

        print("\nLONG PROMPT SELECTED")

        return long_prompt

    raise ValueError(
        "Invalid prompt_type. Choose 'short' or 'long'."
    )


# ============================================================
# 5. SEND PROMPT TO LOCAL LLAMA THROUGH OLLAMA
# ============================================================

def get_llm_feature_suggestions(
    prompt,
    model=LLM_MODEL,
    host=OLLAMA_HOST
):
    """
    Send dataset information to a local LLM using Ollama.

    Returns:
        list: Suggested engineered features.
    """

    url = f"{host.rstrip('/')}/api/generate"

    feature_schema = {

        "type": "object",

        "properties": {

            "features": {

                "type": "array",

                "items": {

                    "type": "object",

                    "properties": {

                        "feature_name": {
                            "type": "string"
                        },

                        "columns_used": {

                            "type": "array",

                            "items": {
                                "type": "string"
                            },

                            "minItems": 2

                        },

                        "operation": {
                            "type": "string"
                        },

                        "description": {
                            "type": "string"
                        }

                    },

                    "required": [
                        "feature_name",
                        "columns_used",
                        "operation",
                        "description"
                    ],

                    "additionalProperties": False

                },

                "minItems": 3,
                "maxItems": 3

            }

        },

        "required": ["features"],

        "additionalProperties": False

    }

    payload = {

        "model": model,

        "prompt": prompt,

        "stream": False,

        "format": feature_schema,

        "options": {
            "temperature": 0.2
        }

    }

    print("\nCONNECTING TO LOCAL OLLAMA...")
    print("Model:", model)
    print("Host:", host)

    response = requests.post(
        url,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    llm_response = result.get(
        "response",
        ""
    ).strip()

    if not llm_response:

        raise ValueError(
            "Ollama returned an empty response."
        )

    print("\nRAW LLAMA RESPONSE:")
    print(llm_response)

    try:

        parsed_response = json.loads(
            llm_response
        )

    except json.JSONDecodeError as exc:

        raise ValueError(
            "Llama returned invalid JSON."
        ) from exc

    if not isinstance(parsed_response, dict):

        raise ValueError(
            "LLM response must be a JSON object."
        )

    if "features" not in parsed_response:

        raise ValueError(
            "LLM response does not contain a 'features' field."
        )

    features = parsed_response["features"]

    if not isinstance(features, list):

        raise ValueError(
            "'features' must be a list."
        )

    return features


# ============================================================
# 6. VALIDATE FEATURE SUGGESTIONS
# ============================================================

def validate_features(features, df, target_column):

    if not isinstance(features, list):

        raise ValueError(
            "LLM response is not a list."
        )

    if len(features) != 3:

        raise ValueError(
            f"Expected exactly 3 features, received {len(features)}."
        )

    feature_names = []

    feature_definitions = set()

    forbidden_ids = {

        "id",
        "customer_id",
        "customerid",
        "customer_number",
        "account_id",
        "record_id"

    }

    for feature in features:

        required_fields = [

            "feature_name",
            "columns_used",
            "operation",
            "description"

        ]

        if not isinstance(feature, dict):

            raise ValueError(
                "Each feature must be a JSON object."
            )

        for field in required_fields:

            if field not in feature:

                raise ValueError(
                    f"Missing required field: {field}"
                )

        feature_name = feature["feature_name"]

        columns_used = feature["columns_used"]

        operation = feature["operation"]

        description = feature["description"]

        if not isinstance(feature_name, str) or not feature_name.strip():

            raise ValueError(
                "Feature name cannot be empty."
            )

        if not isinstance(columns_used, list):

            raise ValueError(
                f"Invalid columns_used for {feature_name}."
            )

        if len(columns_used) < 2:

            raise ValueError(
                f"{feature_name} must combine at least two columns."
            )

        if not all(
            isinstance(col, str)
            for col in columns_used
        ):

            raise ValueError(
                f"Column names must be strings in {feature_name}."
            )

        if len(columns_used) != len(set(columns_used)):

            raise ValueError(
                f"Repeated source columns in {feature_name}."
            )

        if not isinstance(operation, str) or not operation.strip():

            raise ValueError(
                f"Operation is missing for {feature_name}."
            )

        if not isinstance(description, str) or not description.strip():

            raise ValueError(
                f"Description is missing for {feature_name}."
            )

        if target_column in columns_used:

            raise ValueError(
                f"Target leakage detected in {feature_name}."
            )

        if target_column in operation:

            raise ValueError(
                f"Target leakage detected in operation: {feature_name}."
            )

        for column in columns_used:

            if column not in df.columns:

                raise ValueError(
                    f"Unknown source column '{column}' "
                    f"in feature '{feature_name}'."
                )

            if column.strip().lower() in forbidden_ids:

                raise ValueError(
                    f"Identifier column used in {feature_name}."
                )

        normalized_name = feature_name.strip()

        if normalized_name in feature_names:

            raise ValueError(
                f"Duplicate feature name: {normalized_name}"
            )

        # Detect repeated definitions regardless of column order.
        definition = (

            tuple(sorted(columns_used)),

            re.sub(
                r"\s+",
                "",
                operation
            ).lower()

        )

        if definition in feature_definitions:

            raise ValueError(
                f"Duplicate feature definition: {normalized_name}"
            )

        feature_names.append(normalized_name)

        feature_definitions.add(definition)

    print("\nFeature validation successful!")

    return True


# ============================================================
# 7. GENERATE AND VALIDATE WITH RETRIES
# ============================================================

def generate_valid_features(
    prompt,
    X,
    target_column
):

    current_prompt = prompt

    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):

        print(
            f"\nFEATURE GENERATION ATTEMPT "
            f"{attempt}/{MAX_ATTEMPTS}"
        )

        try:

            features = get_llm_feature_suggestions(
                current_prompt,
                model=LLM_MODEL,
                host=OLLAMA_HOST
            )

            validate_features(
                features,
                X,
                target_column
            )

            return features

        except (
            ValueError,
            requests.exceptions.RequestException
        ) as exc:

            last_error = exc

            print("\nFEATURE GENERATION OR VALIDATION FAILED:")
            print(exc)

            if attempt < MAX_ATTEMPTS:

                current_prompt = prompt + f"""

IMPORTANT: Your previous response failed.

Error:
{str(exc)}

Generate EXACTLY 3 new features.

Requirements:
- Use only existing predictor columns.
- Never use the target variable.
- Do not repeat previous feature names.
- Do not repeat previous formulas.
- Use at least two columns per feature.
- Ensure all source columns exist.
- Return only valid JSON matching the required schema.
"""

    raise ValueError(
        f"Could not generate 3 valid unique features "
        f"after {MAX_ATTEMPTS} attempts. "
        f"Last error: {last_error}"
    )


# ============================================================
# 8. DISPLAY FEATURES
# ============================================================

def display_features(features):

    print("\n" + "=" * 70)

    print("ENGINEERED FEATURES SUGGESTED BY LLAMA")

    print("=" * 70)

    for index, feature in enumerate(features, start=1):

        print(f"\nFeature {index}")

        print(
            "Feature Name :",
            feature["feature_name"]
        )

        print(
            "Columns Used :",
            ", ".join(feature["columns_used"])
        )

        print(
            "Operation    :",
            feature["operation"]
        )

        print(
            "Description  :",
            feature["description"]
        )

        print("-" * 70)


# ============================================================
# 9. DISPLAY SOURCE COLUMN INFORMATION
# ============================================================

def display_selected_column_information(
    features,
    df
):

    print("\n" + "=" * 70)

    print("SOURCE COLUMN INFORMATION")

    print("=" * 70)

    displayed_columns = set()

    for feature in features:

        for column in feature["columns_used"]:

            if column in displayed_columns:
                continue

            displayed_columns.add(column)

            print(f"\nColumn: {column}")

            print(
                "Data type:",
                df[column].dtype
            )

            print(
                "Missing values:",
                df[column].isna().sum()
            )

            print(
                "Unique values:",
                df[column].nunique()
            )

            print(
                "Sample values:",
                df[column].dropna().head(5).tolist()
            )

    print("=" * 70)


# ============================================================
# 10. SAVE FEATURES TO JSON
# ============================================================

def save_features_to_json(features):

    output_file = Path(OUTPUT_FILE)

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {"features": features},
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nFeature suggestions saved to: "
        f"{output_file.resolve()}"
    )


# ============================================================
# 11. MAIN FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # Load original dataset
    # --------------------------------------------------------

    df = load_dataset()

    print(
        "\nOriginal dataset shape:",
        df.shape
    )

    # --------------------------------------------------------
    # Identify the exact target before renaming predictors
    # --------------------------------------------------------

    target_column = identify_target_column(df)

    # --------------------------------------------------------
    # Rename predictor columns to Arabic
    # Target remains exactly "class"
    # --------------------------------------------------------

    df = rename_columns_to_arabic(df)

    if target_column not in df.columns:

        raise ValueError(
            "Target column was unexpectedly changed "
            "during preprocessing."
        )

    print("\nDataset after Arabic renaming:")

    print(df.head())

    print("\nColumns after preprocessing:")

    print(df.columns.tolist())

    # --------------------------------------------------------
    # Remove rows with missing target values
    # --------------------------------------------------------

    df = df.dropna(
        subset=[target_column]
    ).copy()

    # --------------------------------------------------------
    # Separate predictors and target
    # --------------------------------------------------------

    X = df.drop(
        columns=[target_column]
    ).copy()

    y_original = df[target_column].copy()

    print("\nTarget variable:", target_column)

    print(
        "Feature matrix shape:",
        X.shape
    )

    print(
        "Target vector shape:",
        y_original.shape
    )

    print("\nTarget class distribution:")

    print(
        y_original.value_counts(dropna=False)
    )

    # --------------------------------------------------------
    # Send predictor information only
    # --------------------------------------------------------

    dataset_info = get_dataset_info(X)

    # --------------------------------------------------------
    # Generate selected prompt
    # --------------------------------------------------------

    prompt = generate_feature_prompt(
        dataset_info,
        target_column,
        prompt_type=PROMPT_TYPE
    )

    print("\n" + "=" * 70)

    print("SENDING DATASET INFORMATION TO LOCAL LLAMA")

    print("LLM model:", LLM_MODEL)

    print("Ollama host:", OLLAMA_HOST)

    print("Prompt type:", PROMPT_TYPE)

    print("=" * 70)

    # --------------------------------------------------------
    # Generate exactly 3 valid, unique features
    # --------------------------------------------------------

    features = generate_valid_features(
        prompt,
        X,
        target_column
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    display_features(features)

    display_selected_column_information(
        features,
        X
    )

    # --------------------------------------------------------
    # Save JSON output
    # --------------------------------------------------------

    save_features_to_json(features)

    return df, dataset_info, features


# ============================================================
# 12. SCRIPT EXECUTION
# ============================================================

if __name__ == "__main__":

    df, dataset_info, suggested_features = main()
