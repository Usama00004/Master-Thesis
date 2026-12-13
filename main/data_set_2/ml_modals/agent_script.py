
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

from sklearn.inspection import permutation_importance

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = (
    r"C:\Users\hibra\OneDrive\Desktop\Thesis_data"
    r"\Loan_status_2007-2020Q3.csv"
)

TARGET_COLUMN = "Kreditstatus"

TEST_SIZE = 0.20
RANDOM_STATE = 42

OUTPUT_DIR = Path("feature_impact_output")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. BASELINE FEATURES + THREE NEW ENGINEERED FEATURES
# ============================================================

BASELINE_FEATURES = [

    # Loan information
    "Kreditbetrag",
    "Finanzierter_Betrag",
    "Finanzierter_Betrag_Investoren",
    "Laufzeit",
    "Zinssatz",
    "Monatliche_Rate",
    "Kreditnote",
    "Kreditnote_Unterstufe",

    # Borrower information
    "Beschaeftigungsdauer",
    "Wohnverhaeltnis",
    "Jahreseinkommen",
    "Verifizierungsstatus",
    "Kreditzweck",
    "Bundesstaat",

    # Financial information
    "Schulden_Einkommens_Verhaeltnis",

    # Credit history
    "Zahlungsverzug_2_Jahre",
    "FICO_Untergrenze",
    "FICO_Obergrenze",
    "Anfragen_Letzte_6_Monate",
    "Monate_Seit_Letztem_Verzug",
    "Monate_Seit_Letztem_Eintrag",
    "Offene_Konten",
    "Oeffentliche_Eintraege",
    "Revolving_Saldo",
    "Revolving_Auslastung",
    "Konten_Gesamt",

    # Loan application information
    "Anfaenglicher_Listenstatus",
    "Antragstyp",

    # Joint application information
    "Gemeinsames_Jahreseinkommen",
    "Gemeinsames_Schulden_Einkommens_Verhaeltnis",
    "Gemeinsamer_Verifizierungsstatus",

    # Three engineered features
    "Monatliche_Rate_prozent_des_Monatsnettoeinkommens",
    "FICO_Bereichsbreite",
    "Revolving_Saldo_zu_Gesamtlimit",

    # Additional credit history
    "Inkassofaelle_12_Monate_Ohne_Medizin",
    "Oeffentliche_Insolvenzeintraege",
    "Steuerpfandrechte",

    # Second applicant information
    "ZweitAntragsteller_FICO_Untergrenze",
    "ZweitAntragsteller_FICO_Obergrenze",
    "ZweitAntragsteller_Anfragen_6_Monate",
    "ZweitAntragsteller_Hypothekenkonten",
    "ZweitAntragsteller_Offene_Konten",
    "ZweitAntragsteller_Revolving_Auslastung",
    "ZweitAntragsteller_Offene_Ratenkredite",
    "ZweitAntragsteller_Anzahl_Revolving_Konten"
]


# ============================================================
# 3. RENAME DATASET COLUMNS
# ============================================================

COLUMN_RENAME = {

    "loan_amnt": "Kreditbetrag",
    "funded_amnt": "Finanzierter_Betrag",
    "funded_amnt_inv": "Finanzierter_Betrag_Investoren",
    "term": "Laufzeit",
    "int_rate": "Zinssatz",
    "installment": "Monatliche_Rate",
    "grade": "Kreditnote",
    "sub_grade": "Kreditnote_Unterstufe",

    "emp_length": "Beschaeftigungsdauer",
    "home_ownership": "Wohnverhaeltnis",
    "annual_inc": "Jahreseinkommen",
    "verification_status": "Verifizierungsstatus",
    "purpose": "Kreditzweck",
    "addr_state": "Bundesstaat",

    "dti": "Schulden_Einkommens_Verhaeltnis",

    "delinq_2yrs": "Zahlungsverzug_2_Jahre",
    "fico_range_low": "FICO_Untergrenze",
    "fico_range_high": "FICO_Obergrenze",
    "inq_last_6mths": "Anfragen_Letzte_6_Monate",
    "mths_since_last_delinq": "Monate_Seit_Letztem_Verzug",
    "mths_since_last_record": "Monate_Seit_Letztem_Eintrag",
    "open_acc": "Offene_Konten",
    "pub_rec": "Oeffentliche_Eintraege",
    "revol_bal": "Revolving_Saldo",
    "revol_util": "Revolving_Auslastung",
    "total_acc": "Konten_Gesamt",

    "initial_list_status": "Anfaenglicher_Listenstatus",
    "application_type": "Antragstyp",

    "annual_inc_joint": "Gemeinsames_Jahreseinkommen",
    "dti_joint": "Gemeinsames_Schulden_Einkommens_Verhaeltnis",
    "verification_status_joint": "Gemeinsamer_Verifizierungsstatus",

    "collections_12_mths_ex_med": "Inkassofaelle_12_Monate_Ohne_Medizin",
    "pub_rec_bankruptcies": "Oeffentliche_Insolvenzeintraege",
    "tax_liens": "Steuerpfandrechte",

    "sec_app_fico_range_low": "ZweitAntragsteller_FICO_Untergrenze",
    "sec_app_fico_range_high": "ZweitAntragsteller_FICO_Obergrenze",
    "sec_app_inq_last_6mths": "ZweitAntragsteller_Anfragen_6_Monate",
    "sec_app_mort_acc": "ZweitAntragsteller_Hypothekenkonten",
    "sec_app_open_acc": "ZweitAntragsteller_Offene_Konten",
    "sec_app_revol_util": "ZweitAntragsteller_Revolving_Auslastung",
    "sec_app_open_act_il": "ZweitAntragsteller_Offene_Ratenkredite",
    "sec_app_num_rev_accts": "ZweitAntragsteller_Anzahl_Revolving_Konten",

    # Source column for total revolving credit limit
    "total_rev_hi_lim": "Revolving_Kreditlimit_Gesamt",

    "loan_status": "Kreditstatus"
}


# ============================================================
# 4. LOAD DATASET AND GENERATE THREE NEW FEATURES
# ============================================================

def load_dataset():

    print("\nLoading LendingClub dataset...")

    df = pd.read_csv(
        DATASET_PATH,
        low_memory=False
    )

    # --------------------------------------------------------
    # Remove the first 150,000 non-Default records.
    # Preserve all Default records.
    # --------------------------------------------------------

    if len(df) > 150000:

        default_mask = df["loan_status"] == "Default"

        # Keep all Default records.
        default_records = df[default_mask]

        # Remove first 150,000 non-Default records.
        non_default_records = df[~default_mask].iloc[150000:]

        # Combine retained records.
        df = pd.concat(
            [default_records, non_default_records]
        ).sort_index().reset_index(drop=True)

    # Remove unnecessary index column.
    df.drop(
        columns=["Unnamed: 0"],
        errors="ignore",
        inplace=True
    )

    # --------------------------------------------------------
    # Keep only Fully Paid and Default records.
    # --------------------------------------------------------

    df = df[
        df["loan_status"].isin(["Fully Paid", "Default"])
    ].copy()

    # Convert target:
    # 0 = Fully Paid
    # 1 = Default

    df["loan_status"] = df["loan_status"].map({
        "Fully Paid": 0,
        "Default": 1
    })

    # Rename original dataset columns.
    df.rename(
        columns=COLUMN_RENAME,
        inplace=True
    )

    # --------------------------------------------------------
    # CREATE THREE NEW ENGINEERED FEATURES
    # --------------------------------------------------------

    def numeric_column(column):

        return pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # FEATURE 1:
    # Monatliche_Rate_prozent_des_Monatsnettoeinkommens
    #
    # Operation:
    # Monatliche_Rate / (Jahreseinkommen / 12)
    # --------------------------------------------------------

    monthly_payment = "Monatliche_Rate"
    annual_income = "Jahreseinkommen"

    if monthly_payment in df.columns and annual_income in df.columns:

        monthly_income_denominator = (
            numeric_column(annual_income) / 12
        ).replace(0, float("nan"))

        df["Monatliche_Rate_prozent_des_Monatsnettoeinkommens"] = (
            numeric_column(monthly_payment) /
            monthly_income_denominator
        )

    else:

        print(
            "Cannot create Monatliche_Rate_prozent_des_Monatsnettoeinkommens. "
            "Missing source columns:",
            [
                c for c in [monthly_payment, annual_income]
                if c not in df.columns
            ]
        )

    # --------------------------------------------------------
    # FEATURE 2:
    # FICO_Bereichsbreite
    #
    # Operation:
    # FICO_Obergrenze - FICO_Untergrenze
    # --------------------------------------------------------

    fico_high = "FICO_Obergrenze"
    fico_low = "FICO_Untergrenze"

    if fico_high in df.columns and fico_low in df.columns:

        df["FICO_Bereichsbreite"] = (
            numeric_column(fico_high) -
            numeric_column(fico_low)
        )

    else:

        print(
            "Cannot create FICO_Bereichsbreite. "
            "Missing source columns:",
            [
                c for c in [fico_high, fico_low]
                if c not in df.columns
            ]
        )

    # --------------------------------------------------------
    # FEATURE 3:
    # Revolving_Saldo_zu_Gesamtlimit
    #
    # Operation:
    # Revolving_Saldo / Revolving_Kreditlimit_Gesamt
    # --------------------------------------------------------

    revolving_balance = "Revolving_Saldo"
    revolving_limit = "Revolving_Kreditlimit_Gesamt"

    if revolving_balance in df.columns and revolving_limit in df.columns:

        # Replace zero credit limit with NaN.
        limit_denominator = numeric_column(
            revolving_limit
        ).replace(0, float("nan"))

        df["Revolving_Saldo_zu_Gesamtlimit"] = (
            numeric_column(revolving_balance) /
            limit_denominator
        )

    else:

        print(
            "Cannot create Revolving_Saldo_zu_Gesamtlimit. "
            "Missing source columns:",
            [
                c for c in [revolving_balance, revolving_limit]
                if c not in df.columns
            ]
        )

    # --------------------------------------------------------
    # CLEAN ENGINEERED FEATURES
    # --------------------------------------------------------

    engineered_features = [
        "Monatliche_Rate_prozent_des_Monatsnettoeinkommens",
        "FICO_Bereichsbreite",
        "Revolving_Saldo_zu_Gesamtlimit"
    ]

    for feature in engineered_features:

        if feature in df.columns:

            # Replace infinity values with NaN.
            df[feature] = df[feature].replace(
                [float("inf"), float("-inf")],
                float("nan")
            )

    print("\nNew engineered features successfully created:")

    for feature in engineered_features:

        if feature in df.columns:
            print("-", feature)

    print("\nDataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 5. SELECT BASELINE + ALL THREE NEW FEATURES
# ============================================================

def select_features(df):

    print("\nSelecting baseline and engineered features...")

    available_features = [
        column
        for column in BASELINE_FEATURES
        if column in df.columns
    ]

    missing_features = [
        column
        for column in BASELINE_FEATURES
        if column not in df.columns
    ]

    if missing_features:

        print("\nFeatures not available in dataset:")

        for column in missing_features:
            print("-", column)

    if not available_features:

        raise ValueError("No features found in dataset.")

    X = df[available_features].copy()

    y = df[TARGET_COLUMN].astype(int).copy()

    # Convert percentage columns into numeric values.
    percentage_columns = [
        "Zinssatz",
        "Revolving_Auslastung",
        "ZweitAntragsteller_Revolving_Auslastung"
    ]

    for column in percentage_columns:

        if column in X.columns:

            X[column] = pd.to_numeric(
                X[column]
                .astype(str)
                .str.replace("%", "", regex=False),
                errors="coerce"
            )

    # Remove columns containing only missing values.
    X.dropna(
        axis=1,
        how="all",
        inplace=True
    )

    # Remove constant columns.
    X = X.loc[:, X.nunique(dropna=True) > 1]

    print("\nFeature selection completed.")
    print("Total selected features:", X.shape[1])
    print("Total records:", X.shape[0])

    print("\nSelected features:")

    for column in X.columns:
        print("-", column)

    print("\nTarget distribution:")

    print(
        y.value_counts()
        .reindex([0, 1], fill_value=0)
        .rename({
            0: "Fully Paid",
            1: "Default"
        })
    )

    return X, y


# ============================================================
# 6. IDENTIFY FEATURE TYPES
# ============================================================

def identify_feature_types(X):

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print("\nFeature types:")
    print("Numerical features:", len(numerical_features))
    print("Categorical features:", len(categorical_features))

    return numerical_features, categorical_features


# ============================================================
# 7. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(
    numerical_features,
    categorical_features
):

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([

        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),

        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )

    ])

    return preprocessor


# ============================================================
# 8. SPLIT DATASET
# ============================================================

def split_dataset(X, y):

    print("\nSplitting dataset...")

    # Stratification preserves original class proportions.
    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y

    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining distribution BEFORE oversampling:")

    print(
        y_train.value_counts()
        .reindex([0, 1], fill_value=0)
        .rename({
            0: "Fully Paid",
            1: "Default"
        })
    )

    print("\nTesting distribution (unchanged):")

    print(
        y_test.value_counts()
        .reindex([0, 1], fill_value=0)
        .rename({
            0: "Fully Paid",
            1: "Default"
        })
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# 9. TRAIN RANDOM FOREST CLASSIFIER WITH RANDOM OVERSAMPLING
# ============================================================

def train_model(
    X_train,
    y_train,
    numerical_features,
    categorical_features
):

    print("\nBuilding Random Forest model...")

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features
    )

    # Randomly duplicate minority-class observations.
    # sampling_strategy=1.0 creates a 1:1 class ratio.

    oversampler = RandomOverSampler(
        sampling_strategy=1.0,
        random_state=RANDOM_STATE
    )

    # Oversampling happens ONLY during model.fit().
    # Test data is never oversampled.

    model = ImbPipeline([

        (
            "preprocessor",
            preprocessor
        ),

        (
            "sampler",
            oversampler
        ),

        (
            "classifier",
            RandomForestClassifier(

                n_estimators=200,

                max_depth=15,

                min_samples_split=10,

                min_samples_leaf=5,

                random_state=RANDOM_STATE,

                n_jobs=-1

            )
        )

    ])

    print("\nTraining Random Forest Classifier...")

    model.fit(
        X_train,
        y_train
    )

    # Display class distribution after oversampling.
    sampled_indices = model.named_steps["sampler"].sample_indices_

    y_train_balanced = y_train.iloc[sampled_indices]

    print("\nTraining distribution AFTER oversampling:")

    print(
        y_train_balanced.value_counts()
        .reindex([0, 1], fill_value=0)
        .rename({
            0: "Fully Paid",
            1: "Default"
        })
    )

    print("\nRandom Forest training completed.")

    return model


# ============================================================
# 10. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    print("\n" + "=" * 60)
    print("RANDOM FOREST MODEL EVALUATION")
    print("=" * 60)

    # Predict test labels.
    y_pred = model.predict(X_test)

    # Probability of Default (class 1).
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {

        "accuracy": accuracy_score(
            y_test,
            y_pred
        ),

        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            y_prob
        ),

        "average_precision": average_precision_score(
            y_test,
            y_prob
        )

    }

    print("\nPerformance Metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Fully Paid",
                "Default"
            ],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )
    )

    return metrics


# ============================================================
# 11. FEATURE IMPORTANCE ANALYSIS
# ============================================================

def analyze_feature_importance(model, X_test, y_test):

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    # --------------------------------------------------------
    # METHOD 1: RANDOM FOREST FEATURE IMPORTANCE
    # --------------------------------------------------------

    transformed_feature_names = (
        preprocessor.get_feature_names_out()
    )

    impurity_importance = pd.DataFrame({

        "Feature": transformed_feature_names,

        "Importance": classifier.feature_importances_

    }).sort_values(
        "Importance",
        ascending=False
    )

    impurity_path = (
        OUTPUT_DIR /
        "random_forest_feature_importance.csv"
    )

    impurity_importance.to_csv(
        impurity_path,
        index=False
    )

    # Plot top 20 features.
    top_impurity = (
        impurity_importance
        .head(20)
        .sort_values("Importance")
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        top_impurity["Feature"],
        top_impurity["Importance"]
    )

    plt.xlabel("Random Forest feature importance")
    plt.ylabel("Transformed feature")

    plt.title(
        "Top 20 Random Forest Feature Importances"
    )

    plt.tight_layout()

    impurity_plot_path = (
        OUTPUT_DIR /
        "random_forest_feature_importance.png"
    )

    plt.savefig(
        impurity_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # METHOD 2: PERMUTATION IMPORTANCE
    # --------------------------------------------------------

    print("\nCalculating permutation importance...")

    permutation_result = permutation_importance(

        model,
        X_test,
        y_test,

        scoring="roc_auc",

        n_repeats=5,

        random_state=RANDOM_STATE,

        n_jobs=-1

    )

    permutation_df = pd.DataFrame({

        "Feature": X_test.columns,

        "Importance_Mean": permutation_result.importances_mean,

        "Importance_Std": permutation_result.importances_std

    }).sort_values(
        "Importance_Mean",
        ascending=False
    )

    permutation_path = (
        OUTPUT_DIR /
        "random_forest_permutation_feature_importance.csv"
    )

    permutation_df.to_csv(
        permutation_path,
        index=False
    )

    # Plot top 20 original features.
    top_permutation = (
        permutation_df
        .head(20)
        .sort_values("Importance_Mean")
    )

    plt.figure(figsize=(10, 8))

    plt.barh(

        top_permutation["Feature"],

        top_permutation["Importance_Mean"],

        xerr=top_permutation["Importance_Std"]

    )

    plt.xlabel(
        "Mean decrease in test ROC-AUC after shuffling"
    )

    plt.ylabel("Original input feature")

    plt.title(
        "Top 20 Random Forest Permutation Feature Importances"
    )

    plt.tight_layout()

    permutation_plot_path = (
        OUTPUT_DIR /
        "random_forest_permutation_feature_importance.png"
    )

    plt.savefig(
        permutation_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Display top 20 permutation features.
    print("\nTop 20 permutation feature importances:")

    print(
        permutation_df
        .head(20)
        .to_string(index=False)
    )

    print("\nFeature importance files saved:")

    print("Impurity CSV:", impurity_path.resolve())

    print("Impurity plot:", impurity_plot_path.resolve())

    print("Permutation CSV:", permutation_path.resolve())

    print("Permutation plot:", permutation_plot_path.resolve())

    return impurity_importance, permutation_df


# ============================================================
# 12. SAVE MODEL AND RESULTS
# ============================================================

def save_model(model, metrics):

    model_path = (
        OUTPUT_DIR /
        "enhanced_random_forest_oversampled.pkl"
    )

    metrics_path = (
        OUTPUT_DIR /
        "enhanced_random_forest_metrics.csv"
    )

    # Save trained model.
    joblib.dump(
        model,
        model_path
    )

    # Save evaluation metrics.
    pd.DataFrame(
        [metrics]
    ).to_csv(
        metrics_path,
        index=False
    )

    print("\nModel and evaluation results saved.")

    print("Model:", model_path.resolve())

    print("Metrics:", metrics_path.resolve())


# ============================================================
# 13. MAIN
# ============================================================

def main():

    # STEP 1: Load dataset and generate three new features.
    df = load_dataset()

    # STEP 2: Select baseline + all three new features.
    X, y = select_features(df)

    # STEP 3: Split dataset only once.
    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y
    )

    # STEP 4: Identify feature types.
    numerical_features, categorical_features = (
        identify_feature_types(X_train)
    )

    # STEP 5: Train Random Forest Classifier only ONCE.
    model = train_model(
        X_train,
        y_train,
        numerical_features,
        categorical_features
    )

    # STEP 6: Evaluate the final Random Forest model only ONCE.
    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    # STEP 7: Perform feature importance analysis.
    analyze_feature_importance(
        model,
        X_test,
        y_test
    )

    # STEP 8: Save model and evaluation results.
    save_model(
        model,
        metrics
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL RANDOM FOREST EXPERIMENT COMPLETED")
    print("=" * 70)

    print("Dataset shape:", df.shape)

    print("Total selected features:", X.shape[1])

    print("\nNew engineered features included:")

    engineered_features = [
        "Monatliche_Rate_prozent_des_Monatsnettoeinkommens",
        "FICO_Bereichsbreite",
        "Revolving_Saldo_zu_Gesamtlimit"
    ]

    for feature in engineered_features:

        if feature in X.columns:
            print("-", feature)

    print("\nTraining records before oversampling:", len(X_train))

    print("Testing records (unchanged):", len(X_test))

    print("Model: Random Forest Classifier")

    print("Number of training runs: 1")

    print("Balancing method: Random Oversampling")

    print("Training class ratio after oversampling: 1:1")

    print("\nFinal evaluation metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    return model, metrics


# ============================================================
# 14. RUN
# ============================================================

if __name__ == "__main__":

    model, metrics = main()






# import pandas as pd
# import joblib
# from pathlib import Path

# from sklearn.model_selection import train_test_split
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import OneHotEncoder

# from imblearn.pipeline import Pipeline as ImbPipeline
# from imblearn.over_sampling import RandomOverSampler

# from sklearn.ensemble import RandomForestClassifier
# from sklearn.inspection import permutation_importance

# import matplotlib.pyplot as plt

# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score,
#     average_precision_score,
#     classification_report,
#     confusion_matrix
# )


# # ============================================================
# # 1. CONFIGURATION
# # ============================================================

# DATASET_PATH = (
#     r"C:\Users\hibra\OneDrive\Desktop\Thesis_data"
#     r"\Loan_status_2007-2020Q3.csv"
# )

# TARGET_COLUMN = "Kreditstatus"

# TEST_SIZE = 0.20
# RANDOM_STATE = 42

# OUTPUT_DIR = Path("feature_impact_output")
# OUTPUT_DIR.mkdir(exist_ok=True)


# # ============================================================
# # 2. BASELINE FEATURES + THREE NEW ENGINEERED FEATURES
# # ============================================================

# BASELINE_FEATURES = [

#     # Loan information
#     "Kreditbetrag",
#     "Finanzierter_Betrag",
#     "Finanzierter_Betrag_Investoren",
#     "Laufzeit",
#     "Zinssatz",
#     "Monatliche_Rate",
#     "Kreditnote",
#     "Kreditnote_Unterstufe",

#     # Borrower information
#     "Beschaeftigungsdauer",
#     "Wohnverhaeltnis",
#     "Jahreseinkommen",
#     "Verifizierungsstatus",
#     "Kreditzweck",
#     "Bundesstaat",

#     # Financial information
#     "Schulden_Einkommens_Verhaeltnis",

#     # Credit history
#     "Zahlungsverzug_2_Jahre",
#     "FICO_Untergrenze",
#     "FICO_Obergrenze",
#     "Anfragen_Letzte_6_Monate",
#     "Monate_Seit_Letztem_Verzug",
#     "Monate_Seit_Letztem_Eintrag",
#     "Offene_Konten",
#     "Oeffentliche_Eintraege",
#     "Revolving_Saldo",
#     "Revolving_Auslastung",
#     "Konten_Gesamt",

#     # Loan application information
#     "Anfaenglicher_Listenstatus",
#     "Antragstyp",

#     # Joint application information
#     "Gemeinsames_Jahreseinkommen",
#     "Gemeinsames_Schulden_Einkommens_Verhaeltnis",
#     "Gemeinsamer_Verifizierungsstatus",

#     # New engineered features
#     "Anteil_Jaehrliche_Rate_am_Einkommen",
#     "Revolving_Utilisierung_Gesamt",
#     "FICO_Spanne",

#     # Additional credit history
#     "Inkassofaelle_12_Monate_Ohne_Medizin",
#     "Oeffentliche_Insolvenzeintraege",
#     "Steuerpfandrechte",

#     # Second applicant information
#     "ZweitAntragsteller_FICO_Untergrenze",
#     "ZweitAntragsteller_FICO_Obergrenze",
#     "ZweitAntragsteller_Anfragen_6_Monate",
#     "ZweitAntragsteller_Hypothekenkonten",
#     "ZweitAntragsteller_Offene_Konten",
#     "ZweitAntragsteller_Revolving_Auslastung",
#     "ZweitAntragsteller_Offene_Ratenkredite",
#     "ZweitAntragsteller_Anzahl_Revolving_Konten"
# ]


# # ============================================================
# # 3. RENAME DATASET COLUMNS
# # ============================================================

# COLUMN_RENAME = {

#     "loan_amnt": "Kreditbetrag",
#     "funded_amnt": "Finanzierter_Betrag",
#     "funded_amnt_inv": "Finanzierter_Betrag_Investoren",
#     "term": "Laufzeit",
#     "int_rate": "Zinssatz",
#     "installment": "Monatliche_Rate",
#     "grade": "Kreditnote",
#     "sub_grade": "Kreditnote_Unterstufe",

#     "emp_length": "Beschaeftigungsdauer",
#     "home_ownership": "Wohnverhaeltnis",
#     "annual_inc": "Jahreseinkommen",
#     "verification_status": "Verifizierungsstatus",
#     "purpose": "Kreditzweck",
#     "addr_state": "Bundesstaat",

#     "dti": "Schulden_Einkommens_Verhaeltnis",

#     "delinq_2yrs": "Zahlungsverzug_2_Jahre",
#     "fico_range_low": "FICO_Untergrenze",
#     "fico_range_high": "FICO_Obergrenze",
#     "inq_last_6mths": "Anfragen_Letzte_6_Monate",
#     "mths_since_last_delinq": "Monate_Seit_Letztem_Verzug",
#     "mths_since_last_record": "Monate_Seit_Letztem_Eintrag",
#     "open_acc": "Offene_Konten",
#     "pub_rec": "Oeffentliche_Eintraege",
#     "revol_bal": "Revolving_Saldo",
#     "revol_util": "Revolving_Auslastung",
#     "total_acc": "Konten_Gesamt",

#     "initial_list_status": "Anfaenglicher_Listenstatus",
#     "application_type": "Antragstyp",

#     "annual_inc_joint": "Gemeinsames_Jahreseinkommen",
#     "dti_joint": "Gemeinsames_Schulden_Einkommens_Verhaeltnis",
#     "verification_status_joint": "Gemeinsamer_Verifizierungsstatus",

#     "collections_12_mths_ex_med": "Inkassofaelle_12_Monate_Ohne_Medizin",
#     "pub_rec_bankruptcies": "Oeffentliche_Insolvenzeintraege",
#     "tax_liens": "Steuerpfandrechte",

#     "sec_app_fico_range_low": "ZweitAntragsteller_FICO_Untergrenze",
#     "sec_app_fico_range_high": "ZweitAntragsteller_FICO_Obergrenze",
#     "sec_app_inq_last_6mths": "ZweitAntragsteller_Anfragen_6_Monate",
#     "sec_app_mort_acc": "ZweitAntragsteller_Hypothekenkonten",
#     "sec_app_open_acc": "ZweitAntragsteller_Offene_Konten",
#     "sec_app_revol_util": "ZweitAntragsteller_Revolving_Auslastung",
#     "sec_app_open_act_il": "ZweitAntragsteller_Offene_Ratenkredite",
#     "sec_app_num_rev_accts": "ZweitAntragsteller_Anzahl_Revolving_Konten",

#     # Source column for total revolving credit limit
#     "total_rev_hi_lim": "Revolving_Kreditlimit_Gesamt",

#     "loan_status": "Kreditstatus"
# }


# # ============================================================
# # 4. LOAD DATASET AND GENERATE THREE NEW FEATURES
# # ============================================================

# def load_dataset():

#     print("\nLoading LendingClub dataset...")

#     df = pd.read_csv(
#         DATASET_PATH,
#         low_memory=False
#     )

#     # --------------------------------------------------------
#     # Remove the first 150,000 non-Default records.
#     # Preserve all Default records.
#     # --------------------------------------------------------

#     if len(df) > 150000:

#         default_mask = df["loan_status"] == "Default"

#         # Keep all Default records.
#         default_records = df[default_mask]

#         # Remove first 150,000 non-Default records.
#         non_default_records = df[~default_mask].iloc[150000:]

#         # Combine retained records.
#         df = pd.concat(
#             [default_records, non_default_records]
#         ).sort_index().reset_index(drop=True)

#     # Remove unnecessary index column.
#     df.drop(
#         columns=["Unnamed: 0"],
#         errors="ignore",
#         inplace=True
#     )

#     # --------------------------------------------------------
#     # Keep only Fully Paid and Default records.
#     # --------------------------------------------------------

#     df = df[
#         df["loan_status"].isin(["Fully Paid", "Default"])
#     ].copy()

#     # Convert target:
#     # 0 = Fully Paid
#     # 1 = Default

#     df["loan_status"] = df["loan_status"].map({
#         "Fully Paid": 0,
#         "Default": 1
#     })

#     # Rename original dataset columns.
#     df.rename(
#         columns=COLUMN_RENAME,
#         inplace=True
#     )

#     # --------------------------------------------------------
#     # CREATE THREE NEW ENGINEERED FEATURES
#     # --------------------------------------------------------

#     def numeric_column(column):

#         return pd.to_numeric(
#             df[column],
#             errors="coerce"
#         )

#     # --------------------------------------------------------
#     # FEATURE 1:
#     # Anteil_Jaehrliche_Rate_am_Einkommen
#     #
#     # Operation:
#     # (Monatliche_Rate * 12) / Jahreseinkommen
#     # --------------------------------------------------------

#     monthly_payment = "Monatliche_Rate"
#     annual_income = "Jahreseinkommen"

#     if monthly_payment in df.columns and annual_income in df.columns:

#         # Replace zero income with NaN to avoid division by zero.
#         income_denominator = numeric_column(
#             annual_income
#         ).replace(0, float("nan"))

#         df["Anteil_Jaehrliche_Rate_am_Einkommen"] = (
#             numeric_column(monthly_payment) * 12
#         ) / income_denominator

#     else:

#         print(
#             "Cannot create Anteil_Jaehrliche_Rate_am_Einkommen. "
#             "Missing source columns:",
#             [
#                 c for c in [monthly_payment, annual_income]
#                 if c not in df.columns
#             ]
#         )

#     # --------------------------------------------------------
#     # FEATURE 2:
#     # Revolving_Utilisierung_Gesamt
#     #
#     # Operation:
#     # Revolving_Saldo / Revolving_Kreditlimit_Gesamt
#     # --------------------------------------------------------

#     revolving_balance = "Revolving_Saldo"
#     revolving_limit = "Revolving_Kreditlimit_Gesamt"

#     if revolving_balance in df.columns and revolving_limit in df.columns:

#         # Replace zero credit limit with NaN.
#         limit_denominator = numeric_column(
#             revolving_limit
#         ).replace(0, float("nan"))

#         df["Revolving_Utilisierung_Gesamt"] = (
#             numeric_column(revolving_balance) / limit_denominator
#         )

#     else:

#         print(
#             "Cannot create Revolving_Utilisierung_Gesamt. "
#             "Missing source columns:",
#             [
#                 c for c in [revolving_balance, revolving_limit]
#                 if c not in df.columns
#             ]
#         )

#     # --------------------------------------------------------
#     # FEATURE 3:
#     # FICO_Spanne
#     #
#     # Operation:
#     # FICO_Obergrenze - FICO_Untergrenze
#     # --------------------------------------------------------

#     fico_high = "FICO_Obergrenze"
#     fico_low = "FICO_Untergrenze"

#     if fico_high in df.columns and fico_low in df.columns:

#         df["FICO_Spanne"] = (
#             numeric_column(fico_high) -
#             numeric_column(fico_low)
#         )

#     else:

#         print(
#             "Cannot create FICO_Spanne. "
#             "Missing source columns:",
#             [
#                 c for c in [fico_high, fico_low]
#                 if c not in df.columns
#             ]
#         )

#     # --------------------------------------------------------
#     # CLEAN ENGINEERED FEATURES
#     # --------------------------------------------------------

#     engineered_features = [
#         "Anteil_Jaehrliche_Rate_am_Einkommen",
#         "Revolving_Utilisierung_Gesamt",
#         "FICO_Spanne"
#     ]

#     for feature in engineered_features:

#         if feature in df.columns:

#             # Replace infinity values with NaN.
#             df[feature] = df[feature].replace(
#                 [float("inf"), float("-inf")],
#                 float("nan")
#             )

#     print("\nNew engineered features successfully created:")

#     for feature in engineered_features:

#         if feature in df.columns:
#             print("-", feature)

#     print("\nDataset loaded successfully.")
#     print("Dataset shape:", df.shape)

#     return df


# # ============================================================
# # 5. SELECT BASELINE + ALL THREE NEW FEATURES
# # ============================================================

# def select_features(df):

#     print("\nSelecting baseline and engineered features...")

#     available_features = [
#         column
#         for column in BASELINE_FEATURES
#         if column in df.columns
#     ]

#     missing_features = [
#         column
#         for column in BASELINE_FEATURES
#         if column not in df.columns
#     ]

#     if missing_features:

#         print("\nFeatures not available in dataset:")

#         for column in missing_features:
#             print("-", column)

#     if not available_features:

#         raise ValueError("No features found in dataset.")

#     X = df[available_features].copy()

#     y = df[TARGET_COLUMN].astype(int).copy()

#     # Convert percentage columns into numeric values.
#     percentage_columns = [
#         "Zinssatz",
#         "Revolving_Auslastung",
#         "ZweitAntragsteller_Revolving_Auslastung"
#     ]

#     for column in percentage_columns:

#         if column in X.columns:

#             X[column] = pd.to_numeric(
#                 X[column]
#                 .astype(str)
#                 .str.replace("%", "", regex=False),
#                 errors="coerce"
#             )

#     # Remove columns containing only missing values.
#     X.dropna(
#         axis=1,
#         how="all",
#         inplace=True
#     )

#     # Remove constant columns.
#     X = X.loc[:, X.nunique(dropna=True) > 1]

#     print("\nFeature selection completed.")

#     print("Total selected features:", X.shape[1])
#     print("Total records:", X.shape[0])

#     print("\nSelected features:")

#     for column in X.columns:
#         print("-", column)

#     print("\nTarget distribution:")

#     print(
#         y.value_counts()
#         .reindex([0, 1], fill_value=0)
#         .rename({
#             0: "Fully Paid",
#             1: "Default"
#         })
#     )

#     return X, y


# # ============================================================
# # 6. IDENTIFY FEATURE TYPES
# # ============================================================

# def identify_feature_types(X):

#     numerical_features = X.select_dtypes(
#         include=["number"]
#     ).columns.tolist()

#     categorical_features = X.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     print("\nFeature types:")

#     print("Numerical features:", len(numerical_features))
#     print("Categorical features:", len(categorical_features))

#     return numerical_features, categorical_features


# # ============================================================
# # 7. BUILD PREPROCESSING PIPELINE
# # ============================================================

# def build_preprocessor(
#     numerical_features,
#     categorical_features
# ):

#     numerical_pipeline = Pipeline([
#         (
#             "imputer",
#             SimpleImputer(strategy="median")
#         )
#     ])

#     categorical_pipeline = Pipeline([
#         (
#             "imputer",
#             SimpleImputer(strategy="most_frequent")
#         ),
#         (
#             "encoder",
#             OneHotEncoder(handle_unknown="ignore")
#         )
#     ])

#     preprocessor = ColumnTransformer([

#         (
#             "numerical",
#             numerical_pipeline,
#             numerical_features
#         ),

#         (
#             "categorical",
#             categorical_pipeline,
#             categorical_features
#         )

#     ])

#     return preprocessor


# # ============================================================
# # 8. SPLIT DATASET
# # ============================================================

# def split_dataset(X, y):

#     print("\nSplitting dataset...")

#     # Stratification preserves original class proportions.
#     X_train, X_test, y_train, y_test = train_test_split(

#         X,
#         y,

#         test_size=TEST_SIZE,

#         random_state=RANDOM_STATE,

#         stratify=y

#     )

#     print("\nTraining records:", len(X_train))
#     print("Testing records:", len(X_test))

#     print("\nTraining distribution BEFORE oversampling:")

#     print(
#         y_train.value_counts()
#         .reindex([0, 1], fill_value=0)
#         .rename({
#             0: "Fully Paid",
#             1: "Default"
#         })
#     )

#     print("\nTesting distribution (unchanged):")

#     print(
#         y_test.value_counts()
#         .reindex([0, 1], fill_value=0)
#         .rename({
#             0: "Fully Paid",
#             1: "Default"
#         })
#     )

#     return X_train, X_test, y_train, y_test


# # ============================================================
# # 9. TRAIN RANDOM FOREST WITH RANDOM OVERSAMPLING
# # ============================================================

# def train_model(
#     X_train,
#     y_train,
#     numerical_features,
#     categorical_features
# ):

#     print("\nBuilding Random Forest model...")

#     preprocessor = build_preprocessor(
#         numerical_features,
#         categorical_features
#     )

#     # Randomly duplicate minority-class observations.
#     # sampling_strategy=1.0 creates a 1:1 class ratio.

#     oversampler = RandomOverSampler(
#         sampling_strategy=1.0,
#         random_state=RANDOM_STATE
#     )

#     # Oversampling happens ONLY during model.fit().
#     # Test data is never oversampled.

#     model = ImbPipeline([

#         (
#             "preprocessor",
#             preprocessor
#         ),

#         (
#             "sampler",
#             oversampler
#         ),

#         (
#             "classifier",
#             RandomForestClassifier(

#                 n_estimators=200,

#                 max_depth=15,

#                 min_samples_split=10,

#                 min_samples_leaf=5,

#                 random_state=RANDOM_STATE,

#                 n_jobs=-1

#             )
#         )

#     ])

#     print("\nTraining Random Forest...")

#     model.fit(
#         X_train,
#         y_train
#     )

#     # Display class distribution after oversampling.
#     sampled_indices = model.named_steps["sampler"].sample_indices_

#     y_train_balanced = y_train.iloc[sampled_indices]

#     print("\nTraining distribution AFTER oversampling:")

#     print(
#         y_train_balanced.value_counts()
#         .reindex([0, 1], fill_value=0)
#         .rename({
#             0: "Fully Paid",
#             1: "Default"
#         })
#     )

#     print("\nRandom Forest training completed.")

#     return model


# # ============================================================
# # 10. EVALUATE MODEL
# # ============================================================

# def evaluate_model(model, X_test, y_test):

#     print("\n" + "=" * 60)
#     print("RANDOM FOREST MODEL EVALUATION")
#     print("=" * 60)

#     # Predict test labels.
#     y_pred = model.predict(X_test)

#     # Probability of Default (class 1).
#     y_prob = model.predict_proba(X_test)[:, 1]

#     metrics = {

#         "accuracy": accuracy_score(
#             y_test,
#             y_pred
#         ),

#         "precision": precision_score(
#             y_test,
#             y_pred,
#             zero_division=0
#         ),

#         "recall": recall_score(
#             y_test,
#             y_pred,
#             zero_division=0
#         ),

#         "f1_score": f1_score(
#             y_test,
#             y_pred,
#             zero_division=0
#         ),

#         "roc_auc": roc_auc_score(
#             y_test,
#             y_prob
#         ),

#         "average_precision": average_precision_score(
#             y_test,
#             y_prob
#         )

#     }

#     print("\nPerformance Metrics:")

#     for name, value in metrics.items():
#         print(f"{name}: {value:.4f}")

#     print("\nClassification Report:")

#     print(
#         classification_report(
#             y_test,
#             y_pred,
#             labels=[0, 1],
#             target_names=[
#                 "Fully Paid",
#                 "Default"
#             ],
#             zero_division=0
#         )
#     )

#     print("\nConfusion Matrix:")

#     print(
#         confusion_matrix(
#             y_test,
#             y_pred,
#             labels=[0, 1]
#         )
#     )

#     return metrics


# # ============================================================
# # 11. FEATURE IMPORTANCE ANALYSIS
# # ============================================================

# def analyze_feature_importance(model, X_test, y_test):

#     print("\n" + "=" * 60)
#     print("FEATURE IMPORTANCE ANALYSIS")
#     print("=" * 60)

#     preprocessor = model.named_steps["preprocessor"]

#     classifier = model.named_steps["classifier"]

#     # --------------------------------------------------------
#     # METHOD 1: RANDOM FOREST IMPURITY IMPORTANCE
#     # --------------------------------------------------------

#     transformed_feature_names = (
#         preprocessor.get_feature_names_out()
#     )

#     impurity_importance = pd.DataFrame({

#         "Feature": transformed_feature_names,

#         "Importance": classifier.feature_importances_

#     }).sort_values(
#         "Importance",
#         ascending=False
#     )

#     impurity_path = (
#         OUTPUT_DIR /
#         "random_forest_impurity_feature_importance.csv"
#     )

#     impurity_importance.to_csv(
#         impurity_path,
#         index=False
#     )

#     # Plot top 20 features.
#     top_impurity = (
#         impurity_importance
#         .head(20)
#         .sort_values("Importance")
#     )

#     plt.figure(figsize=(10, 8))

#     plt.barh(
#         top_impurity["Feature"],
#         top_impurity["Importance"]
#     )

#     plt.xlabel("Mean decrease in impurity")
#     plt.ylabel("Transformed feature")

#     plt.title(
#         "Top 20 Random Forest Feature Importances"
#     )

#     plt.tight_layout()

#     impurity_plot_path = (
#         OUTPUT_DIR /
#         "random_forest_impurity_feature_importance.png"
#     )

#     plt.savefig(
#         impurity_plot_path,
#         dpi=300,
#         bbox_inches="tight"
#     )

#     plt.close()

#     # --------------------------------------------------------
#     # METHOD 2: PERMUTATION IMPORTANCE
#     # --------------------------------------------------------

#     print("\nCalculating permutation importance...")

#     permutation_result = permutation_importance(

#         model,
#         X_test,
#         y_test,

#         scoring="roc_auc",

#         n_repeats=5,

#         random_state=RANDOM_STATE,

#         n_jobs=-1

#     )

#     permutation_df = pd.DataFrame({

#         "Feature": X_test.columns,

#         "Importance_Mean": permutation_result.importances_mean,

#         "Importance_Std": permutation_result.importances_std

#     }).sort_values(
#         "Importance_Mean",
#         ascending=False
#     )

#     permutation_path = (
#         OUTPUT_DIR /
#         "random_forest_permutation_feature_importance.csv"
#     )

#     permutation_df.to_csv(
#         permutation_path,
#         index=False
#     )

#     # Plot top 20 original features.
#     top_permutation = (
#         permutation_df
#         .head(20)
#         .sort_values("Importance_Mean")
#     )

#     plt.figure(figsize=(10, 8))

#     plt.barh(

#         top_permutation["Feature"],

#         top_permutation["Importance_Mean"],

#         xerr=top_permutation["Importance_Std"]

#     )

#     plt.xlabel(
#         "Mean decrease in test ROC-AUC after shuffling"
#     )

#     plt.ylabel("Original input feature")

#     plt.title(
#         "Top 20 Permutation Feature Importances"
#     )

#     plt.tight_layout()

#     permutation_plot_path = (
#         OUTPUT_DIR /
#         "random_forest_permutation_feature_importance.png"
#     )

#     plt.savefig(
#         permutation_plot_path,
#         dpi=300,
#         bbox_inches="tight"
#     )

#     plt.close()

#     # Display top 20 permutation features.
#     print("\nTop 20 permutation feature importances:")

#     print(
#         permutation_df
#         .head(20)
#         .to_string(index=False)
#     )

#     print("\nFeature importance files saved:")

#     print("Impurity CSV:", impurity_path.resolve())

#     print("Impurity plot:", impurity_plot_path.resolve())

#     print("Permutation CSV:", permutation_path.resolve())

#     print("Permutation plot:", permutation_plot_path.resolve())

#     return impurity_importance, permutation_df


# # ============================================================
# # 12. SAVE MODEL AND RESULTS
# # ============================================================

# def save_model(model, metrics):

#     model_path = (
#         OUTPUT_DIR /
#         "enhanced_random_forest_oversampled.pkl"
#     )

#     metrics_path = (
#         OUTPUT_DIR /
#         "enhanced_random_forest_metrics.csv"
#     )

#     # Save trained model.
#     joblib.dump(
#         model,
#         model_path
#     )

#     # Save evaluation metrics.
#     pd.DataFrame(
#         [metrics]
#     ).to_csv(
#         metrics_path,
#         index=False
#     )

#     print("\nModel and evaluation results saved.")

#     print("Model:", model_path.resolve())

#     print("Metrics:", metrics_path.resolve())


# # ============================================================
# # 13. MAIN
# # ============================================================

# def main():

#     # STEP 1: Load dataset and generate three new features.
#     df = load_dataset()

#     # STEP 2: Select baseline + all three new features.
#     X, y = select_features(df)

#     # STEP 3: Split dataset only once.
#     X_train, X_test, y_train, y_test = split_dataset(
#         X,
#         y
#     )

#     # STEP 4: Identify feature types.
#     numerical_features, categorical_features = (
#         identify_feature_types(X_train)
#     )

#     # STEP 5: Train Random Forest only ONCE.
#     model = train_model(
#         X_train,
#         y_train,
#         numerical_features,
#         categorical_features
#     )

#     # STEP 6: Evaluate the final model only ONCE.
#     metrics = evaluate_model(
#         model,
#         X_test,
#         y_test
#     )

#     # STEP 7: Perform feature importance analysis.
#     analyze_feature_importance(
#         model,
#         X_test,
#         y_test
#     )

#     # STEP 8: Save model and evaluation results.
#     save_model(
#         model,
#         metrics
#     )

#     # --------------------------------------------------------
#     # FINAL SUMMARY
#     # --------------------------------------------------------

#     print("\n" + "=" * 70)
#     print("FINAL RANDOM FOREST EXPERIMENT COMPLETED")
#     print("=" * 70)

#     print("Dataset shape:", df.shape)

#     print("Total selected features:", X.shape[1])

#     print("\nNew engineered features included:")

#     engineered_features = [
#         "Anteil_Jaehrliche_Rate_am_Einkommen",
#         "Revolving_Utilisierung_Gesamt",
#         "FICO_Spanne"
#     ]

#     for feature in engineered_features:

#         if feature in X.columns:
#             print("-", feature)

#     print("\nTraining records before oversampling:", len(X_train))

#     print("Testing records (unchanged):", len(X_test))

#     print("Model: Random Forest Classifier")

#     print("Number of training runs: 1")

#     print("Balancing method: Random Oversampling")

#     print("Training class ratio after oversampling: 1:1")

#     print("\nFinal evaluation metrics:")

#     for name, value in metrics.items():
#         print(f"{name}: {value:.4f}")

#     return model, metrics


# # ============================================================
# # 14. RUN
# # ============================================================

# if __name__ == "__main__":

#     model, metrics = main()
