
# # ============================================================
# # BaseLine : C4.5 Classifier
# # ============================================================

# 1. IMPORT LIBRARIES
import os
import glob
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import kagglehub

from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA (CSV, ARFF, EXCEL, PARQUET, DATA, TXT)
# ============================================================

GERMAN_CREDIT_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment",
    "installment_rate", "personal_status", "other_parties",
    "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class"
]


def load_dataset():
    print("DOWNLOADING GERMAN CREDIT DATASET...")
    dataset_path = Path(kagglehub.dataset_download("tarekyahia/credit-g"))
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_path}")

    supported_extensions = {".csv", ".arff", ".xlsx", ".xls", ".parquet", ".data", ".txt"}
    files = [f for f in dataset_path.rglob("*") if f.is_file()]
    candidates = [f for f in files if f.suffix.lower() in supported_extensions]
    # Some Kaggle packages contain a data file without an extension.
    candidates += [f for f in files if f.is_file() and f.suffix == "" and f.stat().st_size > 0]

    if not candidates:
        listing = "\n".join(str(f.relative_to(dataset_path)) for f in files[:100])
        raise FileNotFoundError(
            f"No supported data file found under {dataset_path}. Files found:\n{listing}"
        )

    preferred_words = ("german", "credit", "dataset", "data")
    candidates.sort(key=lambda f: (
        not any(word in f.name.lower() for word in preferred_words),
        f.suffix.lower() not in {".data", ".arff", ".csv", ".xlsx", ".parquet"},
        str(f).lower()
    ))

    errors = []
    for data_file in candidates:
        try:
            suffix = data_file.suffix.lower()
            if suffix == ".csv":
                loaded = pd.read_csv(data_file, sep=None, engine="python")
            elif suffix in {".xlsx", ".xls"}:
                loaded = pd.read_excel(data_file)
            elif suffix == ".parquet":
                loaded = pd.read_parquet(data_file)
            elif suffix == ".arff":
                from scipy.io import arff
                raw, _ = arff.loadarff(data_file)
                loaded = pd.DataFrame(raw)
                for col in loaded.select_dtypes(["object"]).columns:
                    loaded[col] = loaded[col].apply(
                        lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
                    )
            else:  # .data, .txt, or extensionless UCI-style files
                try:
                    loaded = pd.read_csv(data_file, sep=r"\s+", header=None, comment="%")
                except Exception:
                    loaded = pd.read_csv(data_file, sep=None, engine="python", header=None)
                if loaded.shape[1] == 1:
                    loaded = pd.read_csv(data_file, sep=None, engine="python", header=None, comment="%")
                if loaded.shape[1] == len(GERMAN_CREDIT_COLUMNS):
                    loaded.columns = GERMAN_CREDIT_COLUMNS
                else:
                    # If the file has a header, retry using it.
                    try:
                        with_header = pd.read_csv(data_file, sep=None, engine="python", comment="%")
                        if with_header.shape[1] > 1:
                            loaded = with_header
                    except Exception:
                        pass

            if loaded.empty or loaded.shape[1] < 2:
                raise ValueError(f"Loaded data has an unexpected shape: {loaded.shape}")

            print("\nDATASET LOADED")
            print("Dataset directory:", dataset_path)
            print("Dataset file:", data_file)
            print("Dataset shape:", loaded.shape)
            print("\nCOLUMNS:", list(loaded.columns))
            print("\nFIRST FIVE ROWS")
            print(loaded.head())
            return loaded
        except Exception as exc:
            errors.append(f"{data_file.name}: {exc}")

    raise RuntimeError(
        "Found files in the Kaggle dataset directory, but none could be loaded.\n" +
        "\n".join(errors)
    )


df = load_dataset()


# ============================================================
# 3. IDENTIFY TARGET COLUMN
# ============================================================

target_column = "class"

# Verify that the target column exists.
if target_column not in df.columns:
    raise ValueError(
        f"Target column '{target_column}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )

print("\nTARGET COLUMN:", target_column)

# Remove rows with missing target values.
df = df.dropna(subset=[target_column]).copy()

# Separate features and target.
X = df.drop(columns=[target_column]).copy()
y_original = df[target_column].copy()



# ============================================================
# 4. DATA QUALITY ASSESSMENT
# ============================================================

print("\n" + "=" * 60)
print("DATA QUALITY ASSESSMENT")
print("=" * 60)

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

numeric_columns = X.select_dtypes(include=[np.number]).columns

if len(numeric_columns) > 0:
    print("\nInfinite values in numeric columns:")
    print(
        pd.Series(
            np.isinf(X[numeric_columns]).sum(),
            index=numeric_columns
        )
    )


# ============================================================
# 5. DATA CLEANING
# ============================================================

print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

# Remove duplicate records.
combined = pd.concat(
    [X, y_original.rename(target_column)],
    axis=1
)

combined = combined.drop_duplicates().reset_index(drop=True)

X = combined.drop(columns=[target_column]).copy()
y_original = combined[target_column].copy()

# Replace positive and negative infinity with missing values.
for column in X.select_dtypes(include=[np.number]).columns:
    X[column] = X[column].replace(
        [np.inf, -np.inf],
        np.nan
    )

# Normalize categorical values without encoding them.
for column in X.columns:
    if (
        pd.api.types.is_object_dtype(X[column])
        or isinstance(X[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(X[column].dtype)
    ):
        X[column] = X[column].apply(
            lambda value: (
                str(value).strip()
                if pd.notna(value)
                else np.nan
            )
        )

# Reset row indices.
X = X.reset_index(drop=True)
y_original = y_original.reset_index(drop=True)

print("Cleaned feature shape:", X.shape)
print("Target distribution:")
print(y_original.value_counts(dropna=False))


# ============================================================
# 6. ENCODE TARGET ONLY
# ============================================================

# C4.5 can directly process categorical predictor variables.
# Therefore, predictor columns are NOT one-hot encoded.
# Only the target is converted to integer class labels.

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_original.astype(str))

class_names = label_encoder.classes_

print("\nTarget class encoding:")
for index, class_name in enumerate(class_names):
    print(f"{class_name} -> {index}")

if len(class_names) < 2:
    raise ValueError("The target must contain at least two classes.")


# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)

y_train = np.asarray(y_train, dtype=int)
y_test = np.asarray(y_test, dtype=int)

print("\nTRAINING SET:", X_train.shape)
print("TEST SET:", X_test.shape)


# ============================================================
# 8. C4.5 DECISION TREE IMPLEMENTATION
# ============================================================

class C45DecisionTree:

    def __init__(
        self,
        min_samples_split=4,
        min_samples_leaf=2,
        max_depth=20,
        confidence_factor=0.25,
        min_gain=1e-8
    ):
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.confidence_factor = confidence_factor
        self.min_gain = min_gain

        self.tree = None
        self.classes_ = None
        self.feature_importances_ = {}
        self.n_features_in_ = 0

        # Normal quantile corresponding to the confidence factor.
        # This is used as a practical approximation for
        # pessimistic-error pruning.
        self.z_value = 0.67448975

    # --------------------------------------------------------
    # ENTROPY
    # --------------------------------------------------------

    @staticmethod
    def entropy_from_counts(counts):
        counts = np.asarray(counts, dtype=float)
        total = counts.sum()

        if total <= 0:
            return 0.0

        probabilities = counts[counts > 0] / total

        return float(
            -np.sum(probabilities * np.log2(probabilities))
        )

    def weighted_class_counts(self, y, weights, indices):
        return np.bincount(
            y[indices],
            weights=weights[indices],
            minlength=len(self.classes_)
        )

    def entropy_at_indices(self, y, weights, indices):
        counts = self.weighted_class_counts(
            y, weights, indices
        )
        return self.entropy_from_counts(counts)

    # --------------------------------------------------------
    # SPLIT INFORMATION
    # --------------------------------------------------------

    def split_information(self, branch_weights, missing_weight=0.0):
        values = [
            float(weight)
            for weight in branch_weights
            if weight > 0
        ]

        if missing_weight > 0:
            values.append(float(missing_weight))

        total = sum(values)

        if total <= 0:
            return 0.0

        result = 0.0

        for value in values:
            probability = value / total
            result -= probability * math.log2(probability)

        return result

    # --------------------------------------------------------
    # EVALUATE A CANDIDATE SPLIT
    # --------------------------------------------------------

    def evaluate_split(
        self,
        X,
        y,
        weights,
        indices,
        feature,
        split_type,
        threshold=None
    ):

        values = X.iloc[indices][feature].to_numpy()
        missing_mask = pd.isna(values)

        known_indices = indices[~missing_mask]
        missing_indices = indices[missing_mask]

        if len(known_indices) == 0:
            return None

        total_weight = float(weights[indices].sum())
        known_weight = float(weights[known_indices].sum())
        missing_weight = float(weights[missing_indices].sum())

        if total_weight <= 0 or known_weight <= 0:
            return None

        # Split branches using original dataset row indices.
        known_values = X.iloc[known_indices][feature].to_numpy()

        branches = {}

        if split_type == "numeric":

            left_indices = known_indices[
                known_values.astype(float) <= threshold
            ]

            right_indices = known_indices[
                known_values.astype(float) > threshold
            ]

            branches["le"] = left_indices
            branches["gt"] = right_indices

        else:

            for category in pd.unique(known_values):
                branch_indices = known_indices[
                    known_values == category
                ]

                branches[category] = branch_indices

        # Remove empty branches.
        branches = {
            branch: branch_indices
            for branch, branch_indices in branches.items()
            if len(branch_indices) > 0
        }

        if len(branches) < 2:
            return None

        branch_weights = {
            branch: float(weights[branch_indices].sum())
            for branch, branch_indices in branches.items()
        }

        if any(
            weight < self.min_samples_leaf
            for weight in branch_weights.values()
        ):
            return None

        # Calculate the entropy of known observations.
        parent_entropy = self.entropy_at_indices(
            y,
            weights,
            known_indices
        )

        conditional_entropy = 0.0

        for branch, branch_indices in branches.items():

            branch_weight = branch_weights[branch]

            branch_entropy = self.entropy_at_indices(
                y,
                weights,
                branch_indices
            )

            conditional_entropy += (
                branch_weight / known_weight
            ) * branch_entropy

        # Information gain adjusted for missing observations.
        raw_gain = parent_entropy - conditional_entropy

        gain = (known_weight / total_weight) * raw_gain

        # Gain ratio.
        split_info = self.split_information(
            list(branch_weights.values()),
            missing_weight
        )

        if split_info <= 0:
            return None

        gain_ratio = gain / split_info

        if gain <= self.min_gain:
            return None

        # Branch priors are used to distribute missing values.
        priors = {
            branch: branch_weights[branch] / known_weight
            for branch in branches
        }

        return {
            "feature": feature,
            "split_type": split_type,
            "threshold": threshold,
            "branches": branches,
            "branch_weights": branch_weights,
            "priors": priors,
            "gain": float(gain),
            "gain_ratio": float(gain_ratio),
            "known_weight": known_weight,
            "missing_weight": missing_weight
        }

    # --------------------------------------------------------
    # GENERATE NUMERIC THRESHOLDS
    # --------------------------------------------------------

    def numeric_thresholds(
        self,
        X,
        y,
        weights,
        indices,
        feature
    ):

        values = X.iloc[indices][feature].to_numpy()
        missing_mask = pd.isna(values)

        known_indices = indices[~missing_mask]

        if len(known_indices) < 2:
            return []

        numeric_values = pd.to_numeric(
            X.iloc[known_indices][feature],
            errors="coerce"
        ).to_numpy(dtype=float)

        valid_mask = np.isfinite(numeric_values)

        known_indices = known_indices[valid_mask]
        numeric_values = numeric_values[valid_mask]

        if len(known_indices) < 2:
            return []

        order = np.argsort(numeric_values, kind="mergesort")

        sorted_values = numeric_values[order]
        sorted_indices = known_indices[order]
        sorted_y = y[sorted_indices]

        thresholds = []

        for i in range(len(sorted_values) - 1):

            left_value = sorted_values[i]
            right_value = sorted_values[i + 1]

            if left_value == right_value:
                continue

            # Consider boundaries where adjacent class labels differ.
            if sorted_y[i] != sorted_y[i + 1]:
                threshold = left_value + (
                    right_value - left_value
                ) / 2.0

                thresholds.append(float(threshold))

        # Fallback if no adjacent class changes were found.
        if not thresholds:
            unique_values = np.unique(sorted_values)

            for i in range(len(unique_values) - 1):
                threshold = unique_values[i] + (
                    unique_values[i + 1] - unique_values[i]
                ) / 2.0

                thresholds.append(float(threshold))

        return thresholds

    # --------------------------------------------------------
    # GENERATE CANDIDATE SPLITS
    # --------------------------------------------------------

    def get_candidates(
        self,
        X,
        y,
        weights,
        indices,
        features
    ):

        candidates = []

        for feature in features:

            column = X[feature]

            is_numeric = pd.api.types.is_numeric_dtype(
                column.dtype
            )

            if is_numeric:

                thresholds = self.numeric_thresholds(
                    X,
                    y,
                    weights,
                    indices,
                    feature
                )

                for threshold in thresholds:

                    candidate = self.evaluate_split(
                        X,
                        y,
                        weights,
                        indices,
                        feature,
                        "numeric",
                        threshold
                    )

                    if candidate is not None:
                        candidates.append(candidate)

            else:

                candidate = self.evaluate_split(
                    X,
                    y,
                    weights,
                    indices,
                    feature,
                    "categorical"
                )

                if candidate is not None:
                    candidates.append(candidate)

        return candidates

    # --------------------------------------------------------
    # SELECT SPLIT USING C4.5 GAIN-RATIO PRINCIPLE
    # --------------------------------------------------------

    def select_best_split(self, candidates):

        if not candidates:
            return None

        average_gain = np.mean([
            candidate["gain"]
            for candidate in candidates
        ])

        # C4.5 first filters splits by average information gain,
        # then selects the candidate with the best gain ratio.
        eligible = [
            candidate
            for candidate in candidates
            if candidate["gain"] >= average_gain
        ]

        if not eligible:
            eligible = candidates

        return max(
            eligible,
            key=lambda candidate: candidate["gain_ratio"]
        )

    # --------------------------------------------------------
    # CREATE LEAF
    # --------------------------------------------------------

    def make_leaf(self, y, weights, indices):

        counts = np.bincount(
            y[indices],
            weights=weights[indices],
            minlength=len(self.classes_)
        )

        total = counts.sum()

        if total <= 0:
            probabilities = np.ones(
                len(self.classes_),
                dtype=float
            ) / len(self.classes_)
        else:
            probabilities = counts / total

        return {
            "type": "leaf",
            "counts": counts,
            "probabilities": probabilities,
            "prediction": int(np.argmax(probabilities)),
            "weight": float(total)
        }

    # --------------------------------------------------------
    # BUILD TREE
    # --------------------------------------------------------

    def build_tree(
        self,
        X,
        y,
        weights,
        indices,
        features,
        depth=0
    ):

        current_counts = self.weighted_class_counts(
            y,
            weights,
            indices
        )

        current_weight = float(current_counts.sum())

        # Stop if node is pure.
        if np.count_nonzero(current_counts > 1e-12) <= 1:
            return self.make_leaf(y, weights, indices)

        # Stop if the node is too small.
        if current_weight < self.min_samples_split:
            return self.make_leaf(y, weights, indices)

        # Stop if maximum depth has been reached.
        if depth >= self.max_depth:
            return self.make_leaf(y, weights, indices)

        if not features:
            return self.make_leaf(y, weights, indices)

        candidates = self.get_candidates(
            X,
            y,
            weights,
            indices,
            features
        )

        best_split = self.select_best_split(candidates)

        if best_split is None:
            return self.make_leaf(y, weights, indices)

        feature = best_split["feature"]

        node = {
            "type": "node",
            "feature": feature,
            "split_type": best_split["split_type"],
            "threshold": best_split["threshold"],
            "gain": best_split["gain"],
            "gain_ratio": best_split["gain_ratio"],
            "priors": best_split["priors"],
            "counts": current_counts,
            "children": {}
        }

        # Weighted information gain contribution.
        self.feature_importances_[feature] = (
            self.feature_importances_.get(feature, 0.0)
            + best_split["gain"] * current_weight
        )

        # Categorical features are not reused below the split.
        # Numeric features can be used again with a different threshold.
        if best_split["split_type"] == "categorical":
            remaining_features = [
                item for item in features
                if item != feature
            ]
        else:
            remaining_features = features.copy()

        values = X.iloc[indices][feature].to_numpy()
        missing_mask = pd.isna(values)
        missing_indices = indices[missing_mask]

        # Each child receives a full-length weight array.
        # This is essential: indices always refer to the original
        # rows in X and y, never to a compacted local array.
        for branch, branch_indices in best_split["branches"].items():

            prior = best_split["priors"][branch]

            child_weights = np.zeros(
                len(y),
                dtype=float
            )

            child_weights[branch_indices] = (
                weights[branch_indices]
            )

            # Fractionally distribute missing observations.
            if len(missing_indices) > 0:
                child_weights[missing_indices] = (
                    weights[missing_indices] * prior
                )

            child_indices = np.flatnonzero(
                child_weights > 0
            )

            node["children"][branch] = self.build_tree(
                X,
                y,
                child_weights,
                child_indices,
                remaining_features,
                depth + 1
            )

        return node

    # --------------------------------------------------------
    # WILSON UPPER ERROR ESTIMATE
    # --------------------------------------------------------

    def wilson_upper_error(self, errors, total):

        if total <= 0:
            return 0.0

        errors = max(0.0, min(float(errors), float(total)))

        p = errors / total
        z = self.z_value
        z2 = z * z

        denominator = 1.0 + z2 / total

        center = p + z2 / (2.0 * total)

        margin = z * math.sqrt(
            (p * (1.0 - p) / total)
            + (z2 / (4.0 * total * total))
        )

        upper_probability = (
            center + margin
        ) / denominator

        return upper_probability * total

    # --------------------------------------------------------
    # ESTIMATED PRUNING ERROR
    # --------------------------------------------------------

    def estimate_leaf_errors(self, node):

        counts = np.asarray(node["counts"], dtype=float)
        total = float(counts.sum())

        if total <= 0:
            return 0.0

        errors = total - float(np.max(counts))

        return self.wilson_upper_error(
            errors,
            total
        )

    def estimate_subtree_errors(self, node):

        if node["type"] == "leaf":
            return self.estimate_leaf_errors(node)

        return sum(
            self.estimate_subtree_errors(child)
            for child in node["children"].values()
        )

    # --------------------------------------------------------
    # PESSIMISTIC-ERROR-STYLE POST-PRUNING
    # --------------------------------------------------------

    def prune_tree(self, node):

        if node["type"] == "leaf":
            return node

        for branch in list(node["children"].keys()):
            node["children"][branch] = self.prune_tree(
                node["children"][branch]
            )

        subtree_error = self.estimate_subtree_errors(node)
        leaf_error = self.estimate_leaf_errors(node)

        # Replace subtree with a leaf when the estimated leaf error
        # is no worse than the estimated subtree error.
        if leaf_error <= subtree_error + 1e-10:

            counts = np.asarray(node["counts"], dtype=float)
            total = counts.sum()

            if total <= 0:
                probabilities = np.ones(
                    len(self.classes_),
                    dtype=float
                ) / len(self.classes_)
            else:
                probabilities = counts / total

            return {
                "type": "leaf",
                "counts": counts,
                "probabilities": probabilities,
                "prediction": int(np.argmax(probabilities)),
                "weight": float(total)
            }

        return node

    # --------------------------------------------------------
    # FIT
    # --------------------------------------------------------

    def fit(self, X, y):

        X = X.reset_index(drop=True).copy()
        y = np.asarray(y, dtype=int)

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of rows."
            )

        if len(y) == 0:
            raise ValueError("Training data is empty.")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.feature_importances_ = {}

        # Full-length weights are maintained throughout recursion.
        weights = np.ones(len(y), dtype=float)

        indices = np.arange(len(y), dtype=int)
        features = list(X.columns)

        print("\nBUILDING C4.5 DECISION TREE...")

        self.tree = self.build_tree(
            X,
            y,
            weights,
            indices,
            features
        )

        print("APPLYING POST-PRUNING...")

        self.tree = self.prune_tree(self.tree)

        total_importance = sum(
            self.feature_importances_.values()
        )

        if total_importance > 0:
            self.feature_importances_ = {
                feature: importance / total_importance
                for feature, importance
                in self.feature_importances_.items()
            }

        return self

    # --------------------------------------------------------
    # PREDICTION FOR ONE OBSERVATION
    # --------------------------------------------------------

    def predict_proba_one(self, node, row):

        if node["type"] == "leaf":
            return np.asarray(
                node["probabilities"],
                dtype=float
            )

        feature = node["feature"]
        value = row[feature]

        # Missing values: combine child probabilities according
        # to the branch priors.
        if pd.isna(value):

            result = np.zeros(
                len(self.classes_),
                dtype=float
            )

            for branch, child in node["children"].items():

                prior = node["priors"][branch]

                result += prior * self.predict_proba_one(
                    child,
                    row
                )

            total = result.sum()

            if total > 0:
                return result / total

            counts = np.asarray(node["counts"], dtype=float)
            return counts / counts.sum()

        if node["split_type"] == "numeric":

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                return self.node_probabilities(node)

            branch = (
                "le"
                if numeric_value <= node["threshold"]
                else "gt"
            )

        else:
            branch = value

        # Unseen categorical values fall back to the node distribution.
        if branch not in node["children"]:
            return self.node_probabilities(node)

        return self.predict_proba_one(
            node["children"][branch],
            row
        )

    def node_probabilities(self, node):

        counts = np.asarray(node["counts"], dtype=float)
        total = counts.sum()

        if total <= 0:
            return np.ones(
                len(self.classes_),
                dtype=float
            ) / len(self.classes_)

        return counts / total

    # --------------------------------------------------------
    # PREDICT PROBABILITIES
    # --------------------------------------------------------

    def predict_proba(self, X):

        if self.tree is None:
            raise ValueError("The model has not been fitted.")

        X = X.reset_index(drop=True)

        probabilities = np.vstack([
            self.predict_proba_one(
                self.tree,
                X.iloc[index]
            )
            for index in range(len(X))
        ])

        return probabilities

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return self.classes_[
            np.argmax(probabilities, axis=1)
        ]

    # --------------------------------------------------------
    # TREE STATISTICS
    # --------------------------------------------------------

    def tree_statistics(self, node=None, depth=0):

        if node is None:
            node = self.tree

        if node["type"] == "leaf":
            return {
                "nodes": 1,
                "leaves": 1,
                "depth": depth
            }

        child_stats = [
            self.tree_statistics(child, depth + 1)
            for child in node["children"].values()
        ]

        return {
            "nodes": 1 + sum(
                stats["nodes"]
                for stats in child_stats
            ),
            "leaves": sum(
                stats["leaves"]
                for stats in child_stats
            ),
            "depth": max(
                stats["depth"]
                for stats in child_stats
            )
        }


# ============================================================
# 9. TRAIN C4.5 MODEL
# ============================================================

print("\n" + "=" * 60)
print("C4.5 MODEL TRAINING")
print("=" * 60)

model = C45DecisionTree(
    min_samples_split=4,
    min_samples_leaf=2,
    max_depth=20,
    confidence_factor=0.25
)

model.fit(X_train, y_train)


# ============================================================
# 10. MODEL PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("C4.5 MODEL EVALUATION")
print("=" * 60)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# ROC-AUC is available for binary classification.
if len(model.classes_) == 2:

    try:
        auc = roc_auc_score(
            y_test,
            y_probability[:, 1]
        )

        print(f"ROC-AUC:   {auc:.4f}")

    except ValueError:
        print("ROC-AUC could not be calculated.")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=[str(name) for name in class_names],
        zero_division=0
    )
)


# ============================================================
# 12. TREE STRUCTURE
# ============================================================

statistics = model.tree_statistics()

print("\n" + "=" * 60)
print("C4.5 TREE STRUCTURE")
print("=" * 60)

print("Total nodes:", statistics["nodes"])
print("Leaf nodes:", statistics["leaves"])
print("Tree depth:", statistics["depth"])


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

importance_df = pd.DataFrame(
    list(model.feature_importances_.items()),
    columns=["Feature", "Importance"]
)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print(importance_df.to_string(index=False))


# ============================================================
# 14. ACTUAL VS PREDICTED RESULTS
# ============================================================

results = pd.DataFrame({
    "Actual": label_encoder.inverse_transform(y_test),
    "Predicted": label_encoder.inverse_transform(y_pred)
})

print("\nACTUAL VS PREDICTED")
print(results.head(20).to_string(index=False))


# ============================================================
# 15. SAVE RESULTS
# ============================================================

results.to_csv(
    "c45_predictions.csv",
    index=False
)

importance_df.to_csv(
    "c45_feature_importance.csv",
    index=False
)

print("\nFiles saved:")
print("- c45_predictions.csv")
print("- c45_feature_importance.csv")

print("\nC4.5 TRAINING AND EVALUATION COMPLETED.")



# # # ============================================================
# # # BaseLine : XGBoost 
# # # ============================================================

# import kagglehub
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from scipy.io import arff
# from sklearn.model_selection import train_test_split
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.impute import SimpleImputer
# from xgboost import XGBClassifier
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, classification_report,
#     confusion_matrix
# )

# # ============================================================
# # 1. LOAD DATASET
# # ============================================================

# def load_dataset():

#     path = kagglehub.dataset_download("tarekyahia/credit-g")
#     files = [f for f in Path(path).rglob("*") if f.is_file()]

#     print("Available files:", [f.name for f in files])

#     if not files:
#         raise FileNotFoundError("Dataset directory is empty.")

#     file = next(
#         (f for f in files if f.suffix.lower() in
#          [".csv", ".arff", ".xlsx", ".xls", ".parquet"]),
#         None
#     )

#     if file is None:
#         raise ValueError("No recognized dataset file found.")

#     ext = file.suffix.lower()

#     if ext == ".csv":
#         df = pd.read_csv(file)

#     elif ext == ".arff":
#         data, _ = arff.loadarff(file)
#         df = pd.DataFrame(data)
#         for col in df.select_dtypes(include="object"):
#             df[col] = df[col].apply(
#                 lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
#             )

#     elif ext in [".xlsx", ".xls"]:
#         df = pd.read_excel(file)

#     else:
#         df = pd.read_parquet(file)

#     print("\nDataset loaded successfully!")
#     print("File:", file.name)
#     print("Shape:", df.shape)

#     return df

# # ============================================================
# # 2. DATA QUALITY ASSESSMENT
# # ============================================================

# def data_quality_check(df, target_column="class"):

#     print("\n" + "=" * 60)
#     print("DATA QUALITY ASSESSMENT")
#     print("=" * 60)
#     print("\nDATASET STRUCTURE")
#     print("Rows:", df.shape[0])
#     print("Columns:", df.shape[1])
#     print("\nData Types:\n", df.dtypes)
#     df.info()

#     missing = pd.DataFrame({
#         "Missing_Count": df.isnull().sum(),
#         "Missing_Percentage": df.isnull().mean() * 100
#     })

#     print("\nMISSING VALUE ANALYSIS\n", missing)

#     duplicates = df.duplicated().sum()
#     print("\nDUPLICATE RECORDS:", duplicates)

#     print("\nTARGET DISTRIBUTION")
#     if target_column in df.columns:
#         print(df[target_column].value_counts(dropna=False))
#         print(df[target_column].value_counts(normalize=True) * 100)
#     else:
#         print(f"Target '{target_column}' not found.")

#     numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
#     numeric_cols = [c for c in numeric_cols if c != target_column]

#     print("\nNUMERICAL FEATURE ANALYSIS")
#     numerical_report = df[numeric_cols].describe().T
#     print(numerical_report)

#     categorical_cols = df.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     categorical_cols = [c for c in categorical_cols if c != target_column]

#     print("\nCATEGORICAL FEATURE ANALYSIS")
#     for col in categorical_cols:
#         print(f"\n{col} | Unique Values: {df[col].nunique()}")
#         print(df[col].value_counts(dropna=False))

#     outliers = []
#     for col in numeric_cols:
#         q1, q3 = df[col].quantile([0.25, 0.75])
#         iqr = q3 - q1
#         lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
#         count = ((df[col] < lower) | (df[col] > upper)).sum()

#         outliers.append({
#             "Feature": col,
#             "Outlier_Count": count,
#             "Outlier_Percentage": count / len(df) * 100,
#             "Lower_Bound": lower,
#             "Upper_Bound": upper
#         })

#     outlier_report = pd.DataFrame(outliers)

#     print("\nOUTLIER DETECTION (IQR)")
#     print(outlier_report.to_string(index=False)
#           if not outlier_report.empty else "No numerical features.")

#     correlation = df[numeric_cols].corr() if len(numeric_cols) >= 2 else pd.DataFrame()

#     print("\nNUMERICAL CORRELATION")
#     print(correlation.round(3) if not correlation.empty else "Not enough numerical features.")

#     if not correlation.empty:
#         upper = correlation.where(
#             np.triu(np.ones(correlation.shape), k=1).astype(bool)
#         )

#         print("\nHIGHLY CORRELATED FEATURES (>= 0.80)")
#         for col in upper.columns:
#             for row in upper.index:
#                 value = upper.loc[row, col]
#                 if pd.notna(value) and abs(value) >= 0.80:
#                     print(f"{row} <-> {col}: {value:.3f}")

#     feature_cols = [c for c in df.columns if c != target_column]

#     constant_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) <= 1
#     ]

#     binary_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) == 2
#     ]

#     print("\nFEATURE VARIABILITY")
#     print("Constant Features:", constant_features)
#     print("Binary Features:", binary_features)

#     print("\nINVALID NUMERICAL VALUES")
#     if numeric_cols:
#         print("Negative Values:\n", (df[numeric_cols] < 0).sum())
#         print("Infinite Values:\n", pd.Series({
#             c: np.isinf(df[c]).sum() for c in numeric_cols
#         }))

#     summary = {
#         "Total_Rows": len(df),
#         "Total_Columns": len(df.columns),
#         "Total_Missing_Values": int(df.isnull().sum().sum()),
#         "Total_Duplicates": int(duplicates),
#         "Numeric_Features": len(numeric_cols),
#         "Categorical_Features": len(categorical_cols),
#         "Constant_Features": len(constant_features),
#         "Potential_Outliers": (
#             int(outlier_report["Outlier_Count"].sum())
#             if not outlier_report.empty else 0
#         )
#     }

#     print("\nDATA QUALITY SUMMARY")
#     for key, value in summary.items():
#         print(f"{key}: {value}")

#     print("\nData quality assessment completed!")

#     return {
#         "summary": summary,
#         "missing_report": missing,
#         "numerical_report": numerical_report,
#         "outlier_report": outlier_report,
#         "correlation": correlation,
#         "constant_features": constant_features
#     }

# # ============================================================
# # 3. DATA CLEANING
# # ============================================================

# def data_cleaning(df, target_column="class"):

#     df = df.copy()
#     df.drop_duplicates(inplace=True)
#     df.replace([np.inf, -np.inf], np.nan, inplace=True)

#     for col in df.select_dtypes(include="object"):
#         df[col] = df[col].str.strip()

#     if target_column not in df.columns:
#         raise ValueError(f"Target column '{target_column}' not found.")

#     df.dropna(subset=[target_column], inplace=True)

#     constant_cols = [
#         c for c in df.columns
#         if c != target_column and df[c].nunique(dropna=False) <= 1
#     ]

#     df.drop(columns=constant_cols, inplace=True)

#     print("\nDATA CLEANING COMPLETED")
#     print("Final Shape:", df.shape)
#     print("Missing Values:", df.isnull().sum().sum())
#     print("Duplicates:", df.duplicated().sum())
#     print("Removed Constant Features:", constant_cols)

#     return df

# # ============================================================
# # 4. PREPARE MACHINE LEARNING DATA
# # ============================================================

# def prepare_ml_data(df, target_column="class"):

#     X = df.drop(columns=[target_column])
    
#     # German Credit: Good = 0, Bad = 1
#     target = df[target_column].astype(str).str.strip().str.lower()

#     if not target.isin(["good", "bad"]).all():
#         raise ValueError(
#             "Unexpected target labels. Expected 'good' and 'bad'."
#         )

#     y = (target == "bad").astype(int)

#     numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
#     categorical_cols = X.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     numeric_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="median"))
#     ])

#     categorical_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("encoder", OneHotEncoder(handle_unknown="ignore"))
#     ])

#     preprocessor = ColumnTransformer([
#         ("numeric", numeric_pipeline, numeric_cols),
#         ("categorical", categorical_pipeline, categorical_cols)
#     ])

#     return X, y, preprocessor

# # ============================================================
# # 5. TRAIN-TEST SPLIT
# # ============================================================

# def split_data(X, y):

#     return train_test_split(
#         X, y,
#         test_size=0.20,
#         random_state=42,
#         stratify=y
#     )

# # ============================================================
# # 6. RANDOM FOREST MODEL TRAINING
# # ============================================================

# def train_xgboost(
#     X_train, X_test, y_train, y_test, preprocessor
# ):

#     # Handle class imbalance using the training data only.
#     negative_count = (y_train == 0).sum()
#     positive_count = (y_train == 1).sum()
#     scale_pos_weight = negative_count / positive_count if positive_count else 1.0

#     model = Pipeline([
#         ("preprocessing", preprocessor),
#         ("classifier", XGBClassifier(
#             n_estimators=200,
#             max_depth=6,
#             learning_rate=0.1,
#             subsample=0.8,
#             colsample_bytree=0.8,
#             objective="binary:logistic",
#             eval_metric="logloss",
#             scale_pos_weight=scale_pos_weight,
#             random_state=42,
#             n_jobs=-1
#         ))
#     ])

#     print("\nTRAINING XGBOOST CLASSIFIER...")

#     model.fit(X_train, y_train)

#     predictions = model.predict(X_test)
#     probabilities = model.predict_proba(X_test)[:, 1]

#     results = {
#         "Accuracy": accuracy_score(y_test, predictions),
#         "Precision": precision_score(y_test, predictions, zero_division=0),
#         "Recall": recall_score(y_test, predictions, zero_division=0),
#         "F1 Score": f1_score(y_test, predictions, zero_division=0),
#         "ROC-AUC": roc_auc_score(y_test, probabilities)
#     }

#     print("\n" + "=" * 60)
#     print("XGBOOST MODEL EVALUATION")
#     print("=" * 60)

#     for metric, value in results.items():
#         print(f"{metric}: {value:.4f}")

#     print("\nCLASSIFICATION REPORT")
#     print(classification_report(
#         y_test, predictions,
#         labels=[0, 1],
#         target_names=["Good", "Bad"],
#         zero_division=0
#     ))

#     print("\nCONFUSION MATRIX")
#     print(confusion_matrix(y_test, predictions, labels=[0, 1]))

#     # Feature importance
#     feature_names = model.named_steps["preprocessing"].get_feature_names_out()
#     importance = model.named_steps["classifier"].feature_importances_

#     importance_df = pd.DataFrame({
#         "Feature": feature_names,
#         "Importance": importance
#     }).sort_values(by="Importance", ascending=False)

#     print("\nTOP 15 FEATURE IMPORTANCES")
#     print(importance_df.head(15).to_string(index=False))

#     return model, results, importance_df

# # ============================================================
# # 7. MAIN EXECUTION
# # ============================================================

# def main():

#     # Load dataset
#     df = load_dataset()

#     # Initial data quality assessment
#     print("\nINITIAL DATA QUALITY")
#     initial_quality = data_quality_check(df)

#     # Data cleaning
#     df = data_cleaning(df)

#     # Final data quality assessment
#     print("\nFINAL DATA QUALITY")
#     final_quality = data_quality_check(df)

#     # Prepare machine learning data
#     X, y, preprocessor = prepare_ml_data(df)

#     # Train-test split
#     X_train, X_test, y_train, y_test = split_data(X, y)

#     print("\nTRAINING DATA:", X_train.shape)
#     print("TESTING DATA:", X_test.shape)
#     print("\nTARGET DISTRIBUTION:")
#     print(y.value_counts().rename({0: "Good", 1: "Bad"}))

#     # Train and evaluate XGBoost
#     model, results, importance = train_xgboost(
#         X_train, X_test,
#         y_train, y_test,
#         preprocessor
#     )

#     return df, initial_quality, final_quality, model, results, importance


# if __name__ == "__main__":

#     (df,initial_quality,final_quality,model,model_results,feature_importance) = main()





# # ============================================================
# # BaseLine : Random Forest 
# # ============================================================

# import kagglehub
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from scipy.io import arff
# from sklearn.model_selection import train_test_split
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.impute import SimpleImputer
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, classification_report,
#     confusion_matrix
# )

# # ============================================================
# # 1. LOAD DATASET
# # ============================================================

# def load_dataset():

#     path = kagglehub.dataset_download("tarekyahia/credit-g")
#     files = [f for f in Path(path).rglob("*") if f.is_file()]

#     print("Available files:", [f.name for f in files])

#     if not files:
#         raise FileNotFoundError("Dataset directory is empty.")

#     file = next(
#         (f for f in files if f.suffix.lower() in
#          [".csv", ".arff", ".xlsx", ".xls", ".parquet"]),
#         None
#     )

#     if file is None:
#         raise ValueError("No recognized dataset file found.")

#     ext = file.suffix.lower()

#     if ext == ".csv":
#         df = pd.read_csv(file)

#     elif ext == ".arff":
#         data, _ = arff.loadarff(file)
#         df = pd.DataFrame(data)
#         for col in df.select_dtypes(include="object"):
#             df[col] = df[col].apply(
#                 lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
#             )

#     elif ext in [".xlsx", ".xls"]:
#         df = pd.read_excel(file)

#     else:
#         df = pd.read_parquet(file)

#     print("\nDataset loaded successfully!")
#     print("File:", file.name)
#     print("Shape:", df.shape)

#     return df

# # ============================================================
# # 2. DATA QUALITY ASSESSMENT
# # ============================================================

# def data_quality_check(df, target_column="class"):

#     print("\n" + "=" * 60)
#     print("DATA QUALITY ASSESSMENT")
#     print("=" * 60)
#     print("\nDATASET STRUCTURE")
#     print("Rows:", df.shape[0])
#     print("Columns:", df.shape[1])
#     print("\nData Types:\n", df.dtypes)
#     df.info()

#     missing = pd.DataFrame({
#         "Missing_Count": df.isnull().sum(),
#         "Missing_Percentage": df.isnull().mean() * 100
#     })

#     print("\nMISSING VALUE ANALYSIS\n", missing)

#     duplicates = df.duplicated().sum()
#     print("\nDUPLICATE RECORDS:", duplicates)

#     print("\nTARGET DISTRIBUTION")
#     if target_column in df.columns:
#         print(df[target_column].value_counts(dropna=False))
#         print(df[target_column].value_counts(normalize=True) * 100)
#     else:
#         print(f"Target '{target_column}' not found.")

#     numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
#     numeric_cols = [c for c in numeric_cols if c != target_column]

#     print("\nNUMERICAL FEATURE ANALYSIS")
#     numerical_report = df[numeric_cols].describe().T
#     print(numerical_report)

#     categorical_cols = df.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     categorical_cols = [c for c in categorical_cols if c != target_column]

#     print("\nCATEGORICAL FEATURE ANALYSIS")
#     for col in categorical_cols:
#         print(f"\n{col} | Unique Values: {df[col].nunique()}")
#         print(df[col].value_counts(dropna=False))

#     outliers = []
#     for col in numeric_cols:
#         q1, q3 = df[col].quantile([0.25, 0.75])
#         iqr = q3 - q1
#         lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
#         count = ((df[col] < lower) | (df[col] > upper)).sum()

#         outliers.append({
#             "Feature": col,
#             "Outlier_Count": count,
#             "Outlier_Percentage": count / len(df) * 100,
#             "Lower_Bound": lower,
#             "Upper_Bound": upper
#         })

#     outlier_report = pd.DataFrame(outliers)

#     print("\nOUTLIER DETECTION (IQR)")
#     print(outlier_report.to_string(index=False)
#           if not outlier_report.empty else "No numerical features.")

#     correlation = df[numeric_cols].corr() if len(numeric_cols) >= 2 else pd.DataFrame()

#     print("\nNUMERICAL CORRELATION")
#     print(correlation.round(3) if not correlation.empty else "Not enough numerical features.")

#     if not correlation.empty:
#         upper = correlation.where(
#             np.triu(np.ones(correlation.shape), k=1).astype(bool)
#         )

#         print("\nHIGHLY CORRELATED FEATURES (>= 0.80)")
#         for col in upper.columns:
#             for row in upper.index:
#                 value = upper.loc[row, col]
#                 if pd.notna(value) and abs(value) >= 0.80:
#                     print(f"{row} <-> {col}: {value:.3f}")

#     feature_cols = [c for c in df.columns if c != target_column]

#     constant_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) <= 1
#     ]

#     binary_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) == 2
#     ]

#     print("\nFEATURE VARIABILITY")
#     print("Constant Features:", constant_features)
#     print("Binary Features:", binary_features)

#     print("\nINVALID NUMERICAL VALUES")
#     if numeric_cols:
#         print("Negative Values:\n", (df[numeric_cols] < 0).sum())
#         print("Infinite Values:\n", pd.Series({
#             c: np.isinf(df[c]).sum() for c in numeric_cols
#         }))

#     summary = {
#         "Total_Rows": len(df),
#         "Total_Columns": len(df.columns),
#         "Total_Missing_Values": int(df.isnull().sum().sum()),
#         "Total_Duplicates": int(duplicates),
#         "Numeric_Features": len(numeric_cols),
#         "Categorical_Features": len(categorical_cols),
#         "Constant_Features": len(constant_features),
#         "Potential_Outliers": (
#             int(outlier_report["Outlier_Count"].sum())
#             if not outlier_report.empty else 0
#         )
#     }

#     print("\nDATA QUALITY SUMMARY")
#     for key, value in summary.items():
#         print(f"{key}: {value}")

#     print("\nData quality assessment completed!")

#     return {
#         "summary": summary,
#         "missing_report": missing,
#         "numerical_report": numerical_report,
#         "outlier_report": outlier_report,
#         "correlation": correlation,
#         "constant_features": constant_features
#     }

# # ============================================================
# # 3. DATA CLEANING
# # ============================================================

# def data_cleaning(df, target_column="class"):

#     df = df.copy()
#     df.drop_duplicates(inplace=True)
#     df.replace([np.inf, -np.inf], np.nan, inplace=True)

#     for col in df.select_dtypes(include="object"):
#         df[col] = df[col].str.strip()

#     if target_column not in df.columns:
#         raise ValueError(f"Target column '{target_column}' not found.")

#     df.dropna(subset=[target_column], inplace=True)

#     constant_cols = [
#         c for c in df.columns
#         if c != target_column and df[c].nunique(dropna=False) <= 1
#     ]

#     df.drop(columns=constant_cols, inplace=True)

#     print("\nDATA CLEANING COMPLETED")
#     print("Final Shape:", df.shape)
#     print("Missing Values:", df.isnull().sum().sum())
#     print("Duplicates:", df.duplicated().sum())
#     print("Removed Constant Features:", constant_cols)

#     return df

# # ============================================================
# # 4. PREPARE MACHINE LEARNING DATA
# # ============================================================

# def prepare_ml_data(df, target_column="class"):

#     X = df.drop(columns=[target_column])
    
#     # German Credit: Good = 0, Bad = 1
#     target = df[target_column].astype(str).str.strip().str.lower()

#     if not target.isin(["good", "bad"]).all():
#         raise ValueError(
#             "Unexpected target labels. Expected 'good' and 'bad'."
#         )

#     y = (target == "bad").astype(int)

#     numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
#     categorical_cols = X.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     numeric_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="median"))
#     ])

#     categorical_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("encoder", OneHotEncoder(handle_unknown="ignore"))
#     ])

#     preprocessor = ColumnTransformer([
#         ("numeric", numeric_pipeline, numeric_cols),
#         ("categorical", categorical_pipeline, categorical_cols)
#     ])

#     return X, y, preprocessor

# # ============================================================
# # 5. TRAIN-TEST SPLIT
# # ============================================================

# def split_data(X, y):

#     return train_test_split(
#         X, y,
#         test_size=0.20,
#         random_state=42,
#         stratify=y
#     )

# # ============================================================
# # 6. RANDOM FOREST MODEL TRAINING
# # ============================================================

# def train_random_forest(
#     X_train, X_test, y_train, y_test, preprocessor
# ):

#     model = Pipeline([
#         ("preprocessing", preprocessor),
#         ("classifier", RandomForestClassifier(
#             n_estimators=200,
#             max_depth=None,
#             min_samples_split=2,
#             min_samples_leaf=1,
#             class_weight="balanced",
#             random_state=42,
#             n_jobs=-1
#         ))
#     ])

#     print("\nTRAINING RANDOM FOREST CLASSIFIER...")

#     model.fit(X_train, y_train)

#     predictions = model.predict(X_test)
#     probabilities = model.predict_proba(X_test)[:, 1]

#     results = {
#         "Accuracy": accuracy_score(y_test, predictions),
#         "Precision": precision_score(y_test, predictions, zero_division=0),
#         "Recall": recall_score(y_test, predictions, zero_division=0),
#         "F1 Score": f1_score(y_test, predictions, zero_division=0),
#         "ROC-AUC": roc_auc_score(y_test, probabilities)
#     }

#     print("\n" + "=" * 60)
#     print("RANDOM FOREST MODEL EVALUATION")
#     print("=" * 60)

#     for metric, value in results.items():
#         print(f"{metric}: {value:.4f}")

#     print("\nCLASSIFICATION REPORT")
#     print(classification_report(
#         y_test, predictions,
#         labels=[0, 1],
#         target_names=["Good", "Bad"],
#         zero_division=0
#     ))

#     print("\nCONFUSION MATRIX")
#     print(confusion_matrix(y_test, predictions, labels=[0, 1]))

#     # Feature importance
#     feature_names = model.named_steps["preprocessing"].get_feature_names_out()
#     importance = model.named_steps["classifier"].feature_importances_

#     importance_df = pd.DataFrame({
#         "Feature": feature_names,
#         "Importance": importance
#     }).sort_values(by="Importance", ascending=False)

#     print("\nTOP 15 FEATURE IMPORTANCES")
#     print(importance_df.head(15).to_string(index=False))

#     return model, results, importance_df

# # ============================================================
# # 7. MAIN EXECUTION
# # ============================================================

# def main():

#     # Load dataset
#     df = load_dataset()

#     # Initial data quality assessment
#     print("\nINITIAL DATA QUALITY")
#     initial_quality = data_quality_check(df)

#     # Data cleaning
#     df = data_cleaning(df)

#     # Final data quality assessment
#     print("\nFINAL DATA QUALITY")
#     final_quality = data_quality_check(df)

#     # Prepare machine learning data
#     X, y, preprocessor = prepare_ml_data(df)

#     # Train-test split
#     X_train, X_test, y_train, y_test = split_data(X, y)

#     print("\nTRAINING DATA:", X_train.shape)
#     print("TESTING DATA:", X_test.shape)
#     print("\nTARGET DISTRIBUTION:")
#     print(y.value_counts().rename({0: "Good", 1: "Bad"}))

#     # Train and evaluate Random Forest
#     model, results, importance = train_random_forest(
#         X_train, X_test,
#         y_train, y_test,
#         preprocessor
#     )

#     return df, initial_quality, final_quality, model, results, importance


# if __name__ == "__main__":

#     (df,initial_quality,final_quality,model,model_results,feature_importance) = main()

# # # ============================================================
# # # BaseLine : XGBoost 
# # # ============================================================

# import kagglehub
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from scipy.io import arff
# from sklearn.model_selection import train_test_split
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.impute import SimpleImputer
# from xgboost import XGBClassifier
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, classification_report,
#     confusion_matrix
# )

# # ============================================================
# # 1. LOAD DATASET
# # ============================================================

# def load_dataset():

#     path = kagglehub.dataset_download("tarekyahia/credit-g")
#     files = [f for f in Path(path).rglob("*") if f.is_file()]

#     print("Available files:", [f.name for f in files])

#     if not files:
#         raise FileNotFoundError("Dataset directory is empty.")

#     file = next(
#         (f for f in files if f.suffix.lower() in
#          [".csv", ".arff", ".xlsx", ".xls", ".parquet"]),
#         None
#     )

#     if file is None:
#         raise ValueError("No recognized dataset file found.")

#     ext = file.suffix.lower()

#     if ext == ".csv":
#         df = pd.read_csv(file)

#     elif ext == ".arff":
#         data, _ = arff.loadarff(file)
#         df = pd.DataFrame(data)
#         for col in df.select_dtypes(include="object"):
#             df[col] = df[col].apply(
#                 lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
#             )

#     elif ext in [".xlsx", ".xls"]:
#         df = pd.read_excel(file)

#     else:
#         df = pd.read_parquet(file)

#     print("\nDataset loaded successfully!")
#     print("File:", file.name)
#     print("Shape:", df.shape)

#     return df

# # ============================================================
# # 2. DATA QUALITY ASSESSMENT
# # ============================================================

# def data_quality_check(df, target_column="class"):

#     print("\n" + "=" * 60)
#     print("DATA QUALITY ASSESSMENT")
#     print("=" * 60)
#     print("\nDATASET STRUCTURE")
#     print("Rows:", df.shape[0])
#     print("Columns:", df.shape[1])
#     print("\nData Types:\n", df.dtypes)
#     df.info()

#     missing = pd.DataFrame({
#         "Missing_Count": df.isnull().sum(),
#         "Missing_Percentage": df.isnull().mean() * 100
#     })

#     print("\nMISSING VALUE ANALYSIS\n", missing)

#     duplicates = df.duplicated().sum()
#     print("\nDUPLICATE RECORDS:", duplicates)

#     print("\nTARGET DISTRIBUTION")
#     if target_column in df.columns:
#         print(df[target_column].value_counts(dropna=False))
#         print(df[target_column].value_counts(normalize=True) * 100)
#     else:
#         print(f"Target '{target_column}' not found.")

#     numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
#     numeric_cols = [c for c in numeric_cols if c != target_column]

#     print("\nNUMERICAL FEATURE ANALYSIS")
#     numerical_report = df[numeric_cols].describe().T
#     print(numerical_report)

#     categorical_cols = df.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     categorical_cols = [c for c in categorical_cols if c != target_column]

#     print("\nCATEGORICAL FEATURE ANALYSIS")
#     for col in categorical_cols:
#         print(f"\n{col} | Unique Values: {df[col].nunique()}")
#         print(df[col].value_counts(dropna=False))

#     outliers = []
#     for col in numeric_cols:
#         q1, q3 = df[col].quantile([0.25, 0.75])
#         iqr = q3 - q1
#         lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
#         count = ((df[col] < lower) | (df[col] > upper)).sum()

#         outliers.append({
#             "Feature": col,
#             "Outlier_Count": count,
#             "Outlier_Percentage": count / len(df) * 100,
#             "Lower_Bound": lower,
#             "Upper_Bound": upper
#         })

#     outlier_report = pd.DataFrame(outliers)

#     print("\nOUTLIER DETECTION (IQR)")
#     print(outlier_report.to_string(index=False)
#           if not outlier_report.empty else "No numerical features.")

#     correlation = df[numeric_cols].corr() if len(numeric_cols) >= 2 else pd.DataFrame()

#     print("\nNUMERICAL CORRELATION")
#     print(correlation.round(3) if not correlation.empty else "Not enough numerical features.")

#     if not correlation.empty:
#         upper = correlation.where(
#             np.triu(np.ones(correlation.shape), k=1).astype(bool)
#         )

#         print("\nHIGHLY CORRELATED FEATURES (>= 0.80)")
#         for col in upper.columns:
#             for row in upper.index:
#                 value = upper.loc[row, col]
#                 if pd.notna(value) and abs(value) >= 0.80:
#                     print(f"{row} <-> {col}: {value:.3f}")

#     feature_cols = [c for c in df.columns if c != target_column]

#     constant_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) <= 1
#     ]

#     binary_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) == 2
#     ]

#     print("\nFEATURE VARIABILITY")
#     print("Constant Features:", constant_features)
#     print("Binary Features:", binary_features)

#     print("\nINVALID NUMERICAL VALUES")
#     if numeric_cols:
#         print("Negative Values:\n", (df[numeric_cols] < 0).sum())
#         print("Infinite Values:\n", pd.Series({
#             c: np.isinf(df[c]).sum() for c in numeric_cols
#         }))

#     summary = {
#         "Total_Rows": len(df),
#         "Total_Columns": len(df.columns),
#         "Total_Missing_Values": int(df.isnull().sum().sum()),
#         "Total_Duplicates": int(duplicates),
#         "Numeric_Features": len(numeric_cols),
#         "Categorical_Features": len(categorical_cols),
#         "Constant_Features": len(constant_features),
#         "Potential_Outliers": (
#             int(outlier_report["Outlier_Count"].sum())
#             if not outlier_report.empty else 0
#         )
#     }

#     print("\nDATA QUALITY SUMMARY")
#     for key, value in summary.items():
#         print(f"{key}: {value}")

#     print("\nData quality assessment completed!")

#     return {
#         "summary": summary,
#         "missing_report": missing,
#         "numerical_report": numerical_report,
#         "outlier_report": outlier_report,
#         "correlation": correlation,
#         "constant_features": constant_features
#     }

# # ============================================================
# # 3. DATA CLEANING
# # ============================================================

# def data_cleaning(df, target_column="class"):

#     df = df.copy()
#     df.drop_duplicates(inplace=True)
#     df.replace([np.inf, -np.inf], np.nan, inplace=True)

#     for col in df.select_dtypes(include="object"):
#         df[col] = df[col].str.strip()

#     if target_column not in df.columns:
#         raise ValueError(f"Target column '{target_column}' not found.")

#     df.dropna(subset=[target_column], inplace=True)

#     constant_cols = [
#         c for c in df.columns
#         if c != target_column and df[c].nunique(dropna=False) <= 1
#     ]

#     df.drop(columns=constant_cols, inplace=True)

#     print("\nDATA CLEANING COMPLETED")
#     print("Final Shape:", df.shape)
#     print("Missing Values:", df.isnull().sum().sum())
#     print("Duplicates:", df.duplicated().sum())
#     print("Removed Constant Features:", constant_cols)

#     return df

# # ============================================================
# # 4. PREPARE MACHINE LEARNING DATA
# # ============================================================

# def prepare_ml_data(df, target_column="class"):

#     X = df.drop(columns=[target_column])
    
#     # German Credit: Good = 0, Bad = 1
#     target = df[target_column].astype(str).str.strip().str.lower()

#     if not target.isin(["good", "bad"]).all():
#         raise ValueError(
#             "Unexpected target labels. Expected 'good' and 'bad'."
#         )

#     y = (target == "bad").astype(int)

#     numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
#     categorical_cols = X.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     numeric_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="median"))
#     ])

#     categorical_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("encoder", OneHotEncoder(handle_unknown="ignore"))
#     ])

#     preprocessor = ColumnTransformer([
#         ("numeric", numeric_pipeline, numeric_cols),
#         ("categorical", categorical_pipeline, categorical_cols)
#     ])

#     return X, y, preprocessor

# # ============================================================
# # 5. TRAIN-TEST SPLIT
# # ============================================================

# def split_data(X, y):

#     return train_test_split(
#         X, y,
#         test_size=0.20,
#         random_state=42,
#         stratify=y
#     )

# # ============================================================
# # 6. RANDOM FOREST MODEL TRAINING
# # ============================================================

# def train_xgboost(
#     X_train, X_test, y_train, y_test, preprocessor
# ):

#     # Handle class imbalance using the training data only.
#     negative_count = (y_train == 0).sum()
#     positive_count = (y_train == 1).sum()
#     scale_pos_weight = negative_count / positive_count if positive_count else 1.0

#     model = Pipeline([
#         ("preprocessing", preprocessor),
#         ("classifier", XGBClassifier(
#             n_estimators=200,
#             max_depth=6,
#             learning_rate=0.1,
#             subsample=0.8,
#             colsample_bytree=0.8,
#             objective="binary:logistic",
#             eval_metric="logloss",
#             scale_pos_weight=scale_pos_weight,
#             random_state=42,
#             n_jobs=-1
#         ))
#     ])

#     print("\nTRAINING XGBOOST CLASSIFIER...")

#     model.fit(X_train, y_train)

#     predictions = model.predict(X_test)
#     probabilities = model.predict_proba(X_test)[:, 1]

#     results = {
#         "Accuracy": accuracy_score(y_test, predictions),
#         "Precision": precision_score(y_test, predictions, zero_division=0),
#         "Recall": recall_score(y_test, predictions, zero_division=0),
#         "F1 Score": f1_score(y_test, predictions, zero_division=0),
#         "ROC-AUC": roc_auc_score(y_test, probabilities)
#     }

#     print("\n" + "=" * 60)
#     print("XGBOOST MODEL EVALUATION")
#     print("=" * 60)

#     for metric, value in results.items():
#         print(f"{metric}: {value:.4f}")

#     print("\nCLASSIFICATION REPORT")
#     print(classification_report(
#         y_test, predictions,
#         labels=[0, 1],
#         target_names=["Good", "Bad"],
#         zero_division=0
#     ))

#     print("\nCONFUSION MATRIX")
#     print(confusion_matrix(y_test, predictions, labels=[0, 1]))

#     # Feature importance
#     feature_names = model.named_steps["preprocessing"].get_feature_names_out()
#     importance = model.named_steps["classifier"].feature_importances_

#     importance_df = pd.DataFrame({
#         "Feature": feature_names,
#         "Importance": importance
#     }).sort_values(by="Importance", ascending=False)

#     print("\nTOP 15 FEATURE IMPORTANCES")
#     print(importance_df.head(15).to_string(index=False))

#     return model, results, importance_df

# # ============================================================
# # 7. MAIN EXECUTION
# # ============================================================

# def main():

#     # Load dataset
#     df = load_dataset()

#     # Initial data quality assessment
#     print("\nINITIAL DATA QUALITY")
#     initial_quality = data_quality_check(df)

#     # Data cleaning
#     df = data_cleaning(df)

#     # Final data quality assessment
#     print("\nFINAL DATA QUALITY")
#     final_quality = data_quality_check(df)

#     # Prepare machine learning data
#     X, y, preprocessor = prepare_ml_data(df)

#     # Train-test split
#     X_train, X_test, y_train, y_test = split_data(X, y)

#     print("\nTRAINING DATA:", X_train.shape)
#     print("TESTING DATA:", X_test.shape)
#     print("\nTARGET DISTRIBUTION:")
#     print(y.value_counts().rename({0: "Good", 1: "Bad"}))

#     # Train and evaluate XGBoost
#     model, results, importance = train_xgboost(
#         X_train, X_test,
#         y_train, y_test,
#         preprocessor
#     )

#     return df, initial_quality, final_quality, model, results, importance


# if __name__ == "__main__":

#     (df,initial_quality,final_quality,model,model_results,feature_importance) = main()





# # ============================================================
# # BaseLine : Random Forest 
# # ============================================================

# import kagglehub
# import pandas as pd
# import numpy as np
# from pathlib import Path
# from scipy.io import arff
# from sklearn.model_selection import train_test_split
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.impute import SimpleImputer
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, classification_report,
#     confusion_matrix
# )

# # ============================================================
# # 1. LOAD DATASET
# # ============================================================

# def load_dataset():

#     path = kagglehub.dataset_download("tarekyahia/credit-g")
#     files = [f for f in Path(path).rglob("*") if f.is_file()]

#     print("Available files:", [f.name for f in files])

#     if not files:
#         raise FileNotFoundError("Dataset directory is empty.")

#     file = next(
#         (f for f in files if f.suffix.lower() in
#          [".csv", ".arff", ".xlsx", ".xls", ".parquet"]),
#         None
#     )

#     if file is None:
#         raise ValueError("No recognized dataset file found.")

#     ext = file.suffix.lower()

#     if ext == ".csv":
#         df = pd.read_csv(file)

#     elif ext == ".arff":
#         data, _ = arff.loadarff(file)
#         df = pd.DataFrame(data)
#         for col in df.select_dtypes(include="object"):
#             df[col] = df[col].apply(
#                 lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
#             )

#     elif ext in [".xlsx", ".xls"]:
#         df = pd.read_excel(file)

#     else:
#         df = pd.read_parquet(file)

#     print("\nDataset loaded successfully!")
#     print("File:", file.name)
#     print("Shape:", df.shape)

#     return df

# # ============================================================
# # 2. DATA QUALITY ASSESSMENT
# # ============================================================

# def data_quality_check(df, target_column="class"):

#     print("\n" + "=" * 60)
#     print("DATA QUALITY ASSESSMENT")
#     print("=" * 60)
#     print("\nDATASET STRUCTURE")
#     print("Rows:", df.shape[0])
#     print("Columns:", df.shape[1])
#     print("\nData Types:\n", df.dtypes)
#     df.info()

#     missing = pd.DataFrame({
#         "Missing_Count": df.isnull().sum(),
#         "Missing_Percentage": df.isnull().mean() * 100
#     })

#     print("\nMISSING VALUE ANALYSIS\n", missing)

#     duplicates = df.duplicated().sum()
#     print("\nDUPLICATE RECORDS:", duplicates)

#     print("\nTARGET DISTRIBUTION")
#     if target_column in df.columns:
#         print(df[target_column].value_counts(dropna=False))
#         print(df[target_column].value_counts(normalize=True) * 100)
#     else:
#         print(f"Target '{target_column}' not found.")

#     numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
#     numeric_cols = [c for c in numeric_cols if c != target_column]

#     print("\nNUMERICAL FEATURE ANALYSIS")
#     numerical_report = df[numeric_cols].describe().T
#     print(numerical_report)

#     categorical_cols = df.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     categorical_cols = [c for c in categorical_cols if c != target_column]

#     print("\nCATEGORICAL FEATURE ANALYSIS")
#     for col in categorical_cols:
#         print(f"\n{col} | Unique Values: {df[col].nunique()}")
#         print(df[col].value_counts(dropna=False))

#     outliers = []
#     for col in numeric_cols:
#         q1, q3 = df[col].quantile([0.25, 0.75])
#         iqr = q3 - q1
#         lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
#         count = ((df[col] < lower) | (df[col] > upper)).sum()

#         outliers.append({
#             "Feature": col,
#             "Outlier_Count": count,
#             "Outlier_Percentage": count / len(df) * 100,
#             "Lower_Bound": lower,
#             "Upper_Bound": upper
#         })

#     outlier_report = pd.DataFrame(outliers)

#     print("\nOUTLIER DETECTION (IQR)")
#     print(outlier_report.to_string(index=False)
#           if not outlier_report.empty else "No numerical features.")

#     correlation = df[numeric_cols].corr() if len(numeric_cols) >= 2 else pd.DataFrame()

#     print("\nNUMERICAL CORRELATION")
#     print(correlation.round(3) if not correlation.empty else "Not enough numerical features.")

#     if not correlation.empty:
#         upper = correlation.where(
#             np.triu(np.ones(correlation.shape), k=1).astype(bool)
#         )

#         print("\nHIGHLY CORRELATED FEATURES (>= 0.80)")
#         for col in upper.columns:
#             for row in upper.index:
#                 value = upper.loc[row, col]
#                 if pd.notna(value) and abs(value) >= 0.80:
#                     print(f"{row} <-> {col}: {value:.3f}")

#     feature_cols = [c for c in df.columns if c != target_column]

#     constant_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) <= 1
#     ]

#     binary_features = [
#         c for c in feature_cols if df[c].nunique(dropna=False) == 2
#     ]

#     print("\nFEATURE VARIABILITY")
#     print("Constant Features:", constant_features)
#     print("Binary Features:", binary_features)

#     print("\nINVALID NUMERICAL VALUES")
#     if numeric_cols:
#         print("Negative Values:\n", (df[numeric_cols] < 0).sum())
#         print("Infinite Values:\n", pd.Series({
#             c: np.isinf(df[c]).sum() for c in numeric_cols
#         }))

#     summary = {
#         "Total_Rows": len(df),
#         "Total_Columns": len(df.columns),
#         "Total_Missing_Values": int(df.isnull().sum().sum()),
#         "Total_Duplicates": int(duplicates),
#         "Numeric_Features": len(numeric_cols),
#         "Categorical_Features": len(categorical_cols),
#         "Constant_Features": len(constant_features),
#         "Potential_Outliers": (
#             int(outlier_report["Outlier_Count"].sum())
#             if not outlier_report.empty else 0
#         )
#     }

#     print("\nDATA QUALITY SUMMARY")
#     for key, value in summary.items():
#         print(f"{key}: {value}")

#     print("\nData quality assessment completed!")

#     return {
#         "summary": summary,
#         "missing_report": missing,
#         "numerical_report": numerical_report,
#         "outlier_report": outlier_report,
#         "correlation": correlation,
#         "constant_features": constant_features
#     }

# # ============================================================
# # 3. DATA CLEANING
# # ============================================================

# def data_cleaning(df, target_column="class"):

#     df = df.copy()
#     df.drop_duplicates(inplace=True)
#     df.replace([np.inf, -np.inf], np.nan, inplace=True)

#     for col in df.select_dtypes(include="object"):
#         df[col] = df[col].str.strip()

#     if target_column not in df.columns:
#         raise ValueError(f"Target column '{target_column}' not found.")

#     df.dropna(subset=[target_column], inplace=True)

#     constant_cols = [
#         c for c in df.columns
#         if c != target_column and df[c].nunique(dropna=False) <= 1
#     ]

#     df.drop(columns=constant_cols, inplace=True)

#     print("\nDATA CLEANING COMPLETED")
#     print("Final Shape:", df.shape)
#     print("Missing Values:", df.isnull().sum().sum())
#     print("Duplicates:", df.duplicated().sum())
#     print("Removed Constant Features:", constant_cols)

#     return df

# # ============================================================
# # 4. PREPARE MACHINE LEARNING DATA
# # ============================================================

# def prepare_ml_data(df, target_column="class"):

#     X = df.drop(columns=[target_column])
    
#     # German Credit: Good = 0, Bad = 1
#     target = df[target_column].astype(str).str.strip().str.lower()

#     if not target.isin(["good", "bad"]).all():
#         raise ValueError(
#             "Unexpected target labels. Expected 'good' and 'bad'."
#         )

#     y = (target == "bad").astype(int)

#     numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
#     categorical_cols = X.select_dtypes(
#         include=["object", "category", "bool"]
#     ).columns.tolist()

#     numeric_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="median"))
#     ])

#     categorical_pipeline = Pipeline([
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("encoder", OneHotEncoder(handle_unknown="ignore"))
#     ])

#     preprocessor = ColumnTransformer([
#         ("numeric", numeric_pipeline, numeric_cols),
#         ("categorical", categorical_pipeline, categorical_cols)
#     ])

#     return X, y, preprocessor

# # ============================================================
# # 5. TRAIN-TEST SPLIT
# # ============================================================

# def split_data(X, y):

#     return train_test_split(
#         X, y,
#         test_size=0.20,
#         random_state=42,
#         stratify=y
#     )

# # ============================================================
# # 6. RANDOM FOREST MODEL TRAINING
# # ============================================================

# def train_random_forest(
#     X_train, X_test, y_train, y_test, preprocessor
# ):

#     model = Pipeline([
#         ("preprocessing", preprocessor),
#         ("classifier", RandomForestClassifier(
#             n_estimators=200,
#             max_depth=None,
#             min_samples_split=2,
#             min_samples_leaf=1,
#             class_weight="balanced",
#             random_state=42,
#             n_jobs=-1
#         ))
#     ])

#     print("\nTRAINING RANDOM FOREST CLASSIFIER...")

#     model.fit(X_train, y_train)

#     predictions = model.predict(X_test)
#     probabilities = model.predict_proba(X_test)[:, 1]

#     results = {
#         "Accuracy": accuracy_score(y_test, predictions),
#         "Precision": precision_score(y_test, predictions, zero_division=0),
#         "Recall": recall_score(y_test, predictions, zero_division=0),
#         "F1 Score": f1_score(y_test, predictions, zero_division=0),
#         "ROC-AUC": roc_auc_score(y_test, probabilities)
#     }

#     print("\n" + "=" * 60)
#     print("RANDOM FOREST MODEL EVALUATION")
#     print("=" * 60)

#     for metric, value in results.items():
#         print(f"{metric}: {value:.4f}")

#     print("\nCLASSIFICATION REPORT")
#     print(classification_report(
#         y_test, predictions,
#         labels=[0, 1],
#         target_names=["Good", "Bad"],
#         zero_division=0
#     ))

#     print("\nCONFUSION MATRIX")
#     print(confusion_matrix(y_test, predictions, labels=[0, 1]))

#     # Feature importance
#     feature_names = model.named_steps["preprocessing"].get_feature_names_out()
#     importance = model.named_steps["classifier"].feature_importances_

#     importance_df = pd.DataFrame({
#         "Feature": feature_names,
#         "Importance": importance
#     }).sort_values(by="Importance", ascending=False)

#     print("\nTOP 15 FEATURE IMPORTANCES")
#     print(importance_df.head(15).to_string(index=False))

#     return model, results, importance_df

# # ============================================================
# # 7. MAIN EXECUTION
# # ============================================================

# def main():

#     # Load dataset
#     df = load_dataset()

#     # Initial data quality assessment
#     print("\nINITIAL DATA QUALITY")
#     initial_quality = data_quality_check(df)

#     # Data cleaning
#     df = data_cleaning(df)

#     # Final data quality assessment
#     print("\nFINAL DATA QUALITY")
#     final_quality = data_quality_check(df)

#     # Prepare machine learning data
#     X, y, preprocessor = prepare_ml_data(df)

#     # Train-test split
#     X_train, X_test, y_train, y_test = split_data(X, y)

#     print("\nTRAINING DATA:", X_train.shape)
#     print("TESTING DATA:", X_test.shape)
#     print("\nTARGET DISTRIBUTION:")
#     print(y.value_counts().rename({0: "Good", 1: "Bad"}))

#     # Train and evaluate Random Forest
#     model, results, importance = train_random_forest(
#         X_train, X_test,
#         y_train, y_test,
#         preprocessor
#     )

#     return df, initial_quality, final_quality, model, results, importance


# if __name__ == "__main__":

#     (df,initial_quality,final_quality,model,model_results,feature_importance) = main()
