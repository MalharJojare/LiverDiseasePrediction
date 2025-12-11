import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


# ---------- CONFIG ----------

# File paths
BASE_DIR = Path(__file__).resolve().parent  # folder where this script is
DATA_DIR = BASE_DIR / "data"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
OUTPUT_PATH = DATA_DIR / "processed_risk_scores.csv"

def load_data():
    """
    Load train.csv (with headers) and test.csv (without headers)
    and return pandas DataFrames.
    """
    # Load train with header row
    train = pd.read_csv(TRAIN_PATH, encoding='latin1')

    # Define columns for test.csv (no Result column)
    test_columns = [
        "Age",
        "Gender",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkphos",
        "Sgpt",
        "Sgot",
        "Total_Proteins",
        "Albumin",
        "A_G_Ratio",
    ]

    # Load test without header row
    test = pd.read_csv(TEST_PATH, header=None, names=test_columns)

    return train, test


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace and replace spaces with underscores in column names.
    """
    df = df.copy()
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("/", "_")
    )
    return df


def preprocess(train: pd.DataFrame, test: pd.DataFrame):
    """
    Preprocess train and test:
    - Clean column names
    - Standardize column names (Age, Alkphos, etc.)
    - Normalize Gender column name
    - Encode Gender
    - Handle missing values
    - Split train into train/validation
    """
    # Clean column names first
    train = clean_columns(train)
    test = clean_columns(test)

    # --- Standardize column names in train (verbose -> simple) ---
    rename_map = {
        "Age_of_the_patient": "Age",
        "Gender_of_the_patient": "Gender",
        "Alkphos_Alkaline_Phosphotase": "Alkphos",
        "Sgpt_Alamine_Aminotransferase": "Sgpt",
        "Sgot_Aspartate_Aminotransferase": "Sgot",
        "Total_Protiens": "Total_Proteins",
        "ALB_Albumin": "Albumin",
        "A_G_Ratio_Albumin_and_Globulin_Ratio": "A_G_Ratio",
        # Total_Bilirubin and Direct_Bilirubin are already fine
    }

    train = train.rename(columns=rename_map)

    # In case test somehow has the verbose names (e.g. if it's also from Excel),
    # apply the same mapping wherever keys exist:
    test = test.rename(columns={k: v for k, v in rename_map.items() if k in test.columns})

    # --- Ensure we have a consistent 'Gender' column in both ---
    def ensure_gender_column(df: pd.DataFrame, df_name: str) -> pd.DataFrame:
        df = df.copy()
        if "Gender" in df.columns:
            return df

        gender_like = [c for c in df.columns if "gender" in c.lower()]
        if len(gender_like) >= 1:
            df = df.rename(columns={gender_like[0]: "Gender"})
            return df

        print(f"Columns in {df_name}:", df.columns.tolist())
        raise ValueError(f"Could not find a gender column in {df_name} dataframe.")

    train = ensure_gender_column(train, "train")
    test = ensure_gender_column(test, "test")

    # --- Make sure the target column exists ---
    if "Result" not in train.columns:
        print("Train columns:", train.columns.tolist())
        raise ValueError("Could not find 'Result' column in train data.")

    # --- Encode Gender: Male -> 1, Female -> 0 ---
    for df_name, df in (("train", train), ("test", test)):
        if "Gender" not in df.columns:
            print(f"Columns in {df_name}:", df.columns.tolist())
            raise ValueError(f"Expected a 'Gender' column in the {df_name} data.")
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

    # --- Handle missing values: use train medians for numeric columns ---
    numeric_cols = train.select_dtypes(include=["number"]).columns.tolist()
    numeric_cols_no_target = [col for col in numeric_cols if col != "Result"]

    medians = train[numeric_cols_no_target].median()

    # Fill in train
    train[numeric_cols_no_target] = train[numeric_cols_no_target].fillna(medians)

    # Only fill for columns that actually exist in test
    common_numeric = [c for c in numeric_cols_no_target if c in test.columns]
    test[common_numeric] = test[common_numeric].fillna(medians[common_numeric])

    # --- Split features/target ---
    X = train.drop("Result", axis=1)
    y = train["Result"]

    from sklearn.model_selection import train_test_split

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    return X_train, X_val, y_train, y_val, test, X.columns.tolist()


def train_model(X_train, y_train):
    """
    Train a RandomForestClassifier as the main model.
    """
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_val, y_val):
    """
    Evaluate model on validation set and print metrics.
    """
    preds = model.predict(X_val)
    probas = model.predict_proba(X_val)[:, 1]

    print("=== Classification Report (Validation) ===")
    print(classification_report(y_val, preds))

    try:
        auc = roc_auc_score(y_val, probas)
        print(f"Validation ROC-AUC: {auc:.4f}")
    except Exception as e:
        print("Could not compute ROC-AUC:", e)


def add_risk_scores(model, test_df: pd.DataFrame, feature_cols):
    """
    Use the trained model to predict risk probabilities for test data
    and add risk_score + risk_category columns.
    """
    test_features = test_df[feature_cols].copy()

    # Get probability of class "1" (liver disease present)
    risk_scores = model.predict_proba(test_features)[:, 1]
    test_df = test_df.copy()
    test_df["risk_score"] = risk_scores

    # Categorize risk into Low / Medium / High
    def categorize(p):
        if p < 0.3:
            return "Low"
        elif p < 0.7:
            return "Medium"
        else:
            return "High"

    test_df["risk_category"] = test_df["risk_score"].apply(categorize)

    return test_df


def main():
    print("Loading data...")
    train, test = load_data()

    print("Preprocessing data...")
    X_train, X_val, y_train, y_val, test_processed, feature_cols = preprocess(
        train, test
    )

    print("Training model (RandomForest)...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate_model(model, X_val, y_val)

    print("Generating risk scores for test data...")
    test_with_risk = add_risk_scores(model, test_processed, feature_cols)

    print(f"Saving processed data with risk scores to: {OUTPUT_PATH}")
    test_with_risk.to_csv(OUTPUT_PATH, index=False)

    print("Done.")
    print("You can now import 'processed_risk_scores.csv' into Power BI.")


if __name__ == "__main__":
    main()
