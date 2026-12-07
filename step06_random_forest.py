from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
# import step01_phenotypesMETSIMCLSA as step01
# import step05_features_reaction as step05
import constants as C
import utils
from sklearn.metrics import roc_auc_score, accuracy_score

# =========================
# CONFIG
# =========================
INPUT_FILE = C.FULL_FEATURES_FILE_PATH_STEP5_REACTION_COMPLETE_PARQUET
#GENE_TARGET = "SLC25A1"
#GENE_TARGET = "SLC25A45"
GENE_TARGET = "SLC25A37"
#GENE_TARGET = "SLC25A47"

# target possibili:
# - logp         -> predice -log10(direct_min_p)
# - num_sig      -> predice direct_num_sig
# - binary_sig"   -> classifica p < 5e-8
TARGET_MODE_LOGP = "logp"
TARGET_MODE_NUM_SIG = "num_sig"
TARGET_MODE_BINARY_SIG = "binary_sig"

TARGET_MODE = TARGET_MODE_LOGP

P_THRESHOLD = 5e-8
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ROUNDS = 400
EARLY_STOPPING = 30

OUTPUT_PRED = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + GENE_TARGET.lower() + "_xgb_predictions.csv"
OUTPUT_IMPORTANCE = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + GENE_TARGET.lower() + "_xgb_feature_importance.csv"



# =========================
# FEATURE SETS
# =========================
DIRECT_COLS = [
    C.COLUMN_FEATURE_DIRECT_MIN_P,
    C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P,
    C.COLUMN_FEATURE_DIRECT_NUM_SIG,
    C.COLUMN_FEATURE_DIRECT_MAX_BETA,
]

CHEM_COLS = [
    C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P,
    C.COLUMN_FEATURE_CHEM_NEIGHBOR_SECOND_MIN_P,
    C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG,
    C.COLUMN_FEATURE_CHEM_NEIGHBOR_MAX_BETA,
    C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT
]

REACT_COLS = [
    C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P,
    C.COLUMN_FEATURE_REACT_NEIGHBOR_SECOND_MIN_P,
    C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG,
    C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA,
    C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT,
]

EXTRA_NUMERIC_COLS = [
    C.COLUMN_FEATURE_N_SNPS_GENE_MET,
    C.COLUMN_HAS_SMILES,
]

META_COLS = [
    C.COLUMN_GENE_NAME,
    C.COLUMN_GENE_ID,
    C.COLUMN_METABOLITE_ID,
    C.COLUMN_METABOLITE_ID_LOWER,
    C.COLUMN_HMDB_ID,
    C.COLUMN_SMILES,
    C.COLUMN_RECON_MET_ID,
]

ALL_NUMERIC_FEATURES = DIRECT_COLS + CHEM_COLS + REACT_COLS + EXTRA_NUMERIC_COLS

def get_feature_cols(target_mode: str):
    feat_cols = ALL_NUMERIC_FEATURES.copy()

    if target_mode == TARGET_MODE_LOGP:
        # Evita leakage: se predici da direct_min_p, non usarla come feature
        drop_cols = [C.COLUMN_FEATURE_DIRECT_MIN_P]
    elif target_mode == "num_sig":
        drop_cols = [C.COLUMN_FEATURE_DIRECT_NUM_SIG]
    elif target_mode == "binary_sig":
        # classificazione basata su direct_min_p < soglia, quindi togli almeno direct_min_p
        drop_cols = [C.COLUMN_FEATURE_DIRECT_MIN_P]
    else:
        raise ValueError(f"TARGET_MODE non supportato: {target_mode}")

    feat_cols = [c for c in feat_cols if c not in drop_cols]
    return feat_cols

FEATURE_COLS = get_feature_cols(TARGET_MODE)

# =========================
# IO
# =========================
def load_table(path: str) -> pd.DataFrame:
    result = None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File non trovato: {path}")

    if p.suffix.lower() == ".parquet":
        result = pd.read_parquet(p)
    elif p.suffix.lower() == ".csv":
        result = pd.read_csv(p)
    else:
        raise ValueError(f"Formato file non supportato: {p.suffix}")
    return result

# =========================
# PREP
# =========================
def prepare_dataframe_filtering_by_gene_target(df: pd.DataFrame, geneTarget: str) -> pd.DataFrame:
    df = df.copy()

    if C.COLUMN_GENE_NAME not in df.columns:
        raise ValueError("Manca la colonna 'gene_name'")

    needed = set(FEATURE_COLS + META_COLS + [C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_NUM_SIG])
    present = set(df.columns)
    missing = sorted(list(needed - present))
    if missing:
        raise ValueError(f"Colonne mancanti nel file: {missing}")

    df["gene_name_upper"] = df[C.COLUMN_GENE_NAME].astype(str).str.upper()

    # Filtro per il gene interessato
    df = df[df["gene_name_upper"] == geneTarget].copy()

    if df.empty:
        raise ValueError(f"Nessuna riga trovata per {geneTarget}")

    for c in FEATURE_COLS + [C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_NUM_SIG]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)

    if C.COLUMN_HAS_SMILES in df.columns:
        df[C.COLUMN_HAS_SMILES] = df[C.COLUMN_HAS_SMILES].fillna(0).astype(np.float32)

    for c in FEATURE_COLS:
        df[c] = df[c].fillna(0)

    return df

def build_target(df: pd.DataFrame, mode: str):
    if mode == TARGET_MODE_LOGP:
        eps = 1e-300
        y = -np.log10(df[C.COLUMN_FEATURE_DIRECT_MIN_P].clip(lower=eps))
        objective = "reg:squarederror"
        eval_metric = "rmse"
        is_classification = False

    elif mode == "num_sig":
        y = df[C.COLUMN_FEATURE_DIRECT_NUM_SIG].astype(np.float32)
        objective = "reg:squarederror"
        eval_metric = "rmse"
        is_classification = False

    elif mode == "binary_sig":
        y = (df[C.COLUMN_FEATURE_DIRECT_MIN_P] < P_THRESHOLD).astype(np.int32)
        objective = "binary:logistic"
        eval_metric = "logloss"
        is_classification = True

    else:
        raise ValueError(f"TARGET_MODE non valido: {mode}")

    return y, objective, eval_metric, is_classification

# =========================
# MODEL
# =========================
def build_params(objective: str, eval_metric: str):
    params = {
        "objective": objective,
        "eval_metric": eval_metric,
        "tree_method": "hist",
        "device": "cuda", # Usa GPU qui
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "lambda": 1.0,
        "alpha": 0.0,
        "seed": RANDOM_STATE,
    }
    return params


def showTopMetabolites(df_results:pd.DataFrame, numberOfTopMetabolitesToShow):
    print("\nTop 20 metaboliti candidati per " + GENE_TARGET + ":")
    cols_to_show = [
        c for c in [
            C.COLUMN_METABOLITE_ID_LOWER,
            C.COLUMN_HMDB_ID,
            C.COLUMN_FEATURE_DIRECT_MIN_P,
            C.COLUMN_FEATURE_DIRECT_NUM_SIG,
            "prediction",
            "predicted_p" if "predicted_p" in df_results.columns else None,
            "predicted_sig_probability" if "predicted_sig_probability" in df_results.columns else None
        ] if c is not None
    ]
    print(df_results[cols_to_show].head(numberOfTopMetabolitesToShow).to_string(index=False))

# =========================
# MAIN
# =========================
def main():
    print("Caricamento file: " + INPUT_FILE)
    df = load_table(INPUT_FILE)
    print(df.head(10))
    print(df.shape)

    df_gene = prepare_dataframe_filtering_by_gene_target(df, GENE_TARGET)
    print(df_gene.shape)

    print(f"Gene target: {GENE_TARGET}")
    print(f"Numero righe per {GENE_TARGET}: {len(df_gene)}")
    print(f"Numero feature usate: {len(FEATURE_COLS)}")
    print("Feature:", FEATURE_COLS)

    y, objective, eval_metric, is_classification = build_target(df_gene, TARGET_MODE)
    X = df_gene[FEATURE_COLS].astype(np.float32)

    if is_classification and y.nunique() > 1:
        stratify = y
    else:
        stratify = None

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df_gene.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify
    )

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_COLS)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=FEATURE_COLS)
    dall = xgb.DMatrix(X, feature_names=FEATURE_COLS)

    params = build_params(objective, eval_metric)

    print("\nTraining XGBoost su GPU...")
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=N_ROUNDS,
        evals=[(dtrain, "train"), (dtest, "test")],
        early_stopping_rounds=EARLY_STOPPING,
        verbose_eval=25
    )

    print("\nValutazione modello...")
    preds_test = model.predict(dtest)

    if is_classification:
        pred_label = (preds_test >= 0.5).astype(np.int32)
        acc = accuracy_score(y_test, pred_label)
        auc = roc_auc_score(y_test, preds_test) if len(np.unique(y_test)) > 1 else np.nan
        print(f"Accuracy: {acc:.6f}")
        print(f"AUC: {auc:.6f}")
    else:
        r2 = r2_score(y_test, preds_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds_test))
        print(f"R2: {r2:.6f}")
        print(f"RMSE: {rmse:.6f}")

    print("\nPredizione su tutte le righe " + GENE_TARGET + "...")
    all_preds = model.predict(dall)

    result = df_gene[META_COLS + [C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_NUM_SIG]].copy()
    result["prediction"] = all_preds

    if TARGET_MODE == TARGET_MODE_LOGP:
        result["predicted_minus_log10_p"] = all_preds
        result["predicted_p"] = np.power(10.0, -all_preds)
        sort_col = "predicted_minus_log10_p"
    elif TARGET_MODE == TARGET_MODE_NUM_SIG:
        result["predicted_num_sig"] = all_preds
        sort_col = "predicted_num_sig"
    else:
        result["predicted_sig_probability"] = all_preds
        sort_col = "predicted_sig_probability"

    result = result.sort_values(sort_col, ascending=False)

    #print("\nTop 20 metaboliti candidati per " + GENE_TARGET + ":")
    # cols_to_show = [
    #     c for c in [
    #         C.COLUMN_METABOLITE_ID_LOWER,
    #         C.COLUMN_HMDB_ID,
    #         C.COLUMN_FEATURE_DIRECT_MIN_P,
    #         C.COLUMN_FEATURE_DIRECT_NUM_SIG,
    #         "prediction",
    #         "predicted_p" if "predicted_p" in result.columns else None,
    #         "predicted_sig_probability" if "predicted_sig_probability" in result.columns else None
    #     ] if c is not None
    # ]
    #print(result[cols_to_show].head(20).to_string(index=False))
    print(showTopMetabolites(result, 20))
    #print(result.head(20))


    print("\nSalvataggio risultati...")
    result.to_csv(OUTPUT_PRED, index=False)

    gain_importance = model.get_score(importance_type="gain")
    importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_gain": [gain_importance.get(f, 0.0) for f in FEATURE_COLS]
    }).sort_values("importance_gain", ascending=False)

    importance_df.to_csv(OUTPUT_IMPORTANCE, index=False)

    print(f"Predizioni salvate in: {OUTPUT_PRED}")
    print(f"Feature importance salvate in: {OUTPUT_IMPORTANCE}")

    print("\nTop feature importance:")
    print(importance_df.head(20).to_string(index=False))

    return df_gene, y, model

if __name__ == "__main__":
    utils.pandasRemoveLimitsOptions()

    # print("Caricamento file: " + INPUT_FILE)
    # df = load_table(INPUT_FILE)
    # print(df.sample(n = 10))
    # print(df.shape)
    # df_gene = prepare_dataframe_filtering_by_gene_target(df, GENE_TARGET)
    # print(df_gene.head(10))
    # #print(df_gene.sample(n=10))
    # print(df_gene.shape)


    df_gene, y, model = main()
    print("Serializing output...")
    df_gene.to_parquet(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + GENE_TARGET.lower() + "_features.parquet")
    utils.serialize(y, C.BASE_WORKING_DIRECTORY_CIBCB2026_C + GENE_TARGET.lower() + "_y.srz")
    utils.serialize(model, C.BASE_WORKING_DIRECTORY_CIBCB2026_C + GENE_TARGET.lower() + "_model.srz")

