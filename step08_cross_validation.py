"""
Step 08: 5-Fold Cross-Validation FULL vs NET per il gene target
- Compatibile con step06_random_forest.py e step07_diagnostic_checks.py
- Riutilizza FEATURE_COLS, CHEM_COLS, REACT_COLS, EXTRA_NUMERIC_COLS
- Stessi parametri XGBoost GPU
- Output: summary + OOF predictions per check successivi
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, roc_auc_score

import constants as C
import utils
import step06_random_forest as step06


TITLE = f"5-Fold CV - {step06.GENE_TARGET} - {step06.TARGET_MODE}"

N_FOLDS = 5

OUTPUT_CV_SUMMARY = (
    C.BASE_WORKING_DIRECTORY_CIBCB2026_C
    + step06.GENE_TARGET.lower()
    + "_xgb_5fold_cv_summary.csv"
)

OUTPUT_CV_OOF = (
    C.BASE_WORKING_DIRECTORY_CIBCB2026_C
    + step06.GENE_TARGET.lower()
    + "_xgb_5fold_cv_oof.csv"
)


def get_feature_cols_network():
    """Net features = CHEM_COLS + REACT_COLS + EXTRA_NUMERIC_COLS (esclude DIRECT)"""
    return step06.CHEM_COLS + step06.REACT_COLS + step06.EXTRA_NUMERIC_COLS


def check5_cross_validation_full_vs_net(features: pd.DataFrame, y_all):
    """
    CHECK 5 - 5-FOLD CROSS-VALIDATION FULL vs NET
    Compatibile con step07_diagnostic_checks.py
    """
    print("[5] --- CHECK 5 - 5-FOLD CROSS-VALIDATION FULL vs NET ---")

    df_gene = step06.prepare_dataframe_filtering_by_gene_target(
        features, step06.GENE_TARGET
    )
    y, objective, eval_metric, is_classification = step06.build_target(
        df_gene, step06.TARGET_MODE
    )

    print(f"Gene target: {step06.GENE_TARGET}")
    print(f"Righe: {len(df_gene)} | TARGET_MODE: {step06.TARGET_MODE}")
    print(f"Is classification: {is_classification}")

    feature_cols_full = step06.FEATURE_COLS.copy()
    feature_cols_net = get_feature_cols_network()

    print(f"Full features: {len(feature_cols_full)}")
    print(f"Net features: {len(feature_cols_net)}")

    # FULL MODEL CV
    print("\n=== FULL MODEL 5-FOLD CV ===")
    df_cv_full, oof_full, summary_full = _run_cv_single_set(
        df_gene, y, feature_cols_full, objective, eval_metric, is_classification, "FULL"
    )

    # NET MODEL CV
    print("\n=== NET MODEL 5-FOLD CV ===")
    df_cv_net, oof_net, summary_net = _run_cv_single_set(
        df_gene, y, feature_cols_net, objective, eval_metric, is_classification, "NET"
    )

    # SUMMARY COMBINATO
    df_cv_summary = pd.concat([summary_full, summary_net], ignore_index=True)

    print("\n=== CHECK 5: SUMMARY 5-FOLD CV ===")
    print(df_cv_summary.to_string(index=False))

    # SALVA
    df_cv_summary.to_csv(OUTPUT_CV_SUMMARY, index=False)

    # OOF predictions (compatibile con step07)
    df_oof = df_gene[
        step06.META_COLS
        + [C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_NUM_SIG]
    ].copy()
    df_oof["y_true"] = y.values
    df_oof[C.CHECK_COLUMN_PRED_FULL] = oof_full
    df_oof[C.CHECK_COLUMN_PRED_NET] = oof_net
    df_oof["delta_pred"] = df_oof[C.CHECK_COLUMN_PRED_FULL] - df_oof[C.CHECK_COLUMN_PRED_NET]
    df_oof["abs_delta_pred"] = df_oof["delta_pred"].abs()

    if step06.TARGET_MODE == step06.TARGET_MODE_LOGP:
        df_oof["predicted_p_full"] = np.power(10.0, -df_oof[C.CHECK_COLUMN_PRED_FULL])
        df_oof["predicted_p_net"] = np.power(10.0, -df_oof[C.CHECK_COLUMN_PRED_NET])

    df_oof.to_csv(OUTPUT_CV_OOF, index=False)

    print(f"\nCV Summary: {OUTPUT_CV_SUMMARY}")
    print(f"OOF Predictions: {OUTPUT_CV_OOF}")

    return df_cv_summary, df_oof


def _run_cv_single_set(df_gene, y, feature_cols, objective, eval_metric, is_classification, label):
    """Esegue 5-fold CV per un singolo set di feature"""
    X = df_gene[feature_cols].astype(np.float32)

    if is_classification and y.nunique() > 1:
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=step06.RANDOM_STATE)
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=step06.RANDOM_STATE)

    params = step06.build_params(objective, eval_metric)

    fold_results = []
    oof_pred = np.full(len(df_gene), np.nan)

    for fold, (train_idx, test_idx) in enumerate(kf.split(X, y if is_classification else None), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[test_idx]

        dtrain = xgb.DMatrix(X_tr, label=y_tr, feature_names=feature_cols)
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=step06.N_ROUNDS,
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=step06.EARLY_STOPPING,
            verbose_eval=False
        )

        y_pred = model.predict(dval)
        oof_pred[test_idx] = y_pred

        if is_classification:
            y_pred_bin = (y_pred >= 0.5).astype(np.int32)
            acc = accuracy_score(y_val, y_pred_bin)
            auc = roc_auc_score(y_val, y_pred) if len(np.unique(y_val)) > 1 else np.nan

            fold_results.append({
                "fold": fold,
                "accuracy": acc,
                "auc": auc
            })
            print(f"  Fold {fold:2d}: ACC={acc:.4f} AUC={auc:.4f}")
        else:
            r2 = r2_score(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))

            fold_results.append({
                "fold": fold,
                "r2": r2,
                "rmse": rmse
            })
            print(f"  Fold {fold:2d}: R2={r2:.4f} RMSE={rmse:.4f}")

    df_folds = pd.DataFrame(fold_results)

    summary_row = {
        "model_label": label,
        "n_features": len(feature_cols)
    }

    if is_classification:
        summary_row.update({
            "mean_accuracy": df_folds["accuracy"].mean(),
            "std_accuracy": df_folds["accuracy"].std(),
            "mean_auc": df_folds["auc"].mean(),
            "std_auc": df_folds["auc"].std(),
        })
    else:
        summary_row.update({
            "mean_r2": df_folds["r2"].mean(),
            "std_r2": df_folds["r2"].std(),
            "mean_rmse": df_folds["rmse"].mean(),
            "std_rmse": df_folds["rmse"].std(),
        })

    return df_folds, oof_pred, pd.DataFrame([summary_row])


def final_checks():
    importance_df = pd.read_csv(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + step06.GENE_TARGET.lower() + "_xgb_feature_importance.csv")
    print("Top 5 features FULL:")
    print(importance_df.head())

    df_oof = pd.read_csv(OUTPUT_CV_OOF)
    corr_full_net = df_oof[C.CHECK_COLUMN_PRED_FULL].corr(df_oof[C.CHECK_COLUMN_PRED_NET])
    print(f"Correlazione OOF FULL vs NET: {corr_full_net:.3f}")


# Standalone execution
if __name__ == "__main__":
    print(TITLE)
    utils.pandasRemoveLimitsOptions()

    features = step06.load_table(step06.INPUT_FILE)
    df_cv_summary, df_oof = check5_cross_validation_full_vs_net(features, None)

    final_checks()

    print("\n=== EXECUZIONE COMPLETATA ===")