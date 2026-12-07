import numpy as np
import pandas as pd
import constants as C
import step06_random_forest
import utils
import step06_random_forest as step06
import step08_cross_validation as step08


def final_comparison_and_predictions():
    df_step06 = pd.read_csv(
        step06_random_forest.OUTPUT_PRED
    )

    # Carica OOF predictions da step08
    df_oof = pd.read_csv(
        step08.OUTPUT_CV_OOF
    )

    print("=== TOP 20 METABOLITI Single Split ===")
    step06.showTopMetabolites(df_step06, 20)

    top20_cv = (
        df_oof
        .groupby(C.COLUMN_METABOLITE_ID_LOWER, dropna=False)
        .agg(
            n_pairs=(C.COLUMN_GENE_NAME, "size"),
            direct_min_p=(C.COLUMN_FEATURE_DIRECT_MIN_P, "min"),
            direct_num_sig=(C.COLUMN_FEATURE_DIRECT_NUM_SIG, "max"),
            oof_pred_full_mean=(C.CHECK_COLUMN_PRED_FULL, "mean"),
            oof_pred_net_mean=(C.CHECK_COLUMN_PRED_NET, "mean"),
            hmdb_id=(C.COLUMN_HMDB_ID, lambda x: x.dropna().iloc[0] if x.dropna().shape[0] else np.nan),
        )
        .reset_index()
    )

    top20_cv[C.CHECK_NET_FRACTION] = (
            top20_cv["oof_pred_net_mean"] / top20_cv["oof_pred_full_mean"]
    )
    top20_cv.loc[top20_cv["oof_pred_full_mean"] == 0, C.CHECK_NET_FRACTION] = np.nan

    top20_cv = (
        top20_cv
        .sort_values("oof_pred_full_mean", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    print("=== TOP 20 METABOLITI da 5-fold CV (OOF FULL) ===")
    print(
        top20_cv[
            [
                C.COLUMN_METABOLITE_ID_LOWER,
                "hmdb_id",
                "n_pairs",
                C.COLUMN_FEATURE_DIRECT_MIN_P,
                C.COLUMN_FEATURE_DIRECT_NUM_SIG,
                "oof_pred_full_mean",
                "oof_pred_net_mean",
                C.CHECK_NET_FRACTION
            ]
        ].round(4).to_string(index=False)
    )

    top20_cv.to_csv(
        C.BASE_WORKING_DIRECTORY_CIBCB2026_C + step06.GENE_TARGET.lower() + "_top20_cv.csv",
        index=False
    )

    # 3. Confronto con step06

    top20_step06_metabs = set(df_step06.head(20)[C.COLUMN_METABOLITE_ID_LOWER].str.lower())

    top20_cv_metabs = set(top20_cv[C.COLUMN_METABOLITE_ID_LOWER].str.lower())
    print(top20_cv[C.COLUMN_METABOLITE_ID_LOWER].str.lower())

    overlap = len(top20_step06_metabs & top20_cv_metabs)
    print(f"\n=== CONFRONTO step06 vs step08 ===")
    print(f"Sovrapposizione Top20: {overlap}/20 ({overlap / 20 * 100:.0f}%)")
    print(f"Solo in step06: {len(top20_step06_metabs - top20_cv_metabs)}")
    print(f"Solo in step08 CV: {len(top20_cv_metabs - top20_step06_metabs)}")



if __name__ == "__main__":
    utils.pandasRemoveLimitsOptions()

    final_comparison_and_predictions()