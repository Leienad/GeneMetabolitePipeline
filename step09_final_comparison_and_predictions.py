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

    # # 1. Aggrega per metabolita (media predizioni OOF)
    # top20_cv = (
    #     df_oof
    #     .groupby(C.COLUMN_METABOLITE_ID_LOWER)
    #     .agg(
    #         n_metabolite=C.COLUMN_METABOLITE_ID_LOWER,
    #         n_pairs=(C.COLUMN_GENE_NAME, "count"),  # numero coppie gene-metabolite
    #         direct_min_p=(C.COLUMN_FEATURE_DIRECT_MIN_P, "min"),
    #         direct_num_sig=(C.COLUMN_FEATURE_DIRECT_NUM_SIG, "max"),
    #         oof_pred_full_mean=(C.CHECK_COLUMN_PRED_FULL, "mean"),  # Ranking CV!
    #         oof_pred_net_mean=(C.CHECK_COLUMN_PRED_NET, "mean"),
    #     )
    #     # Calcola net_fraction DOPO aggregazione
    #     .assign(
    #         net_fraction=lambda x: x["oof_pred_net_mean"] / x["oof_pred_full_mean"]
    #     )
    #     .sort_values("oof_pred_full_mean", ascending=False)
    #     .head(20)
    #     .reset_index(drop=True)
    # )
    #
    # print("=== TOP 20 METABOLITI SLC25A47 da 5-FOLD CV (OOF FULL) ===")
    # print(top20_cv.round(4)[[
    #     C.COLUMN_METABOLITE_ID_LOWER,
    #     "n_pairs",
    #     "direct_min_p",
    #     "direct_num_sig",
    #     "oof_pred_full_mean",
    #     "oof_pred_net_mean",
    #     "net_fraction"
    # ]].to_string(index=False))
    #
    # # 2. Salva
    # top20_cv.to_csv(
    #     C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "slc25a47_top20_cv.csv",
    #     index=False
    # )
    # print(f"\nSalvato: slc25a47_top20_cv.csv")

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

    top20_cv["net_fraction"] = (
            top20_cv["oof_pred_net_mean"] / top20_cv["oof_pred_full_mean"]
    )
    top20_cv.loc[top20_cv["oof_pred_full_mean"] == 0, "net_fraction"] = np.nan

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
                "direct_min_p",
                "direct_num_sig",
                "oof_pred_full_mean",
                "oof_pred_net_mean",
                "net_fraction",
            ]
        ].round(4).to_string(index=False)
    )

    top20_cv.to_csv(
        C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "slc25a47_top20_cv.csv",
        index=False
    )


    # 3. Confronto con step06


    top20_step06_metabs = set(df_step06.head(20)[C.COLUMN_METABOLITE_ID_LOWER].str.lower())
    top20_cv_metabs = set(top20_cv[C.COLUMN_METABOLITE_ID_LOWER].str.lower())

    overlap = len(top20_step06_metabs & top20_cv_metabs)
    print(f"\n=== CONFRONTO step06 vs step08 ===")
    print(f"Sovrapposizione Top20: {overlap}/20 ({overlap / 20 * 100:.0f}%)")
    print(f"Solo in step06: {len(top20_step06_metabs - top20_cv_metabs)}")
    print(f"Solo in step08 CV: {len(top20_cv_metabs - top20_step06_metabs)}")

    # df_step06 = pd.read_csv(
    #     C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "slc25a47_xgb_predictions.csv"
    # )
    #
    # top20_step06 = (
    #     df_step06[[C.COLUMN_METABOLITE_ID_LOWER]]
    #     .head(20)
    #     .copy()
    # )
    # top20_step06["source"] = "step06"
    #
    # top20_step08 = top20_cv[[C.COLUMN_METABOLITE_ID_LOWER]].copy()
    # top20_step08["source"] = "step08_cv"
    #
    # set_06 = set(top20_step06[C.COLUMN_METABOLITE_ID_LOWER].astype(str).str.lower())
    # set_08 = set(top20_step08[C.COLUMN_METABOLITE_ID_LOWER].astype(str).str.lower())
    #
    # overlap = len(set_06 & set_08)
    # print(f"Overlap top20 step06 vs step08_cv: {overlap}/20")
    # print("Solo step06:", sorted(set_06 - set_08))
    # print("Solo step08_cv:", sorted(set_08 - set_06))







if __name__ == "__main__":
    utils.pandasRemoveLimitsOptions()

    final_comparison_and_predictions()