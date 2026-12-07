import constants as C
import utils
import numpy as np
import pandas as pd
import step06_random_forest as step06

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
from scipy.stats import spearmanr

PREDICTIONS_CSV = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + step06.GENE_TARGET.lower() + "_xgb_predictions.csv"

def getTopMetabolites():
    predictions = pd.read_csv(PREDICTIONS_CSV)
    top_mets = predictions.iloc[1:21, 2]
    return top_mets

def getTopMetabolitesLower():
    metabolites = getTopMetabolites()
    #metabolitesLower = list(map(lambda x: x.lower(), metabolites))
    metabolitesLower = [m.strip().lower() for m in metabolites]
    return metabolitesLower

#TOP_METABOLITES = getTopMetabolites()

def check1_biological_confirmation(features: pd.DataFrame, gene_target: str = step06.GENE_TARGET):
    print("[1] --- CHECK 1 - CONFERMA BIOLOGICA ---")
    df = features.copy()
    df[C.CHECK_COLUMN_METABOLITE_KEY] = df[C.COLUMN_METABOLITE_ID_LOWER].astype(str).str.strip().str.lower()
    top_metabolites_lower = getTopMetabolitesLower()

    sub = df[df[C.CHECK_COLUMN_METABOLITE_KEY].isin(top_metabolites_lower)].copy()
    if sub.empty:
        print("CHECK 1: nessuna riga trovata per i metaboliti top.")
        return None, None

    numeric_cols = step06.ALL_NUMERIC_FEATURES

    for c in numeric_cols:
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")

    gene_present_col = gene_target.lower() + "_present"  # nome dinamico

    summary = (
        sub.groupby(C.CHECK_COLUMN_METABOLITE_KEY, dropna=False)
        .agg(
            metabolite_name=(C.COLUMN_METABOLITE_ID_LOWER, lambda x: x.dropna().iloc[0] if x.dropna().shape[0] else np.nan),
            HMDB_ID=(C.COLUMN_HMDB_ID, lambda x: x.dropna().iloc[0] if x.dropna().shape[0] else np.nan),
            n_rows=(C.COLUMN_GENE_NAME, "size"),
            n_genes=(C.COLUMN_GENE_NAME, pd.Series.nunique),

            best_direct_min_p=(C.COLUMN_FEATURE_DIRECT_MIN_P, "min"),
            median_direct_min_p=(C.COLUMN_FEATURE_DIRECT_MIN_P, "median"),
            mean_direct_num_sig=(C.COLUMN_FEATURE_DIRECT_NUM_SIG, "mean"),
            max_direct_num_sig=(C.COLUMN_FEATURE_DIRECT_NUM_SIG, "max"),

            best_chem_neighbor_min_p=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P, "min"),
            mean_chem_neighbor_min_p=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P, "mean"),
            max_chem_neighbor_min_p=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P, "max"),

            best_react_neighbor_min_p=(C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P, "min"),

            mean_chem_neighbor_count=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT, "mean"),
            max_chem_neighbor_count=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT, "max"),

            mean_chem_neighbor_num_sig=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG, "mean"),
            max_chem_neighbor_num_sig=(C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG, "max"),

            mean_react_neighbor_count=(C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT, "mean"),
            max_react_neighbor_count=(C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT, "max"),

            mean_react_neighbor_num_sig=(C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG, "mean"),
            max_react_neighbor_num_sig=(C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG, "max"),



            #slc25a47_present=(C.COLUMN_GENE_NAME, lambda x: int(x.astype(str).str.upper().eq(gene_target).any())),
            **{gene_present_col: (C.COLUMN_GENE_NAME, lambda x: int(x.astype(str).str.upper().eq(gene_target).any()))}
        )
        .reset_index(drop=True)
    )

    print("\n=== CHECK 1: Summary per metabolita top ===")
    print(
        summary.sort_values([gene_present_col, "best_direct_min_p"],
                            ascending=[False, True]).to_string(index=False)
    )
    return summary, sub



def get_feature_cols_network():
    return step06.CHEM_COLS + step06.REACT_COLS + step06.EXTRA_NUMERIC_COLS

def check2_network_only_model(features: pd.DataFrame, y_all, all_feature_columns, model_full=None):
    print("[2] --- CHECK 2 - NETWORK-ONLY MODEL ---")
    # FULL MODEL: se hai già model_full e predizioni, puoi saltare questa parte
    all_feature_columns.remove(C.COLUMN_FEATURE_DIRECT_MIN_P)
    if model_full is not None:
        X_full = features[all_feature_columns].astype(np.float32)
        Xf_train, Xf_test, yf_train, yf_test = train_test_split(
            X_full, y_all, test_size=0.2, random_state=42
        )

        dXf_test = xgb.DMatrix(Xf_test, feature_names=all_feature_columns)
        preds_full = model_full.predict(dXf_test)

        r2_full = r2_score(yf_test, preds_full)
        rmse_full = np.sqrt(mean_squared_error(yf_test, preds_full))
        print("\n=== CHECK 2: FULL MODEL (già allenato) ===")
        print(f"R2 full:  {r2_full:.4f}")
        print(f"RMSE full: {rmse_full:.4f}")

    # NETWORK-ONLY MODEL (XGBoost GPU; se usi RF, sostituisci con il tuo RF)
    net_features = get_feature_cols_network()
    X_net = features[net_features].astype(np.float32)
    Xn_train, Xn_test, yn_train, yn_test = train_test_split(
        X_net, y_all, test_size=0.2, random_state=42
    )

    dtrain_net = xgb.DMatrix(Xn_train, label=yn_train, feature_names=net_features)
    dtest_net = xgb.DMatrix(Xn_test, label=yn_test, feature_names=net_features)

    params_net = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "lambda": 1.0,
        "alpha": 0.0,
        "seed": 42,
    }
    model_net = xgb.train(
        params_net,
        dtrain_net,
        num_boost_round=400,
        evals=[(dtrain_net, "train"), (dtest_net, "test")],
        early_stopping_rounds=30,
        verbose_eval=50,
    )
    preds_net = model_net.predict(dtest_net)
    r2_net = r2_score(yn_test, preds_net)
    rmse_net = np.sqrt(mean_squared_error(yn_test, preds_net))

    print("\n=== CHECK 2: NETWORK-ONLY MODEL (chem + react) ===")
    print(f"R2 net:  {r2_net:.4f}")
    print(f"RMSE net: {rmse_net:.4f}")

    return model_net, net_features

def check3_4predictionsFullVSNetworkRowByRow(df_gene: pd.DataFrame, model_full, model_net, all_features, features_net):
    print("[3-4] --- PRELUDIO CHECK 3-4 - Predictions Full vs Network ---")
    # ----- PREDIZIONI PER TUTTE LE RIGHE DEL GENE TARGET -----

    # X per i due modelli
    X_full_all = df_gene[all_features].astype(np.float32)
    X_net_all = df_gene[features_net].astype(np.float32)

    d_full_all = xgb.DMatrix(X_full_all, feature_names=all_features)
    d_net_all = xgb.DMatrix(X_net_all, feature_names=features_net)

    df_gene = df_gene.copy()
    df_gene[C.CHECK_COLUMN_PRED_FULL] = model_full.predict(d_full_all)
    df_gene[C.CHECK_COLUMN_PRED_NET] = model_net.predict(d_net_all)

    df_gene[C.CHECK_DELTA_PRED] = df_gene[C.CHECK_COLUMN_PRED_FULL] - df_gene[C.CHECK_COLUMN_PRED_NET]
    df_gene["abs_delta_pred"] = df_gene[C.CHECK_DELTA_PRED].abs()

    df_gene.to_csv(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "df_" + step06.GENE_TARGET + "_gene.csv")

    # Group-by per metabolita
    group = (
        df_gene
        .groupby(C.COLUMN_METABOLITE_ID_LOWER)
        .agg(
            n_pairs=(C.COLUMN_GENE_NAME, "size"),
            mean_pred_full=(C.CHECK_COLUMN_PRED_FULL, "mean"),
            mean_pred_net=(C.CHECK_COLUMN_PRED_NET, "mean"),
            mean_delta=(C.CHECK_DELTA_PRED, "mean"),
            mean_abs_delta=("abs_delta_pred", "mean"),
            best_pred_full=(C.CHECK_COLUMN_PRED_FULL, "max"),
            best_pred_net=(C.CHECK_COLUMN_PRED_NET, "max"),
            any_react_data=(C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT, lambda x: x.notna().any()),
        )
        .reset_index()
    )

    # Frazione di segnale spiegata dalla rete
    group[C.CHECK_NET_FRACTION] = group[C.CHECK_COLUMN_MEAN_PRED_NET] / group[C.CHECK_COLUMN_MEAN_PRED_FULL]
    group.loc[group[C.CHECK_COLUMN_MEAN_PRED_FULL] == 0, C.CHECK_NET_FRACTION] = np.nan

    # Ranking per confronto stabilità
    group[C.CHECK_COLUMN_RANK_FULL] = group[C.CHECK_COLUMN_MEAN_PRED_FULL].rank(ascending=False, method="min")
    group[C.CHECK_COLUMN_RANK_NET] = group[C.CHECK_COLUMN_MEAN_PRED_NET].rank(ascending=False, method="min")
    group[C.CHECK_RANK_SHIFT] = group[C.CHECK_COLUMN_RANK_NET] - group[C.CHECK_COLUMN_RANK_FULL]

    top_metabolites_lower = getTopMetabolitesLower()

    # Focus solo sui tuoi top 20 (per check 3/4)
    summary_top20 = group[group[C.COLUMN_METABOLITE_ID_LOWER].isin([m.lower() for m in top_metabolites_lower])].copy()

    # Ordina per importanza nel modello full
    summary_top20 = summary_top20.sort_values(C.CHECK_COLUMN_MEAN_PRED_FULL, ascending=False)

    cols_show = [
        C.COLUMN_METABOLITE_ID_LOWER,
        "n_pairs",
        "any_react_data",
        C.CHECK_COLUMN_MEAN_PRED_FULL,
        C.CHECK_COLUMN_MEAN_PRED_NET,
        C.CHECK_NET_FRACTION,
        "mean_abs_delta",
        C.CHECK_COLUMN_RANK_FULL,
        C.CHECK_COLUMN_RANK_NET,
        C.CHECK_RANK_SHIFT,
    ]

    print("=== CHECK 3/4: top 20, contributo della rete e stabilità del ranking ===")
    print(summary_top20[cols_show].to_string(index=False))

    return group

def check4(group: pd.DataFrame):
    # su TUTTI i metaboliti del gene target (group è il df groupby già calcolato)
    rho, pval = spearmanr(group[C.CHECK_COLUMN_RANK_FULL], group[C.CHECK_COLUMN_RANK_NET])
    print(f"=== CHECK 4: STABILITÀ RANKING (Spearman corr) ===")
    print(f"Spearman ρ (full vs net): {rho:.4f} (p={pval:.4f})")
    print(f"N metaboliti: {len(group)}")

    if rho > 0.8:
        print("✓ Ranking MOLTO STABILE: rete conserva bene l'ordine del full.")
    elif rho > 0.6:
        print("✓ Ranking ABBastanza STABILE: rete mantiene ordine generale.")
    elif rho > 0.4:
        print("⚠ Ranking MODERATAMENTE STABILE: rete cambia qualcosa.")
    else:
        print("✗ Ranking INSTABILE: rete stravolge l'ordine del full.")

    # metaboliti con |rank_shift| piccolo E net_fraction decente
    stable = group[
        (group[C.CHECK_RANK_SHIFT].abs() < 50) &
        (group[C.CHECK_NET_FRACTION] > 0.7)
        ].sort_values(C.CHECK_COLUMN_RANK_FULL)

    print("\nTop metaboliti STABILI (rete li tiene in posizione):")
    print(stable[[C.COLUMN_METABOLITE_ID_LOWER, C.CHECK_NET_FRACTION, C.CHECK_RANK_SHIFT]].head(10))


if __name__ == "__main__":
    print("Deserializing files...")
    features = pd.read_parquet(C.FULL_FEATURES_FILE_PATH_STEP5_REACTION_COMPLETE_PARQUET)
    df_gene = pd.read_parquet(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + step06.GENE_TARGET.lower() + "_features.parquet")
    y = utils.deserialize(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + step06.GENE_TARGET.lower() + "_y.srz")
    model = utils.deserialize(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + step06.GENE_TARGET.lower() + "_model.srz")

    all_features = step06.ALL_NUMERIC_FEATURES

    summary, sub = check1_biological_confirmation(features)
    model_net, net_features = check2_network_only_model(df_gene, y, all_features, model)

    group = check3_4predictionsFullVSNetworkRowByRow(df_gene, model, model_net, all_features, net_features)

    check4(group)

    #print(getTopMetabolitesLower())
    # top_keys = [m.strip().lower() for m in TOP_METABOLITES]
    # print(top_keys)

