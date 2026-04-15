import json
import numpy as np
import pandas as pd
import networkx as nx
import step04_features_chemical_neighbors as step04
import time
import constants as C
import utils

RECON_3D_FILE_PATH = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "Recon3D.json"


def extract_hmdb(metabolite):
    ann = metabolite.get("annotation", {})
    #print(ann)
    result = None
    if not isinstance(ann, dict):
        result = None
    else:

        # caso più comune
        if "HMDB" in ann:
            result = ann["HMDB"]
        else:
            # fallback: cerca una chiave HMDB/hmdb
            for k, v in ann.items():
                if "HMDB" in str(k).upper():
                    result = v
                    break

    return result

def createReactionMap(recon3Djson):
    reactions = recon3Djson["reactions"]
    # metabolites = pd.DataFrame(recon3Djson["metabolites"])
    print("Creating reaction map G_React...")
    edges = []
    for rxn in reactions:
        rxn_id = rxn["id"]

        # In Recon3D di solito è un dict: metabolite_id -> coefficiente stechiometrico
        mets = list(rxn["metabolites"].keys())

        if len(mets) < 2:
            continue

        for i in range(len(mets)):
            for j in range(i + 1, len(mets)):
                edges.append((mets[i], mets[j], rxn_id))

    edges_df = pd.DataFrame(edges, columns=["met1", "met2", "rxn_id"])
    G_react = nx.from_pandas_edgelist(edges_df, "met1", "met2", edge_attr="rxn_id")
    print(f"G_react: {len(G_react.nodes())} nodi, {len(G_react.edges())} edges")
    return G_react

def createReconMetId(recon3Djson, features: pd.DataFrame):
    print("Extracting HMDB ID from Recon3D and mapping it to the features file (recon_met_id)...")
    met_df = pd.DataFrame(recon3Djson["metabolites"])
    #print(met_df.head(100))
    met_df[C.COLUMN_HMDB_ID] = met_df.apply(extract_hmdb, axis=1)
    #print(met_df.head(100))

    # metabolites = pd.DataFrame(recon3Djson["metabolites"])
    # print(metabolites.head(100))
    #
    # recon_map = (
    #     met_df
    #     .dropna(subset=[C.COLUMN_HMDB_ID])
    #     .drop_duplicates(subset=[C.COLUMN_HMDB_ID])
    #     .set_index(C.COLUMN_HMDB_ID)["id"]
    #     .to_dict()
    # )
    #
    # features[C.COLUMN_RECON_MET_ID] = features[C.COLUMN_HMDB_ID].map(recon_map)
    #
    # print(met_df[["id", C.COLUMN_HMDB_ID]].dropna().head(10))
    # print(features[C.COLUMN_RECON_MET_ID].notna().mean())
    # print(features[[C.COLUMN_HMDB_ID, C.COLUMN_RECON_MET_ID]].drop_duplicates().head(20))

    recon_map = {}
    for _, met in met_df.iterrows():
        recon_id = met["id"]
        hmdb_list = met[C.COLUMN_HMDB_ID]
        if hmdb_list is not None:
            for hmdb in hmdb_list:
                recon_map[hmdb] = recon_id  # sovrascrive se duplicati

    print(f"Mapping: {len(recon_map)} HMDB unici → Recon3D metaboliti")

    features[C.COLUMN_RECON_MET_ID] = features[C.COLUMN_HMDB_ID].map(recon_map)

    # # Metaboliti Recon3D con HMDB
    # print("Recon3D metaboliti con HMDB:", (met_df[C.COLUMN_HMDB_ID].str.len() > 0).sum())
    # print("\nEsempi HMDB_ID:")
    # print(met_df[met_df[C.COLUMN_HMDB_ID].str.len() > 0][["id", C.COLUMN_HMDB_ID]].head())
    #
    # # Match su features
    # print(f"\nMatch Recon3D: {features['recon_met_id'].notna().mean():.1%}")
    # print(features[[C.COLUMN_HMDB_ID, C.COLUMN_RECON_MET_ID]].dropna().head())

    return features

def createReactionMapAndFeatures(features: pd.DataFrame):
    with open(RECON_3D_FILE_PATH) as f:
        recon3Djson = json.load(f)

    G_react = createReactionMap(recon3Djson)

    features = createReconMetId(recon3Djson, features)

    print("---Computing features...")
    reaction_feature_df = build_reaction_feature_table(G_react, features)

    print("---Merging with features file...")
    features = features.merge(
        reaction_feature_df,
        on=C.COLUMN_RECON_MET_ID,
        how="left"
    )

    # react_features_df = features[C.COLUMN_RECON_MET_ID].apply(
    #     get_reaction_features,
    #     args=(G_react, features)
    # )
    #
    # features = pd.concat([features, react_features_df], axis=1)

    print("Saving feature file...")
    features.to_parquet(C.FULL_FEATURES_FILE_PATH_STEP5_REACTION_COMPLETE_PARQUET)

    print(features[[C.COLUMN_RECON_MET_ID, C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT, C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG,
                    C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P, C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA]].describe())
    print("\nEsempi:")
    print(features[features[C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG] > 0][
              [C.COLUMN_HMDB_ID, C.COLUMN_RECON_MET_ID, C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG, C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P]
          ].head())

    print("*****************************************************")
    print(reaction_feature_df.head(100))
    print("-----------------------------------------------------")
    print(features[
              [C.COLUMN_RECON_MET_ID,
               C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT,
               C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG,
               C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P,
               C.COLUMN_FEATURE_REACT_NEIGHBOR_SECOND_MIN_P,
               C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA]
          ].head(100))



# def get_reaction_features(recon_met_id, G_react, features_df):
#     """Calcola reaction features con parametri espliciti"""
#     print("---Recon met id: "+str(recon_met_id))
#     if pd.isna(recon_met_id) or recon_met_id not in G_react:
#         return pd.Series({
#             'react_neighbor_min_p': np.nan,
#             'react_neighbor_second_min_p': np.nan,
#             'react_neighbor_num_sig': 0,
#             'react_neighbor_max_beta': np.nan,
#             'react_neighbor_count': 0
#         })
#
#     neighbors = list(G_react.neighbors(recon_met_id))
#
#     if len(neighbors) == 0:
#         return pd.Series({
#             'react_neighbor_min_p': np.nan,
#             'react_neighbor_second_min_p': np.nan,
#             'react_neighbor_num_sig': 0,
#             'react_neighbor_max_beta': np.nan,
#             'react_neighbor_count': 0
#         })
#
#     # Filtra vicini SIGNIFICATIVI usando direct_num_sig > 0
#     sig_neighbors = features_df[
#         (features_df['recon_met_id'].isin(neighbors)) &
#         (features_df['direct_num_sig'] > 0)
#         ]
#
#     if len(sig_neighbors) == 0:
#         return pd.Series({
#             'react_neighbor_min_p': np.nan,
#             'react_neighbor_second_min_p': np.nan,
#             'react_neighbor_num_sig': 0,
#             'react_neighbor_max_beta': np.nan,
#             'react_neighbor_count': len(neighbors)
#         })
#
#     react_features = pd.Series({
#         'react_neighbor_min_p': sig_neighbors['direct_min_p'].min(),
#         'react_neighbor_second_min_p': sig_neighbors['direct_second_min_p'].min(),
#         'react_neighbor_num_sig': len(sig_neighbors),
#         'react_neighbor_max_beta': sig_neighbors['direct_max_beta'].max(),
#         'react_neighbor_count': len(neighbors)
#     })
#
#     return react_features

#def get_reaction_features(recon_met_id, G_react, features):
    # """Calcola reaction features per un metabolita Recon3D"""
    # if pd.isna(recon_met_id) or recon_met_id not in G_react:
    #     return pd.Series({
    #         'react_neighbor_min_p': np.nan,
    #         'react_neighbor_second_min_p': np.nan,
    #         'react_neighbor_num_sig': 0,
    #         'react_neighbor_max_beta': np.nan,
    #         'react_neighbor_count': 0
    #     })
    #
    # neighbors = list(G_react.neighbors(recon_met_id))
    # rxns = [G_react[recon_met_id][nb]['rxn_id'] for nb in neighbors]
    #
    # if len(rxns) == 0:
    #     return pd.Series({
    #         'react_neighbor_min_p': np.nan,
    #         'react_neighbor_second_min_p': np.nan,
    #         'react_neighbor_num_sig': 0,
    #         'react_neighbor_max_beta': np.nan,
    #         'react_neighbor_count': 0
    #     })
    #
    # # Filtra solo reazioni significative (p < 0.05, beta non zero)
    # sig_rxns = features[
    #     (features['recon_met_id'].isin(neighbors)) &
    #     (features['p'] < 0.05) &
    #     (features['beta'].notna()) &
    #     (features['beta'] != 0)
    #     ]
    #
    # if len(sig_rxns) == 0:
    #     return pd.Series({
    #         'react_neighbor_min_p': np.nan,
    #         'react_neighbor_second_min_p': np.nan,
    #         'react_neighbor_num_sig': 0,
    #         'react_neighbor_max_beta': np.nan,
    #         'react_neighbor_count': len(neighbors)
    #     })
    #
    # # Features sui vicini significativi
    # react_features = pd.Series({
    #     'react_neighbor_min_p': sig_rxns['p'].min(),
    #     'react_neighbor_second_min_p': sig_rxns['p'].nsmallest(2).iloc[1] if len(sig_rxns) >= 2 else np.nan,
    #     'react_neighbor_num_sig': len(sig_rxns),
    #     'react_neighbor_max_beta': sig_rxns['beta'].abs().max(),
    #     'react_neighbor_count': len(neighbors)
    # })
    #
    # return react_features


def build_reaction_feature_table(G_react, features_df):
    # 1. Tieni solo le righe utili e significative
    sig = features_df.loc[
        features_df[C.COLUMN_RECON_MET_ID].notna() & (features_df[C.COLUMN_FEATURE_DIRECT_NUM_SIG] > 0),
        [C.COLUMN_RECON_MET_ID, C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P, C.COLUMN_FEATURE_DIRECT_MAX_BETA]
    ].copy()

    # 2. Aggrega una volta sola per recon_met_id
    #    Se lo stesso recon_met_id compare più volte in features,
    #    qui lo compatto in un solo record
    sig_agg = (
        sig.groupby(C.COLUMN_RECON_MET_ID, as_index=True)
           .agg({
               C.COLUMN_FEATURE_DIRECT_MIN_P: "min",
               C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P: "min",
               C.COLUMN_FEATURE_DIRECT_MAX_BETA: "max"
           })
    )

    # Dizionari per lookup rapido
    min_p_map = sig_agg[C.COLUMN_FEATURE_DIRECT_MIN_P].to_dict()
    second_min_p_map = sig_agg[C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P].to_dict()
    max_beta_map = sig_agg[C.COLUMN_FEATURE_DIRECT_MAX_BETA].to_dict()
    sig_recon_ids = set(sig_agg.index)

    # 3. Precompute neighbors una volta sola
    neighbor_map = {node: set(G_react.neighbors(node)) for node in G_react.nodes}

    # 4. Calcola feature UNA sola volta per ogni recon_met_id unico presente in features
    unique_recon_ids = features_df[C.COLUMN_RECON_MET_ID].dropna().unique()

    out = {}
    counter = 0
    for rid in unique_recon_ids:
        counter += 1
        print("---Scanning: "+str(rid)+"/"+str(len(unique_recon_ids)))
        neighbors = neighbor_map.get(rid, set())
        neighbor_count = len(neighbors)

        if neighbor_count == 0:
            out[rid] = {
                C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P: np.nan,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_SECOND_MIN_P: np.nan,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG: 0,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA: np.nan,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT: 0
            }
            continue

        sig_neighbors = neighbors & sig_recon_ids

        if not sig_neighbors:
            out[rid] = {
                C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P: np.nan,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_SECOND_MIN_P: np.nan,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG: 0,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA: np.nan,
                C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT: neighbor_count
            }
            continue

        neighbor_min_ps = [min_p_map[n] for n in sig_neighbors if pd.notna(min_p_map.get(n))]
        neighbor_second_min_ps = [second_min_p_map[n] for n in sig_neighbors if pd.notna(second_min_p_map.get(n))]
        neighbor_betas = [max_beta_map[n] for n in sig_neighbors if pd.notna(max_beta_map.get(n))]

        neighbor_min_ps.sort()
        neighbor_second_min_ps.sort()

        out[rid] = {
            C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P: neighbor_min_ps[0] if len(neighbor_min_ps) >= 1 else np.nan,
            C.COLUMN_FEATURE_REACT_NEIGHBOR_SECOND_MIN_P: neighbor_second_min_ps[0] if len(neighbor_second_min_ps) >= 1 else np.nan,
            C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG: len(sig_neighbors),
            C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA: max(neighbor_betas) if len(neighbor_betas) >= 1 else np.nan,
            C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT: neighbor_count
        }

    reaction_feature_df = pd.DataFrame.from_dict(out, orient="index")
    reaction_feature_df.index.name = C.COLUMN_RECON_MET_ID
    reaction_feature_df = reaction_feature_df.reset_index()

    return reaction_feature_df

def createSummaryTable(features: pd.DataFrame):
    summary_table = (
        features
        .groupby([C.COLUMN_METABOLITE_ID_LOWER], dropna=False, as_index=False)
        .agg(
            recon_met_id=(C.COLUMN_RECON_MET_ID, "first"),
            n_rows=(C.COLUMN_METABOLITE_ID_LOWER, "size"),
            direct_num_sig=(C.COLUMN_FEATURE_DIRECT_NUM_SIG, "max"),
            direct_min_p=(C.COLUMN_FEATURE_DIRECT_MIN_P, "min"),
            direct_second_min_p=(C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P, "min"),
            direct_max_beta=(C.COLUMN_FEATURE_DIRECT_MAX_BETA, "max"),
            react_neighbor_count=(C.COLUMN_FEATURE_REACT_NEIGHBOR_COUNT, "max"),
            react_neighbor_num_sig=(C.COLUMN_FEATURE_REACT_NEIGHBOR_NUM_SIG, "max"),
            react_neighbor_min_p=(C.COLUMN_FEATURE_REACT_NEIGHBOR_MIN_P, "min"),
            react_neighbor_second_min_p=(C.COLUMN_FEATURE_REACT_NEIGHBOR_SECOND_MIN_P, "min"),
            react_neighbor_max_beta=(C.COLUMN_FEATURE_REACT_NEIGHBOR_MAX_BETA, "max")
        )
    )
    return summary_table

if __name__ == "__main__":
    start = time.time()
    utils.pandasRemoveLimitsOptions()

    print("Reading feature file: "+step04.FULL_FEATURES_FILE_PATH_STEP4_FINAL+"...")
    features = pd.read_parquet(step04.FULL_FEATURES_FILE_PATH_STEP4_FINAL)
    print(features.head(10))

    createReactionMapAndFeatures(features)

    print("Reading feature file: " + C.FULL_FEATURES_FILE_PATH_STEP5_REACTION_COMPLETE_PARQUET + "...")
    features = pd.read_parquet(C.FULL_FEATURES_FILE_PATH_STEP5_REACTION_COMPLETE_PARQUET)
    #print(features.head(100))

    print("Creating summary table...")
    summaryTable = createSummaryTable(features)
    print("Saving summary table...")
    summaryTable.to_csv(C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "summary_table.csv")

    end = time.time()
    elapsed = end - start
    print("Elapsed seconds: " + str(elapsed))


