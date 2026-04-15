import time
import numpy as np
import pandas as pd
import step03_features_gwas as step03
import utils
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
import constants as C

METABO_ANALYST_EXPORT_FILE_PATH = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "metaboanalyst_name_map_full.csv"
FULL_FEATURES_FILE_PATH_STEP4_CHEMICAL_CLASS = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gene_met_gwas_features_chemical.parquet"
FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_STRUCT = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gene_met_gwas_features_chemical_intermediate_struct.parquet"
FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_CLASS = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gene_met_gwas_features_chemical_intemediate_class.parquet"
FULL_FEATURES_FILE_PATH_STEP4_FINAL = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gene_met_gwas_features_chemical_final.parquet"

# Step04 - (2)
def computeChemicalNeighborFeaturesAndMergeWithDataSet(features: pd.DataFrame):
    print("Starting computation of chemical similarity features for metabolites with SMILES:")
    chemicalNeighbourFeaturesStruct = computeChemicalNeighbourFeaturesForMetabolitesWithSMILES(features)
    print("Merging chemical similarity features (for structure) with GWAS features dataset...")
    features = features.merge(
        chemicalNeighbourFeaturesStruct,
        on=[C.COLUMN_GENE_NAME, C.COLUMN_METABOLITE_ID_LOWER],
        how="left"
    )

    print("Saving features file (intermediate): "+FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_STRUCT)
    features.to_parquet(FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_STRUCT)
    # print("Reading file...")
    # features = pd.read_parquet(FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_STRUCT)

    print("Starting computation of chemical similarity features for metabolites WITHOUT SMILES:")
    chemicalNeighbourFeaturesClass = computeChemicalNeighbourFeaturesForMetabolitesWithoutSMILES(features)
    print("Merging chemical similarity features (for class) with GWAS features dataset...")
    features = features.merge(
        chemicalNeighbourFeaturesClass,
        on=[C.COLUMN_GENE_NAME, "chem_class", C.COLUMN_METABOLITE_ID_LOWER],
        how="left"
    )

    print("Saving features file (final): "+FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_CLASS)
    features.to_parquet(FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_CLASS)

    return features

def computeChemicalNeighbourFeaturesForMetabolitesWithoutSMILES(features: pd.DataFrame):

    print("*** Pre-aggregation...")
    # pre-aggregazione unica
    agg_feats = (
        features
        .groupby([C.COLUMN_GENE_NAME, "chem_class", C.COLUMN_METABOLITE_ID_LOWER], observed=True)
        .agg({
            C.COLUMN_FEATURE_DIRECT_MIN_P: "min",
            C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P: "min",
            C.COLUMN_FEATURE_DIRECT_NUM_SIG: "sum",
            C.COLUMN_FEATURE_DIRECT_MAX_BETA: "max"
        })
        .reset_index()
    )

    rows = []
    print("*** Computing features...")
    outerCounter = 0
    results = agg_feats.groupby([C.COLUMN_GENE_NAME, "chem_class"], observed=True)
    for (gene, chem_class), sub in results:
        outerCounter += 1
        print("*** Scanning groupedBy record: "+str(outerCounter)+"/"+str(len(results)))
        # sub ha colonne: metaboliteIdLower, direct_min_p, direct_second_min_p, direct_num_sig, direct_max_beta
        if len(sub) == 1:
            # nessun vero vicinato, metti valori neutri
            chem_min_global = 1.0
            chem_second_global = 1.0
            chem_nsig_global = 0.0
            chem_maxb_global = 0.0
            chem_count_global = 0
        else:
            # valori aggregati sull'intera classe
            chem_min_global = float(sub[C.COLUMN_FEATURE_DIRECT_MIN_P].min())
            # pseudo "secondo minimo": min dei second_min_p (approssimazione)
            chem_second_global = float(sub[C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P].min())
            chem_nsig_global = float(sub[C.COLUMN_FEATURE_DIRECT_NUM_SIG].sum())
            chem_maxb_global = float(sub[C.COLUMN_FEATURE_DIRECT_MAX_BETA].max())
            chem_count_global = int(len(sub) - 1)  # numero di vicini "potenziali"

        counter = 0
        rrs = sub.iterrows()
        for _, row in rrs:
            counter += 1
            #print("*** Row: "+str(counter)+"/"+str(sub.shape[0]))
            rows.append({
                C.COLUMN_GENE_NAME: row[C.COLUMN_GENE_NAME],
                "chem_class": chem_class,
                C.COLUMN_METABOLITE_ID_LOWER: row[C.COLUMN_METABOLITE_ID_LOWER],
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P_CLASS: chem_min_global,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_SECOND_MIN_P_CLASS: chem_second_global,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG_CLASS: chem_nsig_global,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_MAX_BETA_CLASS: chem_maxb_global,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT_CLASS: chem_count_global
            })

    chem_class_feats = pd.DataFrame(rows)

    num_cols = [
        C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P_CLASS,
        C.COLUMN_FEATURE_CHEM_NEIGHBOR_SECOND_MIN_P_CLASS,
        C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG_CLASS,
        C.COLUMN_FEATURE_CHEM_NEIGHBOR_MAX_BETA_CLASS,
        C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT_CLASS
    ]
    chem_class_feats[num_cols] = chem_class_feats[num_cols].astype("float64")

    return chem_class_feats


def computeChemicalNeighbourFeaturesForMetabolitesWithSMILES(features: pd.DataFrame):
    print("*** Creating direct map...")
    direct_map = {
        (row[C.COLUMN_GENE_NAME], row[C.COLUMN_METABOLITE_ID_LOWER]): (
            float(row[C.COLUMN_FEATURE_DIRECT_MIN_P]),
            float(row[C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P]),
            float(row[C.COLUMN_FEATURE_DIRECT_NUM_SIG]),
            float(row[C.COLUMN_FEATURE_DIRECT_MAX_BETA])
        )
        for _, row in features[[
            C.COLUMN_GENE_NAME, C.COLUMN_METABOLITE_ID_LOWER,
            C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P,
            C.COLUMN_FEATURE_DIRECT_NUM_SIG, C.COLUMN_FEATURE_DIRECT_MAX_BETA
        ]].iterrows()
    }
    print("*** Dropping duplicates...")
    met_smiles = (
        features[features[C.COLUMN_HAS_SMILES]]
        .drop_duplicates(subset=[C.COLUMN_METABOLITE_ID_LOWER, C.COLUMN_SMILES])
        [[C.COLUMN_METABOLITE_ID_LOWER, C.COLUMN_SMILES]]
    )

    print("*** Computing MorganFingerprint...")
    fps = {}
    for _, row in met_smiles.iterrows():
        name = row[C.COLUMN_METABOLITE_ID_LOWER]
        mol = Chem.MolFromSmiles(row[C.COLUMN_SMILES])
        if mol is None:
            continue
        fps[name] = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)

    print("*** Computing Tanimoto similarity...")
    met_ids = list(fps.keys())
    neighbors_struct = {m: [] for m in met_ids}
    thr = 0.7

    for i, m1 in enumerate(met_ids):
        fp1 = fps[m1]
        sims = DataStructs.BulkTanimotoSimilarity(fp1, [fps[m2] for m2 in met_ids])
        for m2, s in zip(met_ids, sims):
            if m2 == m1:
                continue
            if s >= thr:
                neighbors_struct[m1].append(m2)  # se ti basta sapere quali, non il valore

    print("*** Computing features...")
    rows = []
    counter = 0
    for gene, sub in features.groupby(C.COLUMN_GENE_NAME, observed=True):
        counter +=1
        print("*** Gene: "+str(counter))
        # metaboliti di questo gene che hanno SMILES
        mets = sub.loc[sub[C.COLUMN_HAS_SMILES], C.COLUMN_METABOLITE_ID_LOWER].unique()
        if len(mets) == 0:
            continue

        for met in mets:
            neigh_mets = neighbors_struct.get(met, [])
            n_min_p = []
            n_second_min_p = []
            n_num_sig = []
            n_max_beta = []

            for n_met in neigh_mets:
                key = (gene, n_met)
                if key not in direct_map:
                    continue
                d_min, d_second, d_nsig, d_maxb = direct_map[key]
                n_min_p.append(d_min)
                n_second_min_p.append(d_second)
                n_num_sig.append(d_nsig)
                n_max_beta.append(d_maxb)

            if len(n_min_p) == 0:
                chem_min = 1.0
                chem_second = 1.0
                chem_nsig = 0.0
                chem_maxb = 0.0
                chem_count = 0
            else:
                arr = np.array(n_min_p)
                chem_min = float(arr.min())
                chem_second = float(np.sort(arr)[1]) if len(arr) > 1 else chem_min
                chem_nsig = float(np.sum(n_num_sig))
                chem_maxb = float(np.max(n_max_beta))
                chem_count = int(len(n_min_p))

            rows.append({
                C.COLUMN_GENE_NAME: gene,
                C.COLUMN_METABOLITE_ID_LOWER: met,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P_STRUCT: chem_min,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_SECOND_MIN_P_STRUCT: chem_second,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG_STRUCT: chem_nsig,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_MAX_BETA_STRUCT: chem_maxb,
                C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT_STRUCT: chem_count
            })

    chem_struct = pd.DataFrame(rows)
    return chem_struct

# def _computeChemicalNeighbourFeaturesForMetabolitesWithSMILES(features: pd.DataFrame):
#
#     # tabella unica metaboliteIdLower - SMILES
#     met_smiles = (
#         features[features[C.COLUMN_HAS_SMILES]]
#         .drop_duplicates(subset=[C.COLUMN_METABOLITE_ID_LOWER, C.COLUMN_SMILES])
#         [[C.COLUMN_METABOLITE_ID_LOWER, C.COLUMN_SMILES]]
#         .reset_index(drop=True)
#     )
#
#     print("Computing MorganFingerprint...")
#     fps = {}
#     for _, row in met_smiles.iterrows():
#         name = row[C.COLUMN_METABOLITE_ID_LOWER]
#         smiles = row[C.COLUMN_SMILES]
#         mol = Chem.MolFromSmiles(smiles)
#         if mol is None:
#             continue
#         fps[name] = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
#
#     print("Computing Tanimoto similarity...")
#     # Bulk Tanimoto similarity
#     met_ids = list(fps.keys())
#     neighbors_struct = {m: [] for m in met_ids}
#     thr = 0.7
#
#     for i, m1 in enumerate(met_ids):
#         fp1 = fps[m1]
#         sims = DataStructs.BulkTanimotoSimilarity(fp1, [fps[m2] for m2 in met_ids])
#         for m2, s in zip(met_ids, sims):
#             if m2 == m1:
#                 continue
#             if s >= thr:
#                 neighbors_struct[m1].append((m2, s))
#
#     # Calcolo feature dirette
#     # indice sulle feature dirette
#     print("Computing features...")
#     idx = features.set_index([C.COLUMN_GENE_NAME, C.COLUMN_METABOLITE_ID_LOWER])
#     print("After index...")
#     rows = []
#     for (gene, met), row in idx.iterrows():
#         if not row[C.COLUMN_HAS_SMILES]:
#             continue  # niente versione strutturale
#         #print("Scanning row: "+str(row))
#         neigh_list = neighbors_struct.get(met, [])
#         neighbor_mets = [m2 for m2, sim in neigh_list]
#
#         n_min_p = []
#         n_second_min_p = []
#         n_num_sig = []
#         n_max_beta = []
#
#         for n_met in neighbor_mets:
#             try:
#                 n_row = idx.loc[(gene, n_met)]
#             except KeyError:
#                 continue
#             n_min_p.append(float(n_row[C.COLUMN_FEATURE_DIRECT_MIN_P]))
#             n_second_min_p.append(float(n_row[C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P]))
#             n_num_sig.append(float(n_row[C.COLUMN_FEATURE_DIRECT_NUM_SIG]))
#             n_max_beta.append(float(n_row[C.COLUMN_FEATURE_DIRECT_MAX_BETA]))
#
#         if len(n_min_p) == 0:
#             chem_min = 1.0
#             chem_second = 1.0
#             chem_nsig = 0.0
#             chem_maxb = 0.0
#             chem_count = 0
#         else:
#             arr = np.array(n_min_p)
#             chem_min = float(arr.min())
#             chem_second = float(np.sort(arr)[1]) if len(arr) > 1 else chem_min
#             chem_nsig = float(np.sum(n_num_sig))
#             chem_maxb = float(np.max(n_max_beta))
#             chem_count = int(len(n_min_p))
#
#         rows.append({
#             C.COLUMN_GENE_NAME: gene,
#             C.COLUMN_METABOLITE_ID_LOWER: met,
#             C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P_STRUCT: chem_min,
#             C.COLUMN_FEATURE_CHEM_NEIGHBOR_SECOND_MIN_P_STRUCT: chem_second,
#             C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG_STRUCT: chem_nsig,
#             C.COLUMN_FEATURE_CHEM_NEIGHBOR_MAX_BETA_STRUCT: chem_maxb,
#             C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT_STRUCT: chem_count
#         })
#
#     chem_struct = pd.DataFrame(rows)
#     return chem_struct

# Step04 - (1)
def mergeMetaboAnalystInformation():

    # 1) feature per coppia gene-metabolita
    print("Reading GWAS features file...")
    features = pd.read_parquet(step03.FULL_FEATURES_FILE_PATH)

    # 2) risultati MetaboAnalyst
    meta = pd.read_csv(METABO_ANALYST_EXPORT_FILE_PATH)  # oppure sep=";" se serve
    #print(meta.columns[:10])
    print("Performing join between GWAS features dataset and SMILES information for metabolites...")
    meta_clean = meta.rename(columns={
        "Query": C.COLUMN_METABOLITE_ID_LOWER,
        "HMDB": C.COLUMN_HMDB_ID,
        C.COLUMN_SMILES: C.COLUMN_SMILES
    })

    meta_clean = meta_clean[[C.COLUMN_METABOLITE_ID_LOWER, C.COLUMN_HMDB_ID, C.COLUMN_SMILES]]
#    meta_clean[C.COLUMN_METABOLITE_ID_LOWER] = meta_clean[C.COLUMN_METABOLITE_ID_LOWER].astype(str).str.strip().str.lower()

    #features[C.COLUMN_METABOLITE_ID_LOWER] = features[C.COLUMN_METABOLITE_ID_LOWER].astype(str).str.strip().str.lower()

    features = features.merge(
        meta_clean,
        on=C.COLUMN_METABOLITE_ID_LOWER,
        how="left"
    )

    # flag per capire dove abbiamo struttura
    features.loc[:, C.COLUMN_HAS_SMILES] = features.loc[:, C.COLUMN_SMILES].notna()

    #noSmiles = features.loc[features.loc[:, C.COLUMN_SMILES] == "NA", :]
    #hasSmiles = features.loc[features.loc[:, C.COLUMN_HAS_SMILES] == True, :]
    #print(noSmiles.shape[0])
    #print(hasSmiles.shape[0])
    print(features.shape[0])
    #print(features.loc[:, C.COLUMN_SMILES].value_counts())

    features.drop(features.columns[[0, 1]], axis = 1, inplace=True)

    # Aggiungi classe chimica
    print("Assigning chemical class to records...")
    features["chem_class"] = features[C.COLUMN_METABOLITE_ID_LOWER].apply(utils.assign_chem_class)

    #filter = features.loc[features.loc[:, C.COLUMN_METABOLITE_ID_LOWER] == "(s)-a-amino-omega-caprolactam", :]
    #print(filter.head(100))

    print("Saving file: "+FULL_FEATURES_FILE_PATH_STEP4_CHEMICAL_CLASS)
    features.to_parquet(FULL_FEATURES_FILE_PATH_STEP4_CHEMICAL_CLASS)

    print(features.head(100))
    print("---Example without SMILES---")
    filter = features.loc[features.loc[:, C.COLUMN_METABOLITE_ID_LOWER] == "(s)-a-amino-omega-caprolactam", :]
    print(filter.head(20))

    return features

def combineChemicalFeatures(features: pd.DataFrame):
    print("--- Combining chemical features...")
    for base in [C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P,
                 C.COLUMN_FEATURE_CHEM_NEIGHBOR_SECOND_MIN_P,
                 C.COLUMN_FEATURE_CHEM_NEIGHBOR_NUM_SIG,
                 C.COLUMN_FEATURE_CHEM_NEIGHBOR_MAX_BETA,
                 C.COLUMN_FEATURE_CHEM_NEIGHBOR_COUNT]:
        struct_col = f"{base}_struct"
        class_col = f"{base}_class"
        out_col = base

        features[out_col] = features[struct_col]
        features[out_col] = features[out_col].fillna(features[class_col])

        # valori neutri di fallback
        if "count" in base or "num_sig" in base:
            features[out_col] = features[out_col].fillna(0.0)
        else:
            features[out_col] = features[out_col].fillna(1.0)

    drop_cols = [c for c in features.columns if c.endswith("_struct") or c.endswith("_class")]
    features_final = features.drop(columns=drop_cols)
    print("--- Saving final file...")
    features_final.to_parquet(FULL_FEATURES_FILE_PATH_STEP4_FINAL)


if __name__ == "__main__":
    start = time.time()
    utils.pandasRemoveLimitsOptions()

    features = mergeMetaboAnalystInformation()
#   print(features.loc[:, "chem_class"].value_counts())

    # print("Reading features file...")
    # features = pd.read_parquet(FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_STRUCT)
    #print(features.head(100))
    #print(features.loc[:, C.COLUMN_FEATURE_CHEM_NEIGHBOR_MIN_P_STRUCT].value_counts())

    features = computeChemicalNeighborFeaturesAndMergeWithDataSet(features)

    # print("Reading features file...")
    # features = pd.read_parquet(FULL_FEATURES_FILE_PATH_STEP4_INTERMEDIATE_CLASS)

    combineChemicalFeatures(features)

    features = pd.read_parquet(FULL_FEATURES_FILE_PATH_STEP4_FINAL)
    print(features.head(100))
    print(features.loc[:,C.COLUMN_METABOLITE_ID_LOWER].value_counts())

    end = time.time()
    elapsed = end - start
    print("Elapsed seconds: " + str(elapsed))
