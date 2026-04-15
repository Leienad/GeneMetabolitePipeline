import numpy as np
import pandas as pd
import os
import constants as C
import utils
#from pathlib import Path

SNP_MAPPED_DIRECTORY_PATH = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "snp_mapped\\"
FEATURES_GWAS_DIRECTORY_PATH = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "features_gwas\\"
FULL_FEATURES_FILE_PATH = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gene_met_gwas_features.parquet"
FULL_FEATURES_FILE_PATH_CSV = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gene_met_gwas_features.csv"

def gwas_feature_agg(group: pd.DataFrame) -> pd.Series:
    ps = group["P"].values
    betas = group["BETA"].values

    if len(ps) == 0:
        min_p = 1.0
        second_min_p = 1.0
        num_sig = 0
        max_beta_abs = 0.0
        n = 0
    else:
        ps_sorted = np.sort(ps.astype(float))
        min_p = float(ps_sorted[0])
        second_min_p = float(ps_sorted[1]) if len(ps_sorted) > 1 else 1.0
        num_sig = int((ps_sorted < 5e-8).sum())
        max_beta_abs = float(np.abs(betas.astype(float)).max())
        n = int(len(ps_sorted))

    return pd.Series({
        C.COLUMN_FEATURE_DIRECT_MIN_P: min_p,
        C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P: second_min_p,
        C.COLUMN_FEATURE_DIRECT_NUM_SIG: num_sig,
        C.COLUMN_FEATURE_DIRECT_MAX_BETA: max_beta_abs,
        C.COLUMN_FEATURE_N_SNPS_GENE_MET: n
    })

# feats_dir = Path("data/gene_met_features_per_met")
# feats_dir.mkdir(parents=True, exist_ok=True)

def produceGwasFeaturesFiles():
    files = os.listdir(SNP_MAPPED_DIRECTORY_PATH)
    counter = 0
    for file in files:
        if file.startswith("C"):
            counter += 1
            id = file[0:file.index("_")]

            outputFileName = id + "_features.parquet"
            outputFileNameCSV = id + "_features.csv"
            outputFilePath = FEATURES_GWAS_DIRECTORY_PATH + outputFileName
            outputFilePathCSV = FEATURES_GWAS_DIRECTORY_PATH + outputFileNameCSV

            if not os.path.exists(outputFilePath):

                print("["+str(counter)+"/"+str(len(files))+"] Reading file: "+file+" for computing GWAS features...")
                df = pd.read_parquet(SNP_MAPPED_DIRECTORY_PATH + file)
                feats = (
                    df.groupby([C.COLUMN_GENE_NAME, C.COLUMN_GENE_ID, C.COLUMN_METABOLITE_ID], observed=True)
                      .apply(gwas_feature_agg)
                      .reset_index()
                )

                print("["+str(counter)+"/"+str(len(files))+"] Saving file: "+outputFileName)

                num_cols = [C.COLUMN_FEATURE_DIRECT_MIN_P, C.COLUMN_FEATURE_DIRECT_SECOND_MIN_P,
                            C.COLUMN_FEATURE_DIRECT_NUM_SIG, C.COLUMN_FEATURE_DIRECT_MAX_BETA, C.COLUMN_FEATURE_N_SNPS_GENE_MET]
                feats[num_cols] = feats[num_cols].astype("float64")

                feats.to_parquet(outputFilePath)
                feats.to_csv(outputFilePathCSV)

            else:
                print("[" + str(counter) + "/" + str(len(files)) + "] GWAS features file: " + outputFileName + " already produced.")

def createFullFeaturesFile():
    all_feats = []

    files = os.listdir(FEATURES_GWAS_DIRECTORY_PATH)
    counter = 0
    for file in files:
        counter += 1
        #id = file[0:file.index("_")]
        print("[" + str(counter) + "/" + str(len(files)) + "] Reading file: " + file + " for creating the full features file...")

        all_feats.append(pd.read_parquet(FEATURES_GWAS_DIRECTORY_PATH + file))

    gene_met_features = pd.concat(all_feats, ignore_index=True)
    gene_met_features.to_parquet(FULL_FEATURES_FILE_PATH, compression="snappy")


def manageFullFeaturesFile():
    print("Loading file...")
    df = pd.read_csv(FULL_FEATURES_FILE_PATH_CSV)
    #df = pd.read_parquet(FULL_FEATURES_FILE_PATH)
    #print("Writing CSV...")
    #df.to_csv(FULL_FEATURES_FILE_PATH_CSV)

    print(df.head(100))

    df.to_parquet(FULL_FEATURES_FILE_PATH)

    #df.loc[:, C.COLUMN_METABOLITE_ID] = df.loc[:, C.COLUMN_METABOLITE_ID].str.replace(" levels", "")
    #df.drop(columns=[C.COLUMN_METABOLITE_ID])

    #print(df.loc[:, C.COLUMN_METABOLITE_ID_LOWER].value_counts(dropna=False))

    # series = df.loc[:, C.COLUMN_METABOLITE_ID].str.lower()
    # print("Adding new column...")
    # df.loc[:, C.COLUMN_METABOLITE_ID_LOWER] = series
    # print("Writing CSV...")
    # df.to_csv(FULL_FEATURES_FILE_PATH_CSV)

if __name__ == "__main__":
    utils.pandasRemoveLimitsOptions()

    produceGwasFeaturesFiles()
    createFullFeaturesFile()
    #manageFullFeaturesFile()

