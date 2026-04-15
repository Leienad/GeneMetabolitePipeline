import pandas as pd
import os
import shutil
import utils
import constants as C
from typing import *

BASE_WORKING_DIRECTORY_CIBCB2026_D = "D:\\Temp\\CIBCB 2026\\"
PHENOTYPE_DIRECTORY = BASE_WORKING_DIRECTORY_CIBCB2026_D + "phenotype_summary_statistics\\"
PHENOTYPE_CODES_NAMES_FILE_NAME = "phenotype_codes_names.txt"
PHENOTYPE_DIRECTORY_MOD = BASE_WORKING_DIRECTORY_CIBCB2026_D + "phenotype_summary_statistics_mod\\"


GWAS_DIRECTORY = C.BASE_WORKING_DIRECTORY_CIBCB2026_C + "gwas_summary_statistics\\"
GWAS_DIRECTORY_MOD = BASE_WORKING_DIRECTORY_CIBCB2026_D + "gwas_summary_statistics_mod\\"
GWAS_FILE_SUFFIX = "_buildGRCh38.tsv.gz"
GWAS_YAML_FILE_SUFFIX = "-meta.yaml"

def getPhenotypeCodesNamesMap(phenotypeCodesNamesFilePath: str) -> Dict[str, str]:
    f = open(phenotypeCodesNamesFilePath, "r")
    lines = f.readlines()
    mappa = dict()
    for line in lines:
        id = line[0:line.index("|")]
        metaboliteId = line[line.index("|")+1:]
        mappa[id] = metaboliteId.strip().replace("\n","")
    return mappa


def normalize_clsa_sumstats(in_path, out_path, metabolite_id):
    df = pd.read_csv(in_path, sep="\t")

    rename_map = {
        "chromosome": "CHR",
        "base_pair_location": "BP",
        "effect_allele": "A1",
        "other_allele": "A2",
        "effect_allele_frequency": "FRQ",
        "beta": "BETA",
        "standard_error": "SE",
        "p_value": "P",
        "variant_id": "SNP"
    }
    df = df.rename(columns=rename_map)

    # aggiungi id del metabolita/fenotipo
    df[C.COLUMN_METABOLITE_ID] = metabolite_id

    # ordina e seleziona solo le colonne che ci servono
    cols = ["SNP", "CHR", "BP", "A1", "A2", "BETA", "SE", "P", "FRQ", C.COLUMN_METABOLITE_ID]
    df = df[cols]
    #df.to_csv(out_path, sep="\t", index=False)
    df.to_parquet(out_path, compression="snappy")

def normalize_metsim_sumstats(in_path, out_path, metabolite_id):
    df = pd.read_csv(in_path, sep="\t", dtype = {"chrom": str})
    # Rinomina colonne
    rename_map = {
        "chrom": "CHR",
        "pos": "BP",
        "ref": "A2",
        "alt": "A1",
        "rsids": "SNP",
        "beta": "BETA",
        "sebeta": "SE",
        "pval": "P",
        "maf": "FRQ"
    }
    df = df.rename(columns = rename_map)

    # Aggiungi id del metabolita (fenotipo)
    df[C.COLUMN_METABOLITE_ID] = metabolite_id

    # Ordine colonne standard
    cols = ["SNP", "CHR", "BP", "A1", "A2", "BETA", "SE", "P", "FRQ", C.COLUMN_METABOLITE_ID]
    df = df[cols]
    #df.to_csv(out_path, sep="\t", index=False)
    df.to_parquet(out_path, compression="snappy")

def normalize_metsim_sumstats_for_all_files():
    files = os.listdir(PHENOTYPE_DIRECTORY)
    counter = 0
    for file in files:
        counter += 1
        id = file[0:file.index(".")]
        inputFilePath = PHENOTYPE_DIRECTORY + id + ".tsv"
        outputFilePath = PHENOTYPE_DIRECTORY_MOD + id + ".parquet"
        metaboliteId = mappa.get(id)
        if not os.path.exists(outputFilePath):
            print("[" + str(counter) + "/" + str(len(files)) + "] Producing file " + id + " for metabolite: " + metaboliteId)
            normalize_metsim_sumstats(inputFilePath, outputFilePath, metaboliteId)
            #print("[" + str(counter) + "/" + str(len(files)) + "] REMOVING source file for metabolite: " + metaboliteId)
            os.remove(inputFilePath)
        else:
            print("[" + str(counter) + "/" + str(len(files)) + "] File for metabolite: " + metaboliteId + " already produced.")

def normalize_clsa_sumstats_for_all_files():
    files = os.listdir(GWAS_DIRECTORY)
    counter = 0
    for directory in files:

        tsvGzFile = GWAS_DIRECTORY + directory + "\\" + directory + GWAS_FILE_SUFFIX
        yamlFile = GWAS_DIRECTORY + directory + "\\" + directory + GWAS_FILE_SUFFIX + GWAS_YAML_FILE_SUFFIX
        unzippedFile = GWAS_DIRECTORY + directory + "\\" + directory + ".tsv"
        outputFilePath = GWAS_DIRECTORY_MOD + directory + ".parquet"

        counter += 1

        if not os.path.exists(outputFilePath):

            metaboliteId = readMetaboliteFromYamlFile(yamlFile)
            print("[" + str(counter) + "/" + str(len(files)) + "] Metabolite: " + metaboliteId)

            print("[" + str(counter) + "/" + str(len(files)) + "] Unzipping file: " + tsvGzFile)
            utils.unzipGZfile(tsvGzFile, unzippedFile)

            #id = file[0:file.index(".")]

            # inputFilePath = GWAS_DIRECTORY + directory + ".tsv"

            #metaboliteId = mappa.get(id)

            print("[" + str(counter) + "/" + str(len(files)) + "] Producing file for metabolite: " + metaboliteId)
            normalize_clsa_sumstats(unzippedFile, outputFilePath, metaboliteId)
            os.remove(unzippedFile)
        else:
            print("[" + str(counter) + "/" + str(len(files)) + "] File for " + directory + " already produced.")


def organizaCLSAfiles():
    files = os.listdir(GWAS_DIRECTORY)
    counter = 0
    for file in files:
        if file.startswith("GCST") and file.endswith(("tsv.gz")):
            prefix = file[0:file.index("_")]
            # prefix2 = file[0:12]
            # suffix = file[file.index("_"):]
            counter += 1
            print("[" + str(counter) + "/" + str(len(files)) + "] Moving file: " + file)
            shutil.move(GWAS_DIRECTORY + file, GWAS_DIRECTORY + prefix + "\\" + file)

def readMetaboliteFromYamlFile(yamlFilePath: str):
    f = open(yamlFilePath, "r")
    lines = f.readlines()
    metabolite = ""
    for i in range(0, len(lines), 1):
        line = lines[i]
        if "trait_description:" in line:
            subsequentLine = lines[i+1]
            metabolite = subsequentLine[subsequentLine.index("- ")+2:subsequentLine.rindex("\n")].strip()
    return metabolite


def fixParquetFiles():
    files = os.listdir(PHENOTYPE_DIRECTORY_MOD)
    counter = 0
    for file in files:
        counter += 1
        print("["+str(counter)+"] Processing file...")
        #if counter == 0:
        df = pd.read_parquet(PHENOTYPE_DIRECTORY_MOD+file)
        #print(df)
        df.loc[:, C.COLUMN_METABOLITE_ID] = df.loc[:, C.COLUMN_METABOLITE_ID].str.replace("\n", "")
        df.to_parquet(PHENOTYPE_DIRECTORY_MOD+file, compression="snappy")
        #print(df)
        #break


if __name__ == "__main__":

    mappa = getPhenotypeCodesNamesMap(BASE_WORKING_DIRECTORY_CIBCB2026_D + PHENOTYPE_CODES_NAMES_FILE_NAME)

    # id = "C35"
    # inputFilePath = PHENOTYPE_DIRECTORY + id + ".tsv"
    # metaboliteId = mappa.get(id)
    # print("Metabolite id: " + metaboliteId)
    # outputFilePath = PHENOTYPE_DIRECTORY_MOD + id + ".parquet"
    #
    # #normalize_metsim_sumstats(inputFilePath, outputFilePath, metaboliteId)
    # pd.set_option("display.max_columns", None)
    # pd.set_option("display.width", None)
    # pd.set_option("display.max_colwidth", None)
    # df = pd.read_parquet(outputFilePath)
    # print(df.head(10))

    #organizaCLSAfiles()

    # inputfilepath = GWAS_DIRECTORY + "GCST90199625\\GCST90199625_buildGRCh38.tsv.gz"
    # outputfilepath = GWAS_DIRECTORY + "GCST90199625\\GCST90199625_buildGRCh38.tsv"
    # metabolite = readMetaboliteFromYamlFile(GWAS_DIRECTORY + "GCST90199625\\GCST90199625_buildGRCh38.tsv.gz-meta.yaml")
    # print(metabolite)
    # print(filepath)
    # filename =
    # print(filename)

    # pd.set_option("display.max_columns", None)
    # pd.set_option("display.width", None)
    # pd.set_option("display.max_colwidth", None)


    #fixParquetFiles()
    normalize_metsim_sumstats_for_all_files()
    normalize_clsa_sumstats_for_all_files()







