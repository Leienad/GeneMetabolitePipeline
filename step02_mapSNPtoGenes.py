import step01_phenotypesMETSIMCLSA as step1_2
import pandas as pd
import pyranges as pr
import os
from typing import List
import constants as C
import utils

HUMAN_GENCODE_FILENAME = "Homo_sapiens.GRCh37.75.gtf"
HUMAN_GENCODE_FILEPATH = step1_2.BASE_WORKING_DIRECTORY_CIBCB2026_D + HUMAN_GENCODE_FILENAME

HUMAN_GENCODE_OUTPUT_FILENAME = "gene_windows_grch37"
HUMAN_GENCODE_OUTPUT_FILEPATH_PARQUET = step1_2.BASE_WORKING_DIRECTORY_CIBCB2026_D + HUMAN_GENCODE_OUTPUT_FILENAME + ".parquet"
HUMAN_GENCODE_OUTPUT_FILEPATH_CSV = step1_2.BASE_WORKING_DIRECTORY_CIBCB2026_D + HUMAN_GENCODE_OUTPUT_FILENAME + ".csv"

WINDOW = 15000

def produceHumanGenCode():
    gtf = pd.read_csv(
        HUMAN_GENCODE_FILEPATH,
        sep="\t", comment="#", header=None,
        names=["chr", "source", "feature", "start", "end",
               "score", "strand", "frame", "attrs"]
    )

    # tieni solo i geni
    genes = gtf.loc[gtf.loc[:, "feature"] == "gene", :]
    print("Prefiltered size: " + str(genes.shape[0]))
    genes = genes.astype({"chr":str})
    valueCount = genes.loc[:, "chr"].value_counts()
    #print(valueCount)

    # prendi solo le righe in cui la colonna chr ha un cromosoma valido
    filter = genes.loc[:, "chr"].isin([str(i) for i in range(1, 23)] + ["X", "Y", "MT"])
    genes = genes.loc[filter, :]
    valueCount = genes.loc[:, "chr"].value_counts()
    #print(valueCount)
    print("Filtered size: "+str(genes.shape[0]))
    genes.to_csv(step1_2.BASE_WORKING_DIRECTORY_CIBCB2026_D + "genes_test.csv")

    # estrai gene_name e gene_id
    genes[C.COLUMN_GENE_NAME] = genes["attrs"].str.extract('gene_name "([^"]+)"')[0]
    genes[C.COLUMN_GENE_ID] = genes["attrs"].str.extract('gene_id "([^"]+)"')[0]

    # finestra ±15 kb (puoi usare 50 kb se vuoi essere più largo)
    w = 15000
    genes["start_win"] = genes["start"] - w
    genes["end_win"] = genes["end"] + w

    gene_windows = genes.loc[:, ["chr", "start_win", "end_win", C.COLUMN_GENE_NAME, C.COLUMN_GENE_ID]]
    print("Final size: " + str(gene_windows.shape[0]))
    gene_windows.to_csv(HUMAN_GENCODE_OUTPUT_FILEPATH_CSV)
    gene_windows.to_parquet(HUMAN_GENCODE_OUTPUT_FILEPATH_PARQUET, compression = "snappy")


def map_snps_to_genes_for_single_file(parquetFilePath: str, geneDataFrame: pd.DataFrame) -> pd.DataFrame:
    singleFileDataFrame = pd.read_parquet(parquetFilePath)

    # assicura che i cromosomi siano stringhe comparabili
    singleFileDataFrame["CHR"] = singleFileDataFrame["CHR"].astype(str)
    geneDataFrame["chr"] = geneDataFrame["chr"].astype(str)

    out_parts = []
    for chr_ in sorted(singleFileDataFrame["CHR"].unique()):
        df_chr = singleFileDataFrame[singleFileDataFrame["CHR"] == chr_].copy()
        gw_chr = geneDataFrame[geneDataFrame["chr"] == chr_].copy()
        if gw_chr.empty:
            continue

        # join per cromosoma, poi filtro per finestra
        merged = df_chr.merge(
            gw_chr,
            left_on="CHR", right_on="chr",
            how="inner",
            suffixes=("", "_gene")
        )
        in_window = (merged["BP"] >= merged["start_win"]) & (merged["BP"] <= merged["end_win"])
        merged = merged.loc[in_window, [
            "SNP", "CHR", "BP", "A1", "A2", "BETA", "SE", "P", "FRQ",
            C.COLUMN_METABOLITE_ID, C.COLUMN_GENE_NAME, C.COLUMN_GENE_ID
        ]]
        out_parts.append(merged)

    result = None
    if out_parts:
        result = pd.concat(out_parts, ignore_index=True)
    else:
        result = pd.DataFrame(columns=[
            "SNP", "CHR", "BP", "A1", "A2", "BETA", "SE", "P", "FRQ",
            C.COLUMN_METABOLITE_ID, C.COLUMN_GENE_NAME, C.COLUMN_GENE_ID
        ])
    return result

def map_snps_to_genes_for_single_file_optimized_with_intervals(parquetFilePath: str, geneDataFrame: pd.DataFrame) -> pd.DataFrame:
    singleFileDataFrame = pd.read_parquet(parquetFilePath)

    # prepara PyRanges per SNP (intervalli di lunghezza 1)
    snp_df = singleFileDataFrame[["CHR", "BP", "SNP", "A1", "A2", "BETA", "SE", "P", "FRQ", C.COLUMN_METABOLITE_ID]].copy()
    snp_df = snp_df.rename(columns={"CHR": "Chromosome", "BP": "Start"})
    snp_df["End"] = snp_df["Start"] + 1
    snp_df["Chromosome"] = snp_df["Chromosome"].astype(str)
    snp_gr = pr.PyRanges(snp_df)

    # prepara PyRanges per geni (finestre già calcolate)
    gw = geneDataFrame[["chr", "start_win", "end_win", C.COLUMN_GENE_NAME, C.COLUMN_GENE_ID]].copy()
    gw = gw.rename(columns={"chr": "Chromosome", "start_win": "Start", "end_win": "End"})
    gw["Chromosome"] = gw["Chromosome"].astype(str)
    gene_gr = pr.PyRanges(gw)

    # intersezione: SNP dentro finestre geniche
    joined = snp_gr.join(gene_gr)

    # torna a DataFrame normale
    mapped = joined.as_df()

    # tieni solo le colonne che servono
    mapped = mapped[[
        "SNP", "Chromosome", "Start", "A1", "A2", "BETA", "SE", "P", "FRQ",
        C.COLUMN_METABOLITE_ID, C.COLUMN_GENE_NAME, C.COLUMN_GENE_ID
    ]].rename(columns={
        "Chromosome": "CHR",
        "Start": "BP"
    })

    return mapped

def map_snps_to_genes_for_all_files(inputDirectoryPath: str, outputDirectoryPath: str, geneFilePath: str) -> List[pd.DataFrame]:
    geneDataFrame = pd.read_parquet(geneFilePath)
    # all_mapped = []
    files = os.listdir(inputDirectoryPath)
    counter = 0
    for file in files:
        counter += 1
        id = file[0:file.index(".")]
        inputFilePath = inputDirectoryPath + id + ".parquet"
        outputFilePath = outputDirectoryPath + id + "_snp_gene_mapped.parquet"

        if not os.path.exists(outputFilePath):
            print("["+str(counter)+"/"+str(len(files))+"] Producing mapped file for: "+id)
            mappedDataFrame = map_snps_to_genes_for_single_file_optimized_with_intervals(inputFilePath, geneDataFrame)
            mappedDataFrame.to_parquet(outputFilePath, compression="snappy")
            #all_mapped.append(mappedDataFrame)
        else:
            print("["+str(counter)+"/"+str(len(files))+"] Mapped file: " + outputFilePath + " already produced.")

def produceFullMappedFile(all_mapped: List[pd.DataFrame], all_mapped_filepath):
    print("Producing total file...")
    snp_gene_all = pd.concat(all_mapped, ignore_index=True)
    snp_gene_all.to_parquet(all_mapped_filepath, compression="snappy")

def produceAllSNPGeneMappedFiles():

    outputDirectoryMapped = step1_2.BASE_WORKING_DIRECTORY_CIBCB2026_C + "snp_mapped\\"
    geneFilePath = HUMAN_GENCODE_OUTPUT_FILEPATH_PARQUET

    inputDirectoryPathPhenotypes = step1_2.PHENOTYPE_DIRECTORY_MOD
    inputDirectoryPathGWAS = step1_2.GWAS_DIRECTORY_MOD

    print("Mapping METSIM files...")
    map_snps_to_genes_for_all_files(inputDirectoryPathPhenotypes, outputDirectoryMapped, geneFilePath)
    #print("METSIM files mapped: " + str(len(all_mapped_p)))

    print("Mapping CLSA files...")
    map_snps_to_genes_for_all_files(inputDirectoryPathGWAS, outputDirectoryMapped, geneFilePath)
    #print("CLSA files mapped: " + str(len(all_mapped_c)))

    # all_mapped_p.extend(all_mapped_c)
    #
    # produceFullMappedFile(all_mapped_p, outputDirectoryMapped + "fullFile.parquet")


def test():
    genesDataFrame = pd.read_parquet(HUMAN_GENCODE_OUTPUT_FILEPATH_PARQUET)
    test1 = map_snps_to_genes_for_single_file_optimized_with_intervals(step1_2.PHENOTYPE_DIRECTORY_MOD + "C999926054.parquet", genesDataFrame)
    print(test1.head(100))
    #test1.to_csv(step1_2.BASE_WORKING_DIRECTORY_PHENOTYPE + "test1.csv")
    test1.to_parquet(step1_2.BASE_WORKING_DIRECTORY_CIBCB2026_D + "test1.parquet", compression="snappy")
    # print(gtf)


if __name__ == "__main__":
    utils.pandasRemoveLimitsOptions()

    produceHumanGenCode()
    produceAllSNPGeneMappedFiles()


