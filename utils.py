import gzip
import shutil
import re
import pandas as pd
import pickle

def serialize(obj, outputFile):
    # Serialization
    with open(outputFile, "wb") as outfile:
        pickle.dump(obj, outfile)

def deserialize(inputFile):
    # Deserialization
    with open(inputFile, "rb") as infile:
        obj = pickle.load(infile)
    return obj

def pandasRemoveLimitsOptions():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.max_rows", None)

def unzipGZfile(inputFilePath: str, outputFilePath: str):
    with gzip.open(inputFilePath, "rb") as f_in, open(outputFilePath, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
        
# def assign_chem_class(name: str) -> str:
#     n = str(name).lower()
#
#     # Lipidi complessi
#     if "gpc" in n or "lysopc" in n:
#         return "glycerophosphocholine"
#     if "gpe" in n or "lysope" in n or "gpa" in n:
#         return "glycerophosphoethanolamine"
#     if "pc (" in n or "phosphatidylcholine" in n:
#         return "phosphatidylcholine"
#     if "pe (" in n or "phosphatidylethanolamine" in n:
#         return "phosphatidylethanolamine"
#     if "tg (" in n or "triacylglycerol" in n:
#         return "triacylglycerol"
#     if "dg (" in n or "diacylglycerol" in n:
#         return "diacylglycerol"
#     if "acylcarnitine" in n or ("carnitine" in n and "(" in n):
#         return "acylcarnitine"
#     if "bile acid" in n or "cholate" in n or "chenodeoxycholic" in n or "ursodeoxycholic" in n:
#         return "bile_acid"
#
#     # Peptidi / amminoacidi
#     if "fibrinopeptide" in n or "bradykinin" in n or "peptide" in n:
#         return "peptide"
#     if any(a in n for a in [
#         "alanine", "valine", "leucine", "isoleucine", "phenylalanine",
#         "tyrosine", "tryptophan", "lysine", "arginine", "histidine",
#         "glutamate", "glutamine", "aspartate", "asparagine", "glycine"
#     ]):
#         return "amino_acid_like"
#
#     # Nucleosidi / nucleotidi / NAD
#     if any(s in n for s in ["adenosine", "inosine", "guanosine", "cytidine", "uridine", "thymidine"]):
#         return "nucleoside"
#     if any(s in n for s in ["amp)", "adp)", "atp)", "gmp)", "imp)", "udp)", "utp)", "cmp)", "tmp)"]):
#         return "nucleotide"
#     if "nad" in n or "nicotinamide adenine dinucleotide" in n:
#         return "nad_family"
#
#     # Zuccheri / intermedi TCA
#     if any(s in n for s in ["glucose", "fructose", "mannose", "sorbitol", "mannitol"]):
#         return "sugar"
#     if any(s in n for s in ["lactate", "pyruvate", "citrate", "malate", "succinate", "fumarate"]):
#         return "tca_glycolysis"
#
#     # Xenobiotici / farmaci
#     if any(s in n for s in ["acetaminophen", "ibuprofen", "hydrochlorothiazide", "theophylline", "cotinine"]):
#         return "xenobiotic_drug"
#
#     # Coniugati generici
#     if "glucuronide" in n:
#         return "glucuronide"
#     if "sulfate" in n or "sulphate" in n:
#         return "sulfate"
#
#     # Feature Metabolon anonime
#     if n.startswith("x -") or n.startswith("x-"):
#         return "unknown_metabolon"
#
#     return "other"

def assign_chem_class(name: str) -> str:
    n = str(name).lower().strip()

    # Feature Metabolon sconosciute
    if n.startswith("x -") or n.startswith("x-"):
        return "unknown_metabolon"

    # ----- Lipidi complessi -----
    # LPC / GPC
    if re.search(r"\blysopc\b", n) or "1-oleoyl-gpc" in n or "1-palmitoyl-gpc" in n or "gpc (" in n:
        return "lyso_gpc"
    if "gpc" in n and "lyso" not in n:
        return "gpc"

    # LPE / GPE
    if re.search(r"\blysop?e\b", n) or "1-oleoyl-gpe" in n or "1-linoleoyl-gpe" in n or "gpe (" in n:
        return "lyso_gpe"
    if "gpe" in n and "lyso" not in n:
        return "gpe"

    # PC / PE generici
    if "phosphatidylcholine" in n or re.search(r"\bpc \(", n):
        return "pc"
    if "phosphatidylethanolamine" in n or re.search(r"\bpe \(", n):
        return "pe"

    # Tri- e diacilgliceroli
    if "triacylglycerol" in n or re.search(r"\btg \(", n):
        return "tg"
    if "diacylglycerol" in n or re.search(r"\bdg \(", n):
        return "dg"

    # Sphingolipidi
    if "sphingomyelin" in n or "sm (" in n:
        return "sphingomyelin"
    if "ceramide" in n or "cer (" in n:
        return "ceramide"
    if "sphingosine" in n or "sphinganine" in n:
        return "sphingoid_base"

    # Acilcarnitine
    if "acylcarnitine" in n or ("carnitine" in n and "(" in n):
        return "acylcarnitine"
    if n == "carnitine":
        return "carnitine"

    # Bile acids / steroli
    if any(s in n for s in [
        "cholate", "chenodeoxycholic", "ursodeoxycholic", "deoxycholic",
        "tauro-", "glycocholate", "taurocholate", "taurochenodeoxycholate"
    ]):
        return "bile_acid"
    if "cholesterol" in n or "lanosterol" in n:
        return "sterol"

    # ----- Aminoacidi e peptidi -----
    if "fibrinopeptide" in n or "bradykinin" in n or "peptide" in n:
        return "peptide"
    if any(a in n for a in [
        "alanine", "valine", "leucine", "isoleucine",
        "phenylalanine", "tyrosine", "tryptophan",
        "lysine", "arginine", "histidine",
        "glutamate", "glutamic acid", "glutamine",
        "aspartate", "aspartic acid", "asparagine",
        "glycine", "proline", "serine", "threonine", "methionine"
    ]):
        return "amino_acid_like"
    if " dipeptide" in n or re.search(r"\b-gly\b", n) or "ylglycine" in n:
        return "dipeptide"

    # ----- Nucleosidi / nucleotidi / NAD -----
    if any(s in n for s in [
        "adenosine ", "inosine ", "guanosine", "cytidine", "uridine", "thymidine"
    ]):
        return "nucleoside"
    if any(s in n for s in [
        "5'-monophosphate", "5'-diphosphate", "5'-triphosphate",
        "amp)", "adp)", "atp)", "gmp)", "imp)", "ump)", "udp)", "utp)", "cmp)", "tmp)"
    ]):
        return "nucleotide"
    if "nad" in n or "nicotinamide adenine dinucleotide" in n:
        return "nad_family"

    # ----- Zuccheri e carboidrati -----
    if any(s in n for s in [
        "glucose", "fructose", "mannose", "sorbitol", "mannitol",
        "galactose", "lactose", "maltose", "sucrose"
    ]):
        return "sugar"
    if "inositol" in n:
        return "inositol"
    if "maltotriose" in n or "oligosaccharide" in n:
        return "oligosaccharide"

    # ----- Intermedi energetici / TCA / fosfati -----
    if any(s in n for s in [
        "lactate", "pyruvate", "citrate", "malate", "succinate",
        "fumarate", "alpha-ketoglutarate", "2-oxoglutarate"
    ]):
        return "tca_glycolysis"
    if any(s in n for s in [
        "3-phosphoglycerate", "glycerol 3-phosphate",
        "phosphoenolpyruvate", "phosphate"
    ]):
        return "phospho_intermediate"

    # ----- Xenobiotici / farmaci / tossine -----
    if any(s in n for s in [
        "acetaminophen", "paracetamol", "ibuprofen", "naproxen",
        "theophylline", "caffeine", "cotinine", "nicotine",
        "hydrochlorothiazide", "saccharin", "salicyluric", "thiazide"
    ]):
        return "xenobiotic_drug"

    # ----- Coniugati (fase II) -----
    if "glucuronide" in n:
        return "glucuronide"
    if "sulfate" in n or "sulphate" in n:
        return "sulfate"

    # ----- Fenoli / indoli / microbiota -----
    if any(s in n for s in [
        "indole-", "indole ", "indoxyl", "p-cresol", "phenylacetate",
        "phenylpropionate", "hippurate", "kynurenine"
    ]):
        return "aromatic_microbiota"

    # fallback
    return "other"

# def get_original_fileName(path):
#
#     with open(path, 'rb') as f:
#
#         magic = f.read(2)
#         if magic != '\037\213':
#             raise IOError('Not a gzipped file')
#
#         #_LOGGER.debug("Tell : {} Magic => {}".format(f.tell(), magic))
#
#         method = ord(f.read(1) )
#         if method != 8:
#             raise IOError('Unknown compression method')
#
#         #_LOGGER.debug("Tell : {} Method => {}".format(f.tell(), magic))
#
#         binaryFlag = ord(f.read(1))
#
#         fileMoficationTime = f.read(4)
#
#         #_LOGGER.debug("Tell : {} fileMoficationTime => {}".format(f.tell(), fileMoficationTime))
#
#         extraFlags = ord(f.read(1))
#
#         #_LOGGER.debug("Tell : {} extraFlags => {}".format(f.tell(), extraFlags))
#
#         osType = ord(f.read(1))
#
#         #_LOGGER.debug("Tell : {} osType => {}".format(f.tell(), osType))
#
#         if binaryFlag & gzip.FEXTRA:
#             # Read & discard the extra field, if present
#             xlen = ord(f.read(1))
#             xlen = xlen + 256*ord(f.read(1))
#             f.read(xlen)
#
#         original_filename = ''
#         if binaryFlag & gzip.FNAME:
#             while True:
#                 s = f.read(1)
#                 # print(ord(s) == 0)
#                 original_filename = original_filename + s.rstrip('\x00')
#                 if (not s) or (s=='\000') or (s == '\x00') or (s == b'\0') or (original_filename[:-1]=="\0"):
#                     break
#
#         return original_filename
#
# import struct
# from gzip import FEXTRA, FNAME
#
# def read_gzip_info(gzipfile):
#     #gf = gzipfile.fileobj
#     gf = open(gzipfile, "rb")
#     pos = gf.tell()
#
#     # Read archive size
#     gf.seek(-4, 2)
#     size = struct.unpack('<I', gf.read())[0]
#
#     gf.seek(0)
#     magic = gf.read(2)
#     # if magic != '\037\213':
#     #     raise IOError('Not a gzipped file')
#
#     method, flag, mtime = struct.unpack("<BBIxx", gf.read(8))
#
#     if not flag & FNAME:
#         # Not stored in the header, use the filename sans .gz
#         gf.seek(pos)
#         fname = gzipfile.name
#         if fname.endswith('.gz'):
#             fname = fname[:-3]
#         return fname, size
#
#     if flag & FEXTRA:
#         # Read & discard the extra field, if present
#         gf.read(struct.unpack("<H", gf.read(2)))
#
#     # Read a null-terminated string containing the filename
#     fname = []
#     while True:
#         s = gf.read(1)
#         if not s or s=='\000':
#             break
#         fname.append(s)
#
#     gf.seek(pos)
#     return ''.join(fname)
#

