import pandas as pd
from pathlib import Path
from Bio import SeqIO
import re

# Define paths
gls_dir = Path("p_value_fdr")
fasta_dir = Path("org_fasta_files")
output_dir = Path("sequence_augmented")
output_dir.mkdir(exist_ok=True)

# Build FASTA file map
fasta_map = {}
for fasta_file in fasta_dir.glob("*.faa"):
    key = re.sub(r"[^a-z0-9]", "", fasta_file.stem.lower())  # normalize name
    fasta_map[key] = fasta_file

print(f"🧬 Found {len(fasta_map)} FASTA files")

# Go through each GLS CSV
for gls_file in gls_dir.glob("fit_organism_*_p_values_fdr_corrected.csv"):
    print(f"\n📄 Processing: {gls_file.name}")

    # Extract organism key
    org_match = re.search(r"fit_organism_(.*?)_p_values_fdr_corrected\.csv", gls_file.name, re.IGNORECASE)
    if not org_match:
        print("❌ Could not extract organism name from:", gls_file.name)
        continue

    org_key = "organism" + re.sub(r"[^a-z0-9]", "", org_match.group(1).lower())
    fasta_file = fasta_map.get(org_key)
    if not fasta_file:
        print(f"[!] No FASTA found for key: {org_key}")
        continue

    print(f"✅ Using FASTA file: {fasta_file.name}")

    # Load protein sequences
    try:
        seq_dict = SeqIO.to_dict(SeqIO.parse(fasta_file, "fasta"))
    except Exception as e:
        print(f"❌ Failed to parse FASTA: {e}")
        continue

    fasta_ids = list(seq_dict.keys())
    print(f"📥 Loaded {len(fasta_ids)} protein sequences")

    # Preview FASTA headers
    print("🔎 Sample FASTA headers:")
    for fid in fasta_ids[:5]:
        print("   •", fid)

    # Function to match locus to sequence
    def get_seq(locus_tag):
        locus_tag = str(locus_tag).strip()
        locus_tag_lower = locus_tag.lower()

        # 1. Exact match
        if locus_tag in seq_dict:
            return str(seq_dict[locus_tag].seq)

        # 2. Match suffix after colon
        for header in seq_dict:
            header_clean = header.strip()
            if ":" in header_clean and header_clean.split(":")[-1].strip() == locus_tag:
                return str(seq_dict[header].seq)

        # 3. Fuzzy substring match (case-insensitive)
        for header in seq_dict:
            if locus_tag_lower in header.lower():
                return str(seq_dict[header].seq)

        return None

    # Load gene pair CSV
    try:
        df = pd.read_csv(gls_file)
    except Exception as e:
        print(f"❌ Failed to load CSV: {e}")
        continue

    if not {"locus1", "locus2"}.issubset(df.columns):
        print("❌ Missing required columns in CSV")
        continue

    # ✅ NEW FUNCTIONALITY: Limit large CSVs
    original_len = len(df)
    if original_len > 10_000:
        print(f"⚠️  Truncating {gls_file.name} from {original_len} rows to 10,000 rows")
        df = df.head(10_000)

    df["locus1"] = df["locus1"].astype(str)
    df["locus2"] = df["locus2"].astype(str)

    df["seq1"] = df["locus1"].map(get_seq)
    df["seq2"] = df["locus2"].map(get_seq)

    # Report missing matches
    missing1 = df["seq1"].isnull().sum()
    missing2 = df["seq2"].isnull().sum()
    print(f"❓ Missing seq1: {missing1}, seq2: {missing2}")

    # Save result
    out_path = output_dir / gls_file.name
    df.to_csv(out_path, index=False)
    print(f"✅ Saved to {out_path}")
