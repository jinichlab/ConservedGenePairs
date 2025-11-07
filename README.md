# ConservedGenePairs

**ConservedGenePairs** is a bioinformatics pipeline for identifying and analyzing **conserved gene pairs** across multiple organisms.  
It integrates genomic FASTA files, p-value–based gene pair data, and protein language model embeddings to quantify and visualize gene-pair conservation patterns.

---

## 🧠 Overview

This project builds an automated framework to:
1. Parse gene-pair results from statistical analyses (p-values, FDR correction).
2. Link locus tags to corresponding protein sequences from organism-specific FASTA files.
3. Generate protein language model (PLM) embeddings using Meta’s **ESM-2** model.
4. Save and visualize results for downstream evolutionary or functional analysis.

---

## 📁 Repository structure

1. GLS Pipeline (gls_pipeline.py): 
2. Sequence Fetching (fasta_fetching.py):
3. Embeddings (plm.py):
4. Gene Pair Matching/Ranking (pair_search_knn_pairwise.py):
