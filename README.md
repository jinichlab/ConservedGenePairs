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
   - Input: Fitness Values from Fitness browser
   - Output: P-value CSV, GLS Coefficent CSV, Top GLS Pairs
   - Applies a Generalized Least Squares function to the input which are the per gene fitness values of the 57 organisms
   to see how signficant a gene is in the organism (compared to all other genes) measured via FDR corrected p-value
3. Sequence Fetching (fasta_fetching.py):
   - Input: Folder of P-value CSV, Folder of Organism Fasta Files
   - Output: Folder matching the genes in the p-value CSVs with their sequences
   - Simply matches genes seen in the p-value CSV with their own sequences for later embedding
5. Embeddings (plm.py):
   - Input: Folder of P-value, Folder from Sequence Fetching
   - Output: Folder of Embeddings for each gene in P-value
   - Uses **ESM-2** to embed the sequences of the most significant gene pairs (seperately) for later pair-pair comparisons
7. Gene Pair Matching/Ranking (pair_search_knn_pairwise.py):
   - Input: PLM Embeddings
   - Output: CSV of Top n pairs of pairs per organism
   - Uses FAISS to quickly index and compare pairs with other pairs from other organisms to find the top n similar pairs per organism
     which will be used to test novel PPI
---

## 📊 Data

Fitness Browser: https://fit.genomics.lbl.gov/cgi-bin/myFrontPage.cgi
