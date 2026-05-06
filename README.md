# MKDH: Multi-Teacher Knowledge Distillation with Hypergraph Neural Networks for Recommender Systems

This repository contains the official implementation of the paper:

> **A Multi-Teacher Knowledge Distillation Framework with Hypergraph Neural Networks and Language Models for Mitigating Sparsity in Recommender Systems**
> *Mahnaz Moradi, Seyed Amir Sheikh Ahmadi, Mahdi Jalili, Parham Moradi*
> Submitted to *Information Sciences* (Elsevier)

---

## 📌 Overview

**MKDH** addresses three structural limitations of existing graph- and hypergraph-based recommenders:
1. **Single-teacher bottleneck** in current KD-for-recommendation pipelines.
2. **Modality interference** when heterogeneous auxiliary signals are fused inside a single encoder.
3. **Loss of higher-order modelling capacity** when distilling into structurally weaker students (e.g., MLPs).

The framework consists of three components:
- **User-based teacher** — fuses trust-network structure with BERT-encoded review semantics.
- **Item-based teacher** — operates over a meta-path-derived item co-interaction graph and item reviews.
- **Lightweight HGNN-based student** — trained jointly with both teachers through a contrastive distillation objective.

Only the lightweight HGNN student runs at inference, preserving serving-time efficiency comparable to standard graph-based recommenders.

---

## 🏗️ Framework Architecture

```
                ┌──────────────────────────────────────────────────────┐
                │                    INPUT DATA                         │
                │  User–Item Interactions │ Trust Network │ Review Text │
                └──────────────────────────────────────────────────────┘
                                          │
              ┌───────────────────────────┼───────────────────────────┐
              │                           │                           │
              ▼                           ▼                           ▼
    ┌─────────────────┐         ┌─────────────────┐         ┌─────────────────┐
    │  USER TEACHER   │         │  ITEM TEACHER   │         │  STUDENT MODEL  │
    │  (User-based)   │         │  (Item-based)   │         │     (HGNN)      │
    │                 │         │                 │         │                 │
    │ Trust Graph +   │         │ Item Co-graph + │         │   Hypergraph    │
    │ User Reviews    │         │ Item Reviews    │         │ Neural Network  │
    │      (GCN)      │         │      (GCN)      │         │                 │
    │      + BERT     │         │      + BERT     │         │                 │
    └────────┬────────┘         └────────┬────────┘         └────────┬────────┘
             │                           │                           │
             │   Contrastive Alignment   │                           │
             └───────────┬───────────────┘                           │
                         │                                           │
                         │      Contrastive Knowledge Distillation   │
                         └────────────────────┬──────────────────────┘
                                              │
                                              ▼
                         ┌──────────────────────────────────────┐
                         │  Joint Optimization (BPR + InfoNCE)  │
                         └──────────────────────────────────────┘
                                              │
                                              ▼
                                    Top-K Recommendation
```

---

## 📁 Repository Structure

```
MKDH/
├── main.py        # Entry point: training and evaluation pipeline
├── model.py       # MKDH framework: teachers, student, and contrastive distillation
├── parser.py      # Command-line argument parser and hyperparameter configuration
├── utils.py       # Data loading, preprocessing, evaluation metrics (HR@K, NDCG@K)
├── README.md      # This file
├── LICENSE        # MIT License
└── .gitignore
```

---

## ⚙️ Requirements

- **Python** ≥ 3.8
- **PyTorch** ≥ 1.10
- **Transformers** (HuggingFace) ≥ 4.20
- **NumPy** ≥ 1.20
- **SciPy** ≥ 1.7
- **scikit-learn** ≥ 1.0
- **pandas** ≥ 1.3
- **tqdm**

Install all dependencies:

```bash
pip install torch transformers numpy scipy scikit-learn pandas tqdm
```

---

## 📊 Datasets

The framework is evaluated on three public benchmarks:

| Dataset | Users | Items | Interactions | Density | Trust Links | Reviews |
|---------|-------|-------|--------------|---------|-------------|---------|
| **Ciao** | ~7K | ~106K | ~284K | 0.0379% | ✓ | ✓ |
| **Epinions** | ~22K | ~296K | ~922K | 0.0143% | ✓ | ✓ |
| **Yelp** | ~31K | ~38K | ~1.5M | 0.1278% | ✓ | ✓ |

Datasets are obtained from their original sources:
- **Ciao** and **Epinions**: [https://www.cse.msu.edu/~tangjili/datasetcode/truststudy.htm](https://www.cse.msu.edu/~tangjili/datasetcode/truststudy.htm)
- **Yelp**: [https://www.yelp.com/dataset](https://www.yelp.com/dataset)

Place preprocessed datasets in a `data/` directory:

```
data/
├── ciao/
│   ├── interactions.txt
│   ├── trust.txt
│   └── reviews.txt
├── epinions/
└── yelp/
```

---

## 🚀 Quick Start

### Training MKDH on Ciao

```bash
python main.py --dataset ciao --epochs 200 --batch_size 1024 --lr 1e-4 --dim 32 --layers 2 --tau 0.2 --lambda 0.9
```

### Training MKDH on Epinions

```bash
python main.py --dataset epinions --epochs 200 --batch_size 1024 --lr 1e-4 --dim 32 --layers 2 --tau 0.2 --lambda 0.9
```

### Training MKDH on Yelp

```bash
python main.py --dataset yelp --epochs 200 --batch_size 2048 --lr 1e-4 --dim 32 --layers 2 --tau 0.2 --lambda 0.9
```

### Run with Default Settings

```bash
python main.py --dataset ciao
```

---

## 🔧 Hyperparameter Configuration

The default hyperparameters used to reproduce the results in the paper:

| Hyperparameter | Value | Description |
|----------------|-------|-------------|
| Embedding dimension `d` | 32 | Size of user/item embeddings |
| Number of HGNN layers `L` | 2 | Optimal value for all datasets |
| Learning rate | 1e-4 | Adam optimizer |
| Weight decay | 1e-4 | L2 regularization |
| Batch size | 1024 (Ciao/Epinions), 2048 (Yelp) | Mini-batch training |
| Contrastive temperature `τ` | 0.2 | InfoNCE temperature |
| Loss-balance coefficient `λ` | 0.9 | Weight of contrastive loss |
| BERT variant | `bert-base-uncased` | HuggingFace pre-trained model |
| Max sequence length | 256 | BERT input length for reviews |
| Negative sampling | In-batch | Negatives drawn within mini-batch |
| Optimizer | Adam (β₁=0.9, β₂=0.999) | Default Adam settings |
| Early stopping | Patience 10 on val HR@10 | Prevents overfitting |

---

## 📈 Evaluation Metrics

The framework reports two standard top-K recommendation metrics:

### Hit Rate (HR@K)
$$\text{HR@K} = \frac{1}{|U|}\sum_{u \in U} \mathbb{1}\bigl[\text{rank}_u \leq K\bigr]$$

### Normalized Discounted Cumulative Gain (NDCG@K)
$$\text{NDCG@K} = \frac{1}{|U|}\sum_{u \in U} \frac{1}{\log_2(\text{rank}_u + 1)} \cdot \mathbb{1}\bigl[\text{rank}_u \leq K\bigr]$$

We report HR@10 and NDCG@10 under the leave-one-out + 100 sampled negatives evaluation protocol, consistent with NCF, HGCL, and HHGSA.

---

## 🏆 Reproducing Paper Results

| Dataset | HR@10 | NDCG@10 | Improvement over HHGSA |
|---------|-------|---------|------------------------|
| **Ciao** | 0.5234 | 0.3567 | +1.84% HR@10 / +4.48% NDCG@10 |
| **Epinions** | 0.4892 | 0.3211 | +2.41% HR@10 / +1.35% NDCG@10 |
| **Yelp** | 0.6448 | 0.4789 | +2.79% HR@10 / +2.43% NDCG@10 |

Statistical significance: paired t-tests, all p < 0.05 (several p < 0.01).

---

## 🖥️ Hardware

All experiments were conducted on:
- **GPU**: NVIDIA Tesla V100 (32 GB)
- **RAM**: 256 GB system memory
- **OS**: Ubuntu 20.04 LTS

End-to-end training time (after one-time BERT precomputation):
- Ciao: ~40 minutes
- Epinions: ~75 minutes
- Yelp: ~3 hours

BERT precomputation overhead: ~10 min (Ciao), ~15 min (Epinions), ~90 min (Yelp).

---

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{moradi2026mkdh,
  title   = {A Multi-Teacher Knowledge Distillation Framework with Hypergraph Neural Networks and Language Models for Mitigating Sparsity in Recommender Systems},
  author  = {Moradi, Mahnaz and Sheikh Ahmadi, Seyed Amir and Jalili, Mahdi and Moradi, Parham},
  journal = {Information Sciences},
  year    = {2026},
  publisher = {Elsevier}
}
```

---

## 📧 Contact

For questions or issues, please contact:

- **Mahnaz Moradi** — m.morady@uok.ac.ir (University of Kurdistan, Iran)
- **Parham Moradi** (corresponding author) — parham.moradi@vu.edu.au (Victoria University, Australia)

Or open an issue on this repository.

---

## 📜 License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

We thank the authors of the following works whose code and datasets enabled this research:
- **HGCL** (Chen et al., 2023) — Heterogeneous graph contrastive learning
- **HHGSA** (Khan et al., 2025) — Heterogeneous hypergraph with social attention
- **MHCN** (Yu et al., 2021) — Multi-channel hypergraph convolutional network
- **KRD** (Wu et al., 2023) — Knowledge distillation with reliability
- **HuggingFace Transformers** for the pre-trained BERT model

---

⭐ If you find this project useful, please consider giving it a star!
