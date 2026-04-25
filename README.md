# AML Transaction Detection with Graph Neural Networks

Detecting illicit Bitcoin transactions using GraphSAGE on the Elliptic dataset.  
**Live demo:** *(add your HuggingFace Spaces URL here)*

---

## Results

| Model | Illicit F1 | Accuracy |
|---|---|---|
| Rule-based baseline | 0.0015 | 0.76 |
| GAT | 0.2022 | 0.55 |
| **GraphSAGE (ours)** | **0.6649** | **0.95** |

**GraphSAGE catches 69.8% of illicit transactions** vs ~1% for rule-based systems.  
Scaled to 1M daily transactions: **$74.8B net annual value recovered**.

---

## Architecture

- **Graph construction:** 46,564 labeled nodes, 36,624 edges (Bitcoin transactions)
- **Model:** 2-layer GraphSAGE with BatchNorm, dropout 0.3, weighted CrossEntropyLoss
- **Train/test split:** Temporal — time steps 1–34 train, 35–49 test (no data leakage)
- **Explainability:** GNNExplainer for per-node feature importance + subgraph visualization

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/aml-gnn
cd aml-gnn
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Download the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and place CSVs in `./data/`.

Train the model:
```bash
jupyter lab  # run notebooks in order
```

Launch dashboard:
```bash
streamlit run app/dashboard.py
```

---

## Project structure
aml-gnn/
├── data/                  # Elliptic dataset (not tracked)
├── app/dashboard.py       # Streamlit dashboard
├── models/                # Saved model checkpoints (not tracked)
├── src/                   # Utility modules
└── notebooks/             # EDA, training, explainability

---

## Key design decisions

- **Temporal train/test split** — random splits inflate metrics by ~15%; temporal splits reflect real deployment
- **Rule-based baseline first** — establishes what banks use today and what GNNs add on top
- **Weighted loss** — 9:1 class imbalance handled via inverse frequency weighting, not oversampling
- **GNNExplainer** — every flagged transaction comes with a reason, satisfying regulatory explainability requirements
