import streamlit as st
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="AML Transaction Monitor", layout="wide", page_icon="🔍")

# ── model definition ───────────────────────────────────────
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.bn1   = torch.nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# ── load data + model ──────────────────────────────────────
@st.cache_resource
def load_everything():
    features = pd.read_csv('./data/elliptic_txs_features.csv', header=None)
    edges    = pd.read_csv('./data/elliptic_txs_edgelist.csv')
    classes  = pd.read_csv('./data/elliptic_txs_classes.csv')

    features.columns = ['txId', 'time_step'] + [f'feat_{i}' for i in range(165)]
    df = features.merge(classes, on='txId')
    df = df[df['class'] != 'unknown'].copy()
    df['label'] = df['class'].map({'1': 1, '2': 0})

    all_ids   = df['txId'].astype(str).tolist()
    id_to_idx = {txid: i for i, txid in enumerate(all_ids)}

    feat_cols = [f'feat_{i}' for i in range(165)]
    x         = torch.tensor(df[feat_cols].values, dtype=torch.float)
    y         = torch.tensor(df['label'].values, dtype=torch.long)

    src_list, dst_list = [], []
    for _, row in edges.iterrows():
        s, d = str(row['txId1']), str(row['txId2'])
        if s in id_to_idx and d in id_to_idx:
            src_list.append(id_to_idx[s])
            dst_list.append(id_to_idx[d])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    time_steps = torch.tensor(df['time_step'].values, dtype=torch.long)
    train_mask = time_steps <= 34
    test_mask  = time_steps > 34

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, test_mask=test_mask)

    model = GraphSAGE(165, 64, 2)
    model.load_state_dict(torch.load('./models/graphsage_best.pt',
                                      map_location='cpu'))
    model.eval()

    with torch.no_grad():
        out   = model(data.x, data.edge_index)
        probs = torch.softmax(out, dim=1)[:, 1]
        preds = out.argmax(dim=1)

    return data, model, probs, preds, df, id_to_idx

# ── UI ─────────────────────────────────────────────────────
st.title("AML Transaction Monitor")
st.caption("GraphSAGE-powered Anti-Money Laundering detection on the Elliptic Bitcoin dataset")

with st.spinner("Loading model and graph data..."):
    data, model, probs, preds, df, id_to_idx = load_everything()

# ── sidebar ────────────────────────────────────────────────
st.sidebar.header("Controls")
threshold = st.sidebar.slider("Illicit probability threshold", 0.1, 0.9, 0.5, 0.05)
show_section = st.sidebar.radio("View", ["Overview", "Suspicious Transactions", "Subgraph Explorer"])

# ── overview ───────────────────────────────────────────────
if show_section == "Overview":
    st.subheader("Model performance")

    test_true = data.y[data.test_mask].numpy()
    test_pred = preds[data.test_mask].numpy()
    cm        = confusion_matrix(test_true, test_pred)
    tn, fp, fn, tp = cm.ravel()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Illicit F1",      "0.665")
    c2.metric("Illicit caught",  f"{tp}")
    c3.metric("Illicit missed",  f"{fn}")
    c4.metric("False positives", f"{fp}")

    st.divider()
    st.subheader("Business impact (scaled to 1M daily transactions)")
    b1, b2, b3 = st.columns(3)
    b1.metric("Extra illicit caught/day vs rules", "13,761",  "+6,880% vs rule-based")
    b2.metric("Value recovered/day",               "$206M")
    b3.metric("Net annual value",                  "$74.8B")

    st.divider()
    st.subheader("Model comparison")
    comparison = pd.DataFrame({
        "Model":       ["Rule-based", "GraphSAGE (ours)", "GAT"],
        "Illicit F1":  [0.0015, 0.6649, 0.2022],
        "Accuracy":    [0.7621, 0.9543, 0.5541],
        "Catches illicit?": ["Barely", "Yes", "Partial"]
    })
    st.dataframe(comparison, use_container_width=True, hide_index=True)

# ── suspicious transactions ────────────────────────────────
elif show_section == "Suspicious Transactions":
    st.subheader(f"Transactions flagged above {threshold:.0%} illicit probability")

    test_indices  = data.test_mask.nonzero(as_tuple=True)[0]
    test_probs    = probs[test_indices].detach().numpy()
    test_true     = data.y[test_indices].numpy()

    flagged_mask  = test_probs >= threshold
    flagged_df    = pd.DataFrame({
        "Node index":        test_indices[flagged_mask].numpy(),
        "Illicit prob":      test_probs[flagged_mask].round(3),
        "True label":        ["Illicit" if l == 1 else "Licit" for l in test_true[flagged_mask]],
        "Correctly flagged": ["✓" if test_true[flagged_mask][i] == 1 else "✗"
                              for i in range(flagged_mask.sum())]
    }).sort_values("Illicit prob", ascending=False).reset_index(drop=True)

    st.write(f"**{len(flagged_df)} transactions flagged**")
    st.dataframe(flagged_df, use_container_width=True)

# ── subgraph explorer ──────────────────────────────────────
elif show_section == "Subgraph Explorer":
    st.subheader("Suspicious subgraph explorer")

    test_indices = data.test_mask.nonzero(as_tuple=True)[0]
    test_probs   = probs[test_indices].detach()
    true_labels  = data.y[test_indices]

    illicit_mask     = true_labels == 1
    illicit_test_idx = test_indices[illicit_mask]
    illicit_probs    = test_probs[illicit_mask]
    top_idx          = illicit_test_idx[illicit_probs.argsort(descending=True)[:20]]

    node_options = {f"Node {i.item()} — {probs[i].item():.1%} illicit": i.item()
                    for i in top_idx}
    selected     = st.selectbox("Select a flagged node to inspect", list(node_options.keys()))
    target_node  = node_options[selected]

    st.write(f"**Illicit probability: {probs[target_node].item():.1%}**")

    # build neighbourhood subgraph
    neighbours = set([target_node])
    for eidx in range(data.edge_index.shape[1]):
        s = data.edge_index[0, eidx].item()
        d = data.edge_index[1, eidx].item()
        if s == target_node or d == target_node:
            neighbours.add(s)
            neighbours.add(d)

    G = nx.DiGraph()
    for eidx in range(data.edge_index.shape[1]):
        s = data.edge_index[0, eidx].item()
        d = data.edge_index[1, eidx].item()
        if s in neighbours and d in neighbours:
            G.add_edge(s, d)

    nodes      = list(G.nodes())
    color_arr  = [probs[n].item() for n in nodes]
    sizes      = [800 if n == target_node else 300 for n in nodes]

    fig, ax = plt.subplots(figsize=(9, 6))
    pos     = nx.spring_layout(G, seed=42, k=1.5)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3,
                           edge_color='gray', arrows=True, arrowsize=10)
    nc = nx.draw_networkx_nodes(G, pos, ax=ax, node_color=color_arr,
                                 cmap=plt.cm.RdYlGn_r, vmin=0, vmax=1,
                                 node_size=sizes, alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            labels={target_node: "TARGET"},
                            font_size=7, font_color='white', font_weight='bold')
    plt.colorbar(nc, ax=ax, label='Illicit probability')
    ax.set_title(f'Neighbourhood of node {target_node}', fontsize=11)
    ax.axis('off')
    st.pyplot(fig)

    st.caption(f"Showing {len(nodes)} neighbouring nodes. Red = high illicit probability.")
EOF
