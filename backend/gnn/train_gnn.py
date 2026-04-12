# ============================================================
# PhishGuard AI - gnn/train_gnn.py
# Run this ONCE to train the GNN on real phishing data.
#
# Training config (from architecture doc 3.1):
#   Architecture: 3-layer GCN (→ MLP fallback)
#   Epochs: 40
#   Input: 12-dim domain feature vectors
#   Output: binary classification (phishing/legitimate)
#
# WHERE TO RUN: Google Colab (free GPU) — much faster than laptop
# HOW TO RUN:   python train_gnn.py
# OUTPUT:       gnn_weights.pt  (save this file!)
# TIME:         ~10 min on Colab GPU, ~40 min on laptop CPU
# ============================================================

import torch
import torch.nn.functional as F
import os
import sys
import random

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from gnn_model import PhishMLP, PYGEOM_AVAILABLE, INPUT_DIM
if PYGEOM_AVAILABLE:
    from gnn_model import PhishGNN
from domain_graph_builder import build_domain_graph, extract_domain_features

# File paths (run data_collector.py first to create these)
PHISH_FILE  = "../data/phishing_urls.txt"
LEGIT_FILE  = "../data/legitimate_urls.txt"
WEIGHTS_OUT = "gnn_weights.pt"

EPOCHS      = 40
LR          = 0.001
CHUNK_SIZE  = 8   # how many URLs per graph

try:
    from torch_geometric.data import Data, DataLoader as GeoLoader
    PYGEOM = True
except ImportError:
    PYGEOM = False


def load_urls(path: str, max_count: int = 4000) -> list:
    """Load URLs from a text file, skipping comments and blanks."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    return lines[:max_count]


def urls_to_graphs(urls: list, label: int) -> list:
    """Convert a list of URLs into graph data objects for training."""
    dataset = []
    for i in range(0, len(urls), CHUNK_SIZE):
        chunk = urls[i:i + CHUNK_SIZE]
        if not chunk:
            continue
        graph = build_domain_graph(chunk)
        x = torch.tensor(graph['features'], dtype=torch.float)
        ei_list = graph['edges']
        if ei_list and len(ei_list) > 0:
            edge_index = torch.tensor(ei_list, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 1), dtype=torch.long)
        y = torch.tensor([label], dtype=torch.long)

        if PYGEOM:
            dataset.append(Data(x=x, edge_index=edge_index, y=y))
        else:
            dataset.append({'x': x, 'edge_index': edge_index, 'y': y})
    return dataset


def train_step(model, data_list, optimizer):
    """Run one training epoch."""
    model.train()
    total_loss = 0
    if PYGEOM:
        from torch_geometric.data import DataLoader
        loader = DataLoader(data_list, batch_size=32, shuffle=True)
        for batch in loader:
            optimizer.zero_grad()
            out  = model(batch.x, batch.edge_index, batch.batch)
            loss = F.nll_loss(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)
    else:
        random.shuffle(data_list)
        for item in data_list:
            optimizer.zero_grad()
            out  = model(item['x'], item['edge_index'])
            loss = F.nll_loss(out, item['y'])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(data_list)


@torch.no_grad()
def evaluate(model, data_list) -> float:
    """Evaluate model accuracy on a dataset."""
    model.eval()
    correct = total = 0
    if PYGEOM:
        from torch_geometric.data import DataLoader
        loader = DataLoader(data_list, batch_size=32)
        for batch in loader:
            pred = model(batch.x, batch.edge_index, batch.batch).argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total   += batch.y.size(0)
    else:
        for item in data_list:
            pred = model(item['x'], item['edge_index']).argmax(dim=1)
            correct += (pred == item['y']).sum().item()
            total   += 1
    return correct / total if total else 0.0


if __name__ == '__main__':
    print("=" * 50)
    print("PhishGuard GNN Training")
    print("=" * 50)

    if not os.path.exists(PHISH_FILE):
        print(f"ERROR: {PHISH_FILE} not found.")
        print("Run: python ../data_collector.py  first!")
        sys.exit(1)

    print("Loading URL datasets...")
    phish_urls = load_urls(PHISH_FILE, 4000)
    legit_urls  = load_urls(LEGIT_FILE, 4000)
    print(f"  Phishing URLs: {len(phish_urls)}")
    print(f"  Legitimate URLs: {len(legit_urls)}")

    print("\nBuilding domain graphs (this takes a few minutes)...")
    phish_data = urls_to_graphs(phish_urls, label=1)
    legit_data  = urls_to_graphs(legit_urls,  label=0)
    all_data = phish_data + legit_data
    random.shuffle(all_data)

    split      = int(0.8 * len(all_data))
    train_data = all_data[:split]
    val_data   = all_data[split:]
    print(f"  Train: {len(train_data)} graphs, Val: {len(val_data)} graphs")

    model     = PhishGNN() if PYGEOM else PhishMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print(f"\nTraining for {EPOCHS} epochs...")
    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        loss = train_step(model, train_data, optimizer)
        acc  = evaluate(model, val_data)
        scheduler.step()

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), WEIGHTS_OUT)

        if epoch % 5 == 0:
            print(f"  Epoch {epoch:3d} | loss={loss:.4f} | val_acc={acc:.4f} | best={best_acc:.4f}")

    print(f"\nTraining complete!")
    print(f"Best accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)")
    print(f"Weights saved to: {WEIGHTS_OUT}")
    print("\nNEXT STEP: Download gnn_weights.pt and put it in your backend/gnn/ folder")
