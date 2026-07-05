import copy
import pickle
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def lookup(mapping, key):
    if key in mapping:
        return mapping[key]
    key = str(key)
    if key in mapping:
        return mapping[key]
    raise KeyError(f"Missing feature for id {key!r}")


def as_float_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float()
    return torch.as_tensor(value, dtype=torch.float32)


def truncate_matrix(value, max_len):
    mat = as_float_tensor(value)
    if mat.ndim == 1:
        mat = mat.unsqueeze(0)
    length = min(max_len, mat.shape[0])
    return mat[:length].contiguous()


def pad_batch_matrices(mats):
    if not mats:
        raise ValueError("Cannot collate an empty batch.")
    dim = mats[0].shape[-1]
    max_len = max(1, max(mat.shape[0] for mat in mats))
    out = torch.zeros((len(mats), max_len, dim), dtype=torch.float32)
    mask = torch.zeros((len(mats), max_len), dtype=torch.float32)
    for index, mat in enumerate(mats):
        length = min(mat.shape[0], max_len)
        if length > 0:
            out[index, :length] = mat[:length]
            mask[index, :length] = 1.0
    return out, mask


def fix_feature_dim(x, dim):
    x = as_float_tensor(x)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.shape[-1] == dim:
        return x
    out = torch.zeros((x.shape[0], dim), dtype=torch.float32)
    copy_len = min(dim, x.shape[-1])
    out[:, :copy_len] = x[:, :copy_len]
    return out


def zero_graph(node_dim, edge_dim):
    edge_attr = torch.empty((0, edge_dim), dtype=torch.float32)
    return Data(
        x=torch.zeros((1, node_dim), dtype=torch.float32),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_attr=edge_attr,
        edge_weight=edge_attr,
    )


def prepare_drug_graph(graph, node_dim=512, edge_dim=7):
    if graph is None or not hasattr(graph, "x") or graph.x is None:
        return zero_graph(node_dim, edge_dim)
    graph = copy.deepcopy(graph)
    graph.x = fix_feature_dim(graph.x, node_dim)
    if not hasattr(graph, "edge_index") or graph.edge_index is None:
        graph.edge_index = torch.empty((2, 0), dtype=torch.long)
    graph.edge_index = graph.edge_index.long()

    edge_attr = getattr(graph, "edge_attr", None)
    if edge_attr is None and hasattr(graph, "edge_weight"):
        edge_attr = graph.edge_weight
    if edge_attr is None:
        edge_attr = torch.zeros((graph.edge_index.shape[1], edge_dim), dtype=torch.float32)
    edge_attr = as_float_tensor(edge_attr)
    if edge_attr.ndim == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    if edge_attr.shape[-1] != edge_dim:
        fixed = torch.zeros((edge_attr.shape[0], edge_dim), dtype=torch.float32)
        copy_len = min(edge_dim, edge_attr.shape[-1])
        fixed[:, :copy_len] = edge_attr[:, :copy_len]
        edge_attr = fixed
    graph.edge_attr = edge_attr
    graph.edge_weight = edge_attr
    return graph


def contact_to_protein_graph(node_features, contact, threshold=0.5):
    node_features = as_float_tensor(node_features)
    if node_features.ndim == 1:
        node_features = node_features.unsqueeze(0)
    node_count = node_features.shape[0]
    edges = []
    weights = []

    if contact is not None:
        contact = as_float_tensor(contact)
        if contact.ndim == 2:
            node_count = min(node_count, contact.shape[0], contact.shape[1])
            node_features = node_features[:node_count]
            rows, cols = torch.where(contact[:node_count, :node_count] >= threshold)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if row != col:
                    edges.append([row, col])
                    weights.append(float(contact[row, col]))

    for idx in range(max(0, node_count - 1)):
        edges.append([idx, idx + 1])
        weights.append(1.0)
        edges.append([idx + 1, idx])
        weights.append(1.0)

    if edges:
        edge_index = torch.LongTensor(edges).t().contiguous()
        edge_attr = torch.FloatTensor(weights).unsqueeze(-1)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float32)
    return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr, edge_weight=edge_attr)


class AFDTIDataset(Dataset):
    def __init__(self, frame, hp, drug_features, protein_features, drug_graph_cache, contact_maps):
        self.frame = frame.reset_index(drop=True)
        self.hp = hp
        self.drug_features = drug_features
        self.protein_features = protein_features
        self.drug_graph_cache = drug_graph_cache or {}
        self.contact_maps = contact_maps or {}
        self.protein_graph_cache = {}
        self.prepared_drug_graph_cache = {}
        self.drug_tensor_cache = {}
        self.protein_tensor_cache = {}
        self.drug_keys = self.frame[self.hp.drug_id_col].astype(str).tolist()
        self.protein_keys = self.frame[self.hp.protein_id_col].astype(str).tolist()
        self.smiles_values = self.frame[self.hp.smiles_col].astype(str).tolist()
        self.labels = self.frame[self.hp.label_col].astype(float).tolist()

    def __len__(self):
        return len(self.frame)

    def _protein_graph(self, protein_key, protein_nodes):
        cache_key = str(protein_key)
        if cache_key not in self.protein_graph_cache:
            contact = self.contact_maps.get(cache_key, self.contact_maps.get(protein_key))
            self.protein_graph_cache[cache_key] = contact_to_protein_graph(
                protein_nodes,
                contact,
                threshold=self.hp.contact_threshold,
            )
        return copy.deepcopy(self.protein_graph_cache[cache_key])

    def _drug_features(self, drug_key):
        cache_key = str(drug_key)
        if cache_key not in self.drug_tensor_cache:
            self.drug_tensor_cache[cache_key] = (
                as_float_tensor(lookup(self.drug_features["vec_dict"], drug_key)),
                truncate_matrix(
                    lookup(self.drug_features["mat_dict"], drug_key),
                    self.hp.drug_max_len,
                ),
            )
        return self.drug_tensor_cache[cache_key]

    def _protein_features(self, protein_key):
        cache_key = str(protein_key)
        if cache_key not in self.protein_tensor_cache:
            self.protein_tensor_cache[cache_key] = (
                as_float_tensor(lookup(self.protein_features["vec_dict"], protein_key)),
                truncate_matrix(
                    lookup(self.protein_features["mat_dict"], protein_key),
                    self.hp.prot_max_len,
                ),
            )
        return self.protein_tensor_cache[cache_key]

    def _drug_graph(self, smiles):
        cache_key = str(smiles)
        if cache_key not in self.prepared_drug_graph_cache:
            self.prepared_drug_graph_cache[cache_key] = prepare_drug_graph(
                self.drug_graph_cache.get(smiles, self.drug_graph_cache.get(cache_key)),
                node_dim=self.hp.unimol_dim,
                edge_dim=7,
            )
        return copy.deepcopy(self.prepared_drug_graph_cache[cache_key])

    def __getitem__(self, index):
        drug_key = self.drug_keys[index]
        protein_key = self.protein_keys[index]
        smiles = self.smiles_values[index]

        drug_vec, drug_mat = self._drug_features(drug_key)
        protein_vec, protein_mat = self._protein_features(protein_key)
        drug_graph = self._drug_graph(smiles)
        protein_graph = self._protein_graph(protein_key, protein_mat)

        return {
            "drug_vec": drug_vec,
            "protein_vec": protein_vec,
            "drug_mat": drug_mat,
            "protein_mat": protein_mat,
            "drug_graph": drug_graph,
            "protein_graph": protein_graph,
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
            "drug_key": drug_key,
            "target_key": protein_key,
        }


def collate_batch(batch):
    drug_mat, drug_mask = pad_batch_matrices([item["drug_mat"] for item in batch])
    protein_mat, protein_mask = pad_batch_matrices([item["protein_mat"] for item in batch])
    return {
        "drug_vec": torch.stack([item["drug_vec"] for item in batch], dim=0),
        "protein_vec": torch.stack([item["protein_vec"] for item in batch], dim=0),
        "drug_mat": drug_mat,
        "drug_mask": drug_mask,
        "protein_mat": protein_mat,
        "protein_mask": protein_mask,
        "drug_graph": Batch.from_data_list([item["drug_graph"] for item in batch]),
        "protein_graph": Batch.from_data_list([item["protein_graph"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch], dim=0),
        "drug_key": [item["drug_key"] for item in batch],
        "target_key": [item["target_key"] for item in batch],
    }


def load_drug_graph_cache(hp):
    path = Path(hp.unimol_drug_graph_cache)
    if path.exists():
        return load_pickle(path)
    if hp.require_unimol_cache:
        raise FileNotFoundError(f"Uni-Mol graph cache not found: {path}")
    print(f"Warning: Uni-Mol graph cache not found, using zero drug graphs: {path}")
    return {}


def load_contact_maps(hp):
    path = Path(hp.contact_map)
    if not path.exists():
        if hp.require_contact_cache:
            raise FileNotFoundError(f"ESM2 contact map cache not found: {path}")
        print(f"Warning: contact map cache not found, using sequential protein graphs: {path}")
        return {}
    payload = load_pickle(path)
    if isinstance(payload, dict) and "contact_map" in payload:
        return payload["contact_map"]
    return payload


def make_dataloaders(hp):
    drug_features = load_pickle(hp.mol2vec_dir)
    protein_features = load_pickle(hp.protvec_dir)
    drug_graph_cache = load_drug_graph_cache(hp)
    contact_maps = load_contact_maps(hp)

    train_frame = pd.read_csv(hp.split_dir / "train.csv")
    test_frame = pd.read_csv(hp.split_dir / "test.csv")
    valid_path = hp.split_dir / "valid.csv"
    valid_frame = pd.read_csv(valid_path) if valid_path.exists() else None

    train_set = AFDTIDataset(train_frame, hp, drug_features, protein_features, drug_graph_cache, contact_maps)
    test_set = AFDTIDataset(test_frame, hp, drug_features, protein_features, drug_graph_cache, contact_maps)
    valid_set = (
        AFDTIDataset(valid_frame, hp, drug_features, protein_features, drug_graph_cache, contact_maps)
        if valid_frame is not None
        else None
    )

    batch_size = hp.batch_size
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=hp.num_workers,
        collate_fn=collate_batch,
    )
    valid_loader = (
        DataLoader(
            valid_set,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=hp.num_workers,
            collate_fn=collate_batch,
        )
        if valid_set is not None
        else None
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=hp.num_workers,
        collate_fn=collate_batch,
    )
    return train_loader, valid_loader, test_loader
