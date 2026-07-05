import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem.rdchem import BondType
from torch_geometric.data import Data
from tqdm import tqdm

from config import Config
from extract_features import (
    BOND_TYPES,
    dump_pickle,
    extract_chemberta,
    extract_esmc,
    extract_esm2_contact,
    get_unimol_atomic_repr,
    one_of_k_encoding,
)


ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na",
    "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb",
    "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li",
    "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr",
    "Pt", "Hg", "Pb", "X",
]
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
)
CHEM_FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
)


def one_of_k_encoding_unk(value, allowable_set):
    if value not in allowable_set:
        value = allowable_set[-1]
    return [value == item for item in allowable_set]


def strip_special_tokens_if_needed(atomic_repr, atom_count):
    if atomic_repr.shape[0] == atom_count + 1:
        return atomic_repr[1:]
    if atomic_repr.shape[0] == atom_count + 2:
        return atomic_repr[1:-1]
    return atomic_repr


def build_bond_tensors(mol):
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        bond_feature = one_of_k_encoding(bond.GetBondType(), BOND_TYPES) + [
            bond.GetIsAromatic(),
            bond.GetIsConjugated(),
            bond.IsInRing(),
        ]
        bond_feature = [float(item) for item in bond_feature]
        edge_index.append([begin, end])
        edge_index.append([end, begin])
        edge_attr.append(bond_feature)
        edge_attr.append(bond_feature)

    if edge_index:
        return (
            torch.LongTensor(np.asarray(edge_index).T),
            torch.FloatTensor(edge_attr),
        )
    return (
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, 7), dtype=torch.float32),
    )


def rdkit_atom_features(mol):
    donor_atoms = set()
    acceptor_atoms = set()
    for feature in CHEM_FEATURE_FACTORY.GetFeaturesForMol(mol):
        if feature.GetFamily() == "Donor":
            donor_atoms.update(feature.GetAtomIds())
        elif feature.GetFamily() == "Acceptor":
            acceptor_atoms.update(feature.GetAtomIds())

    features = []
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        symbol = atom.GetSymbol()
        if symbol not in ATOM_TYPES:
            symbol = "X"

        feat = []
        feat += one_of_k_encoding_unk(symbol, ATOM_TYPES)
        feat.append(atom.GetAtomicNum())
        feat.append(int(atom_idx in acceptor_atoms))
        feat.append(int(atom_idx in donor_atoms))
        feat.append(int(atom.GetIsAromatic()))
        feat += one_of_k_encoding_unk(atom.GetDegree(), list(range(11)))
        feat += one_of_k_encoding_unk(atom.GetImplicitValence(), list(range(11)))
        feat += one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(11)))
        feat += one_of_k_encoding_unk(atom.GetHybridization(), list(HYBRIDIZATIONS))
        feat.append(atom.GetExplicitValence())
        feat.append(atom.GetFormalCharge())
        feat.append(atom.GetNumExplicitHs())
        feat.append(atom.GetNumRadicalElectrons())
        features.append(feat)

    x88 = torch.FloatTensor(features)
    if x88.shape[1] != 88:
        raise ValueError(f"Expected RDKit atom feature dim 88, got {x88.shape[1]}")

    x512 = torch.zeros((x88.shape[0], 512), dtype=torch.float32)
    x512[:, :88] = x88
    return x512


def build_rdkit_padded_graph(mol):
    graph_mol = Chem.AddHs(mol)
    edge_index, edge_attr = build_bond_tensors(graph_mol)
    return Data(
        x=rdkit_atom_features(graph_mol),
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_attr,
    )


def build_unimol_graph_from_aligned_repr(mol, atomic_repr):
    edge_index, edge_attr = build_bond_tensors(mol)
    return Data(
        x=atomic_repr.float(),
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_attr,
    )


def smiles_to_graph_with_rdkit_fallback(model, smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    h_mol = Chem.AddHs(mol)
    atomic_repr = get_unimol_atomic_repr(model, smiles)

    h_repr = strip_special_tokens_if_needed(atomic_repr, h_mol.GetNumAtoms())
    if h_repr.shape[0] == h_mol.GetNumAtoms():
        return build_unimol_graph_from_aligned_repr(h_mol, h_repr), "unimol_h"

    heavy_repr = strip_special_tokens_if_needed(atomic_repr, mol.GetNumAtoms())
    if heavy_repr.shape[0] == mol.GetNumAtoms():
        return build_unimol_graph_from_aligned_repr(mol, heavy_repr), "unimol_heavy"

    return build_rdkit_padded_graph(mol), "rdkit_padded"


def rdkit_fallback_graph_cache_path(hp):
    override = os.getenv("AFDTI_RDKIT_FALLBACK_GRAPH_CACHE")
    if override:
        return Path(override).resolve()
    return Path(hp.unimol_drug_graph_cache).resolve()


def extract_unimol_h_with_rdkit_fallback(hp, force=False):
    output_path = rdkit_fallback_graph_cache_path(hp)
    if output_path.exists() and not force:
        print(f"Skip Uni-Mol-H/RDKit fallback graph cache, exists: {output_path}")
        return

    from unimol_tools import UniMolRepr

    model = UniMolRepr(data_type="molecule", remove_hs=False)
    df = pd.read_csv(hp.drugs_dir)
    graphs = {}
    mode_to_smiles = {
        "unimol_h": [],
        "unimol_heavy": [],
        "rdkit_padded": [],
    }
    failures = []

    smiles_list = df[hp.smiles_col].dropna().astype(str).drop_duplicates().tolist()
    for smiles in tqdm(smiles_list, desc=f"Uni-Mol-H/RDKit fallback {hp.dataset}"):
        try:
            graph, mode = smiles_to_graph_with_rdkit_fallback(model, smiles)
            graphs[smiles] = graph
            mode_to_smiles[mode].append(smiles)
        except Exception as exc:
            failures.append({"smiles": smiles, "error": str(exc)})
            print(f"Warning: failed to build any drug graph for SMILES due to {exc}")

    dump_pickle(graphs, output_path)
    print(f"Saved Uni-Mol-H/RDKit fallback graph cache to {output_path}")
    print(
        "Drug graph summary: "
        f"total={len(smiles_list)}, "
        f"unimol_h={len(mode_to_smiles['unimol_h'])}, "
        f"unimol_heavy={len(mode_to_smiles['unimol_heavy'])}, "
        f"rdkit_88_padded_to_512={len(mode_to_smiles['rdkit_padded'])}, "
        f"failed={len(failures)}"
    )

    if mode_to_smiles["unimol_heavy"]:
        path = output_path.with_suffix(".unimol_heavy_fallbacks.pkl")
        dump_pickle(mode_to_smiles["unimol_heavy"], path)
        print(f"Uni-Mol heavy-atom fallback list saved to {path}")

    if mode_to_smiles["rdkit_padded"]:
        path = output_path.with_suffix(".rdkit_fallbacks.pkl")
        dump_pickle(mode_to_smiles["rdkit_padded"], path)
        print(f"RDKit 88-to-512 fallback list saved to {path}")

    if failures:
        path = output_path.with_suffix(".failures.pkl")
        dump_pickle(failures, path)
        print(f"Failed graph list saved to {path}")


def update_hp_dataset(hp, dataset):
    hp.dataset = dataset
    hp.drugs_dir = hp.data_root / hp.dataset / f"{hp.dataset}_drugs.csv"
    hp.prots_dir = hp.data_root / hp.dataset / f"{hp.dataset}_prots.csv"
    hp.split_dir = hp.data_root / hp.dataset / hp.running_set
    hp.mol2vec_dir = hp.pretrained_root / hp.dataset / f"{hp.dataset}_chem_pretrained.pkl"
    hp.protvec_dir = hp.pretrained_root / hp.dataset / f"{hp.dataset}_esmc_pretrain.pkl"
    hp.contact_map = hp.pretrained_root / hp.dataset / f"{hp.dataset}_esm2_contact_map.pkl"
    hp.unimol_drug_graph_cache = Path(
        os.getenv(
            "AFDTI_UNIMOL_GRAPH_CACHE",
            str(hp.pretrained_root / hp.dataset / f"{hp.dataset}_unimol_h_drug_graphs.pkl"),
        )
    ).resolve()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract AF-DTI features with RDKit 88-to-512 fallback for failed Uni-Mol-H graphs."
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--parts", default="chem,esmc,unimol")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    hp = Config()
    if args.dataset:
        update_hp_dataset(hp, args.dataset)

    if hp.hf_home:
        os.environ["HF_HOME"] = hp.hf_home
    if hp.hf_endpoint:
        os.environ["HF_ENDPOINT"] = hp.hf_endpoint

    parts = {part.strip().lower() for part in args.parts.split(",") if part.strip()}
    force = args.force and not args.skip_existing

    if "chem" in parts or "chemberta" in parts:
        extract_chemberta(hp, force=force)
    if "esmc" in parts or "protein" in parts:
        extract_esmc(hp, force=force)
    if "contact" in parts or "esm2" in parts:
        extract_esm2_contact(hp, force=force)
    if "unimol" in parts or "unimol_h" in parts:
        extract_unimol_h_with_rdkit_fallback(hp, force=force)


if __name__ == "__main__":
    main()
