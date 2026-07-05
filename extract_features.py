import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from torch_geometric.data import Data
from tqdm import tqdm

from config import Config


BOND_TYPES = [BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC]


def dump_pickle(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def one_of_k_encoding(value, allowable_set):
    if value not in allowable_set:
        raise ValueError(f"Input {value!r} is not in allowable set {allowable_set!r}")
    return [value == item for item in allowable_set]


def extract_chemberta(hp, force=False):
    output_path = Path(hp.mol2vec_dir)
    if output_path.exists() and not force:
        print(f"Skip ChemBERTa, exists: {output_path}")
        return

    from transformers import AutoModel, AutoTokenizer, RobertaModel

    model_name = hp.chemberta_model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        model = RobertaModel.from_pretrained(model_name)
    except Exception:
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    df = pd.read_csv(hp.drugs_dir)
    embeddings = {
        "dataset": hp.dataset,
        "vec_dict": {},
        "mat_dict": {},
        "length_dict": {},
    }
    for drug_id, smiles in tqdm(
        zip(df[hp.drug_id_col], df[hp.smiles_col]),
        total=len(df),
        desc=f"ChemBERTa {hp.dataset}",
    ):
        drug_id = str(drug_id)
        smiles = str(smiles)
        encoded = tokenizer(smiles[:100], return_tensors="pt", truncation=True, max_length=100)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(**encoded)
        hidden = output.last_hidden_state[0]
        if hidden.shape[0] > 2:
            hidden = hidden[1:-1]
        hidden = hidden.detach().cpu().float()
        embeddings["mat_dict"][drug_id] = hidden
        embeddings["vec_dict"][drug_id] = hidden.mean(dim=0)
        embeddings["length_dict"][drug_id] = int(hidden.shape[0])

    dump_pickle(embeddings, output_path)
    print(f"Saved ChemBERTa features to {output_path}")


def extract_esmc(hp, force=False):
    output_path = Path(hp.protvec_dir)
    if output_path.exists() and not force:
        print(f"Skip ESM-C, exists: {output_path}")
        return

    from esm.models.esmc import ESMC
    from esm.sdk.api import ESMProtein, LogitsConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ESMC.from_pretrained(hp.esmc_model).to(device).eval()
    df = pd.read_csv(hp.prots_dir)
    embeddings = {
        "dataset": hp.dataset,
        "vec_dict": {},
        "mat_dict": {},
        "length_dict": {},
    }

    for protein_id, sequence in tqdm(
        zip(df[hp.protein_id_col], df[hp.protein_seq_col]),
        total=len(df),
        desc=f"ESM-C {hp.dataset}",
    ):
        protein_id = str(protein_id)
        sequence = str(sequence)[:1200]
        protein = ESMProtein(sequence=sequence)
        with torch.no_grad():
            output = model.logits(
                model.encode(protein),
                LogitsConfig(sequence=True, return_embeddings=True),
            )
        reps = output.embeddings[0].detach().cpu().float().numpy()
        embeddings["mat_dict"][protein_id] = reps
        embeddings["vec_dict"][protein_id] = reps.mean(axis=0)
        embeddings["length_dict"][protein_id] = len(sequence)

    dump_pickle(embeddings, output_path)
    print(f"Saved ESM-C features to {output_path}")


def extract_esm2_contact(hp, force=False):
    output_path = Path(hp.contact_map)
    if output_path.exists() and not force:
        print(f"Skip ESM2 contact map, exists: {output_path}")
        return

    try:
        import esm.pretrained as esm_pretrained
    except Exception as exc:
        raise ImportError(
            "ESM2 contact extraction needs the fair-esm pretrained API. "
            "Your environment can import package 'esm', but not 'esm.pretrained'. "
            "Install fair-esm with local ESM2 loading support, or skip --parts contact "
            "and train without contact-map protein graphs."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not hasattr(esm_pretrained, "load_model_and_alphabet_local"):
        raise ImportError(
            "The installed 'esm.pretrained' module does not provide "
            "load_model_and_alphabet_local(). This contact extractor expects "
            "fair-esm's local ESM2 loader. Set ESM2_MODEL to a local ESM2 checkpoint path."
        )
    model, alphabet = esm_pretrained.load_model_and_alphabet_local(hp.esm2_model)
    model = model.to(device).eval()
    if device.type == "cuda" and hp.contact_fp16:
        model = model.half()
        print("Using fp16 for ESM2 contact extraction.")
    batch_converter = alphabet.get_batch_converter()
    df = pd.read_csv(hp.prots_dir)
    partial_path = output_path.with_suffix(".partial.pkl")
    failure_path = output_path.with_suffix(".failures.pkl")
    if partial_path.exists() and not force:
        partial = load_pickle(partial_path)
        contact_map = partial.get("contact_map", {})
        length_dict = partial.get("length_dict", {})
        used_length_dict = partial.get("used_length_dict", {})
        failures = partial.get("failures", [])
        print(f"Resume ESM2 contact extraction from {partial_path}: {len(contact_map)} proteins done.")
    else:
        contact_map = {}
        length_dict = {}
        used_length_dict = {}
        failures = []

    def save_partial():
        dump_pickle(
            {
                "dataset": hp.dataset,
                "contact_map": contact_map,
                "length_dict": length_dict,
                "used_length_dict": used_length_dict,
                "failures": failures,
            },
            partial_path,
        )

    def clear_cuda():
        if device.type == "cuda" and hp.contact_empty_cache:
            torch.cuda.empty_cache()

    def predict_contact(protein_id, sequence):
        _, _, tokens = batch_converter([(protein_id, sequence)])
        tokens = tokens.to(device)
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=device.type == "cuda" and hp.contact_fp16):
            result = model(tokens, repr_layers=[33], return_contacts=True)
            contact = result["contacts"][0].detach().cpu().numpy()
        del result, tokens
        clear_cuda()
        return contact

    processed_since_save = 0
    for protein_id, sequence in tqdm(
        zip(df[hp.protein_id_col], df[hp.protein_seq_col]),
        total=len(df),
        desc=f"ESM2 contacts {hp.dataset}",
    ):
        protein_id = str(protein_id)
        if protein_id in contact_map:
            continue

        full_sequence = str(sequence)
        candidate_lens = [hp.contact_max_len] + [
            length for length in hp.contact_oom_retry_lens if length < hp.contact_max_len
        ]
        last_error = None
        for max_len in candidate_lens:
            used_sequence = full_sequence[:max_len]
            try:
                contact_map[protein_id] = predict_contact(protein_id, used_sequence)
                length_dict[protein_id] = len(full_sequence)
                used_length_dict[protein_id] = len(used_sequence)
                break
            except RuntimeError as exc:
                last_error = exc
                if "out of memory" not in str(exc).lower():
                    raise
                print(
                    f"Warning: ESM2 contact OOM for protein {protein_id} "
                    f"at length={len(used_sequence)}. Retrying shorter length if available."
                )
                clear_cuda()
        else:
            failures.append(
                {
                    "protein_id": protein_id,
                    "length": len(full_sequence),
                    "error": str(last_error),
                }
            )
            print(f"Warning: skip ESM2 contact for protein {protein_id}: {last_error}")
            if not hp.contact_skip_oom:
                raise last_error

        processed_since_save += 1
        if hp.contact_save_every > 0 and processed_since_save >= hp.contact_save_every:
            save_partial()
            processed_since_save = 0

    dump_pickle(
        {
            "dataset": hp.dataset,
            "contact_map": contact_map,
            "length_dict": length_dict,
            "used_length_dict": used_length_dict,
            "failures": failures,
        },
        output_path,
    )
    if failures:
        dump_pickle(failures, failure_path)
        print(f"Skipped {len(failures)} ESM2 contact maps. Details saved to {failure_path}")
    print(f"Saved ESM2 contact maps to {output_path}")


def get_unimol_atomic_repr(model, smiles):
    result = model.get_repr([smiles], return_atomic_reprs=True)
    return torch.as_tensor(result["atomic_reprs"][0], dtype=torch.float32)


def smiles_to_unimol_h_graph(model, smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    graph_mol = Chem.AddHs(mol)
    atomic_repr = get_unimol_atomic_repr(model, smiles)
    atom_count = graph_mol.GetNumAtoms()
    used_heavy_atom_fallback = False
    if atomic_repr.shape[0] == atom_count + 1:
        atomic_repr = atomic_repr[1:]
    elif atomic_repr.shape[0] == atom_count + 2:
        atomic_repr = atomic_repr[1:-1]

    # Uni-Mol may return heavy-atom representations for very large peptide-like
    # molecules even when the RDKit graph with hydrogens is requested.
    if atomic_repr.shape[0] != atom_count:
        heavy_atom_count = mol.GetNumAtoms()
        if atomic_repr.shape[0] == heavy_atom_count + 1:
            atomic_repr = atomic_repr[1:]
        elif atomic_repr.shape[0] == heavy_atom_count + 2:
            atomic_repr = atomic_repr[1:-1]
        if atomic_repr.shape[0] == heavy_atom_count:
            graph_mol = mol
            atom_count = heavy_atom_count
            used_heavy_atom_fallback = True

    if atomic_repr.shape[0] != atom_count:
        raise ValueError(
            f"Uni-Mol atoms do not match RDKit-H atoms for {smiles}: "
            f"repr={tuple(atomic_repr.shape)}, rdkit={atom_count}"
        )

    edge_index = []
    edge_attr = []
    for bond in graph_mol.GetBonds():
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
        edge_index = torch.LongTensor(np.asarray(edge_index).T)
        edge_attr = torch.FloatTensor(edge_attr)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 7), dtype=torch.float32)

    graph = Data(
        x=atomic_repr,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_attr,
    )
    return graph, used_heavy_atom_fallback


def extract_unimol_h(hp, force=False):
    output_path = Path(hp.unimol_drug_graph_cache)
    if output_path.exists() and not force:
        print(f"Skip Uni-Mol-H graph cache, exists: {output_path}")
        return

    from unimol_tools import UniMolRepr

    model = UniMolRepr(data_type="molecule", remove_hs=False)
    df = pd.read_csv(hp.drugs_dir)
    graphs = {}
    total = 0
    heavy_fallbacks = []
    failures = []
    for smiles in tqdm(
        df[hp.smiles_col].dropna().astype(str).drop_duplicates(),
        desc=f"Uni-Mol-H {hp.dataset}",
    ):
        total += 1
        try:
            graph, used_heavy_atom_fallback = smiles_to_unimol_h_graph(model, smiles)
            graphs[smiles] = graph
            if used_heavy_atom_fallback:
                heavy_fallbacks.append(smiles)
        except Exception as exc:
            failures.append({"smiles": smiles, "error": str(exc)})
            print(f"Warning: skip Uni-Mol-H graph for SMILES due to {exc}")
    dump_pickle(graphs, output_path)
    print(f"Saved Uni-Mol-H graph cache to {output_path}")
    print(
        "Uni-Mol-H summary: "
        f"total={total}, "
        f"normal_h_graphs={len(graphs) - len(heavy_fallbacks)}, "
        f"fallback_to_heavy_atom={len(heavy_fallbacks)}, "
        f"failed={len(failures)}"
    )
    if heavy_fallbacks:
        fallback_path = output_path.with_suffix(".heavy_fallbacks.pkl")
        dump_pickle(heavy_fallbacks, fallback_path)
        print(
            f"Could not use hydrogen-added graphs for {len(heavy_fallbacks)} molecules. "
            f"Heavy-atom fallback list saved to {fallback_path}"
        )
    if failures:
        failure_path = output_path.with_suffix(".failures.pkl")
        dump_pickle(failures, failure_path)
        print(f"Skipped {len(failures)} Uni-Mol-H graphs. Details saved to {failure_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract pretrained sequence and graph features for AF-DTI.")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--parts", default="chem,esmc,unimol")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    hp = Config()
    if args.dataset:
        hp.set_dataset(args.dataset)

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
        extract_unimol_h(hp, force=force)


if __name__ == "__main__":
    main()
