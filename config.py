import os
from pathlib import Path


class Config:
    """Runtime configuration for AF-DTI."""

    def __init__(self):
        self.code_root = Path(__file__).resolve().parent
        self.project_root = self.code_root

        self.dataset = os.getenv("AFDTI_DATASET", "bindingdb")
        self.running_set = os.getenv("AFDTI_SPLIT", "random")
        self.seed = int(os.getenv("AFDTI_SEED", "2023"))
        self.cuda = os.getenv("CUDA_VISIBLE_DEVICES", "0")
        self.run_tag = os.getenv("AFDTI_RUN_TAG", "").strip()

        self.source_root = Path(
            os.getenv("AFDTI_SOURCE_ROOT", str(self.project_root / "external" / "benchmark_data"))
        ).resolve()
        self.data_home = Path(
            os.getenv("AFDTI_DATA_HOME", str(self.project_root / "data"))
        ).resolve()
        self.data_root = Path(
            os.getenv("AFDTI_DATA_ROOT", str(self.data_home / "datasets"))
        ).resolve()
        self.pretrained_root = Path(
            os.getenv("AFDTI_FEATURE_ROOT", str(self.data_home / "pretrained"))
        ).resolve()
        self.output_root = Path(
            os.getenv("AFDTI_OUTPUT_ROOT", str(self.project_root / "outputs"))
        ).resolve()

        self.label_col = os.getenv("AFDTI_LABEL_COL", "interaction")
        self.drug_id_col = "drug_key"
        self.smiles_col = "compound_iso_smiles"
        self.protein_id_col = "target_key"
        self.protein_seq_col = "target_sequence"
        self.refresh_paths()

        self.Epoch = int(os.getenv("AFDTI_EPOCH", "30"))
        self.Learning_rate = float(os.getenv("AFDTI_LR", "1e-4"))
        self.weight_decay = float(os.getenv("AFDTI_WEIGHT_DECAY", "1e-5"))
        self.max_patience = int(os.getenv("AFDTI_PATIENCE", "15"))
        self.dropout = float(os.getenv("AFDTI_DROPOUT", "0.2"))
        self.monitor_metric = os.getenv("AFDTI_MONITOR", "aupr")
        self.use_pos_weight = os.getenv("AFDTI_POS_WEIGHT", "1") != "0"

        self.drug_vec_dim = int(os.getenv("AFDTI_DRUG_VEC_DIM", "384"))
        self.protvec_dim = int(os.getenv("AFDTI_PROT_VEC_DIM", "1152"))
        self.unimol_dim = int(os.getenv("AFDTI_UNIMOL_DIM", "512"))
        self.require_unimol_cache = os.getenv("AFDTI_REQUIRE_UNIMOL", "0") == "1"
        self.require_contact_cache = os.getenv("AFDTI_REQUIRE_CONTACT", "0") == "1"

        self.batch_size = int(os.getenv("AFDTI_BATCH_SIZE", "64"))
        self.num_workers = int(os.getenv("AFDTI_NUM_WORKERS", "0"))
        self.drug_max_len = int(os.getenv("AFDTI_DRUG_MAX_LEN", "100"))
        self.prot_max_len = int(os.getenv("AFDTI_PROT_MAX_LEN", "1000"))
        self.model_dim = int(os.getenv("AFDTI_DIM", "128"))
        self.seq_layers = int(os.getenv("AFDTI_SEQ_LAYERS", "3"))
        self.seq_heads = int(os.getenv("AFDTI_SEQ_HEADS", "8"))
        self.seq_feedforward_dim = int(os.getenv("AFDTI_SEQ_FF_DIM", "1024"))
        self.graph_hidden_dim = int(os.getenv("AFDTI_GRAPH_HIDDEN_DIM", "512"))
        self.graph_layers = int(os.getenv("AFDTI_GRAPH_LAYERS", "4"))
        self.graph_heads = int(os.getenv("AFDTI_GRAPH_HEADS", "8"))
        self.contact_threshold = float(os.getenv("AFDTI_CONTACT_THRESHOLD", "0.5"))
        self.use_global_vectors = os.getenv("AFDTI_USE_GLOBAL", "1") != "0"
        self.eval_test_each_epoch = os.getenv("AFDTI_TEST_EVERY_EPOCH", "1") != "0"
        self.save_best_by_test = os.getenv("AFDTI_SAVE_BEST_BY_TEST", "0") == "1"

        self.contact_max_len = int(os.getenv("AFDTI_CONTACT_MAX_LEN", "1000"))
        self.contact_save_every = int(os.getenv("AFDTI_CONTACT_SAVE_EVERY", "25"))
        self.contact_empty_cache = os.getenv("AFDTI_CONTACT_EMPTY_CACHE", "1") != "0"
        self.contact_skip_oom = os.getenv("AFDTI_CONTACT_SKIP_OOM", "1") != "0"
        self.contact_fp16 = os.getenv("AFDTI_CONTACT_FP16", "1") != "0"
        self.contact_oom_retry_lens = [
            int(length)
            for length in os.getenv("AFDTI_CONTACT_OOM_RETRY_LENS", "1000,800,600").split(",")
            if length.strip()
        ]

        self.chemberta_model = os.getenv("CHEMBERTA_MODEL", "DeepChem/ChemBERTa-77M-MTR")
        self.esmc_model = os.getenv("ESMC_MODEL", "esmc_600m")
        self.esm2_model = os.getenv("ESM2_MODEL", "esm2_t36_3B_UR50D")
        self.hf_home = os.getenv("HF_HOME", str(self.project_root / ".cache" / "huggingface"))
        self.hf_endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co")

    def refresh_paths(self):
        self.drugs_dir = self.data_root / self.dataset / f"{self.dataset}_drugs.csv"
        self.prots_dir = self.data_root / self.dataset / f"{self.dataset}_prots.csv"
        self.split_dir = self.data_root / self.dataset / self.running_set
        self.mol2vec_dir = self.pretrained_root / self.dataset / f"{self.dataset}_chem_pretrained.pkl"
        self.protvec_dir = self.pretrained_root / self.dataset / f"{self.dataset}_esmc_pretrain.pkl"
        self.contact_map = self.pretrained_root / self.dataset / f"{self.dataset}_esm2_contact_map.pkl"
        self.unimol_drug_graph_cache = Path(
            os.getenv(
                "AFDTI_UNIMOL_GRAPH_CACHE",
                str(self.pretrained_root / self.dataset / f"{self.dataset}_unimol_h_drug_graphs.pkl"),
            )
        ).resolve()
        self.model_dir = self.output_root / "model"
        self.log_dir = self.output_root / "log"

    def set_dataset(self, dataset):
        self.dataset = dataset
        self.refresh_paths()

    def ensure_output_dirs(self):
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.pretrained_root / self.dataset).mkdir(parents=True, exist_ok=True)
