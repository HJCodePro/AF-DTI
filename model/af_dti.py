import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool


class AttentionPool(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, heads=8, return_tokens=False):
        super().__init__()
        self.heads = heads
        self.return_tokens = return_tokens
        self.linear_first = nn.Linear(input_dim, hidden_dim)
        self.linear_second = nn.Linear(hidden_dim, heads)

    def forward(self, x, mask):
        mask = mask.float()
        if mask.ndim != 2:
            raise ValueError(f"Expected mask with shape [batch, length], got {tuple(mask.shape)}")
        empty = mask.sum(dim=1) <= 0
        if empty.any():
            mask = mask.clone()
            mask[empty, 0] = 1.0

        attn = torch.tanh(self.linear_first(x))
        attn = self.linear_second(attn).transpose(1, 2)
        attn = attn.masked_fill(mask.unsqueeze(1) <= 0, torch.finfo(attn.dtype).min)
        attn = torch.softmax(attn, dim=-1)
        pooled = torch.matmul(attn, x)
        if self.return_tokens:
            return pooled
        return pooled.mean(dim=1)


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        model_dim=128,
        max_len=1200,
        layers=3,
        heads=8,
        feedforward_dim=1024,
        dropout=0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)
        self.position = nn.Embedding(max_len, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(model_dim)
        self.pool = AttentionPool(
            model_dim,
            hidden_dim=max(32, model_dim // 2),
            heads=heads,
            return_tokens=True,
        )

    def forward(self, mat, mask):
        batch_size, seq_len, _ = mat.shape
        positions = torch.arange(seq_len, device=mat.device).unsqueeze(0).expand(batch_size, -1)
        x = self.input_proj(mat) + self.position(positions)
        key_padding_mask = mask <= 0
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)
        x = x * mask.unsqueeze(-1).float()
        summary_tokens = self.pool(x, mask)
        summary_vec = summary_tokens.mean(dim=1)
        return x, summary_tokens, summary_vec


def _fix_edge_attr(edge_attr, edge_count, edge_dim, device, dtype):
    if edge_attr is None:
        return torch.zeros((edge_count, edge_dim), device=device, dtype=dtype)
    edge_attr = edge_attr.to(device=device, dtype=dtype)
    if edge_attr.ndim == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    if edge_attr.shape[-1] == edge_dim:
        return edge_attr
    fixed = torch.zeros((edge_attr.shape[0], edge_dim), device=device, dtype=dtype)
    copy_len = min(edge_dim, edge_attr.shape[-1])
    fixed[:, :copy_len] = edge_attr[:, :copy_len]
    return fixed


class GATv2GraphEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        edge_dim,
        hidden_dim=512,
        output_dim=128,
        layers=4,
        heads=8,
        dropout=0.2,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads for GATv2Conv concat output.")
        self.edge_dim = edge_dim
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.layer_proj = nn.ModuleList()
        in_dim = input_dim
        out_per_head = hidden_dim // heads
        for _ in range(layers):
            self.convs.append(
                GATv2Conv(
                    in_channels=in_dim,
                    out_channels=out_per_head,
                    heads=heads,
                    concat=True,
                    edge_dim=edge_dim,
                    dropout=dropout,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.layer_proj.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, output_dim),
                    nn.LayerNorm(output_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
            in_dim = hidden_dim

    def forward(self, graph):
        x = graph.x.float()
        edge_index = graph.edge_index.long()
        edge_attr = getattr(graph, "edge_attr", None)
        if edge_attr is None and hasattr(graph, "edge_weight"):
            edge_attr = graph.edge_weight
        edge_attr = _fix_edge_attr(edge_attr, edge_index.shape[1], self.edge_dim, x.device, x.dtype)
        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        layer_tokens = []
        for conv, norm, proj in zip(self.convs, self.norms, self.layer_proj):
            residual = x if x.shape[-1] == norm.normalized_shape[0] else None
            x = conv(x, edge_index, edge_attr)
            x = norm(x)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if residual is not None:
                x = x + residual
            layer_tokens.append(proj(global_mean_pool(x, batch)))
        tokens = torch.stack(layer_tokens, dim=1)
        return tokens, tokens.mean(dim=1)


class CrossAttentionBlock(nn.Module):
    def __init__(self, model_dim=128, heads=8, dropout=0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(model_dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 4, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query_tokens, context_tokens):
        context, _ = self.attn(
            query=query_tokens,
            key=context_tokens,
            value=context_tokens,
            need_weights=False,
        )
        tokens = self.norm1(query_tokens + context)
        tokens = self.norm2(tokens + self.ffn(tokens))
        return tokens


class BidirectionalCrossAlignment(nn.Module):
    def __init__(self, model_dim=128, heads=8, dropout=0.2):
        super().__init__()
        self.left_to_right = CrossAttentionBlock(model_dim, heads, dropout)
        self.right_to_left = CrossAttentionBlock(model_dim, heads, dropout)

    def forward(self, left_tokens, right_tokens):
        left_aligned = self.left_to_right(left_tokens, right_tokens)
        right_aligned = self.right_to_left(right_tokens, left_tokens)
        return left_aligned, right_aligned


class CrossConditionedFusion(nn.Module):
    def __init__(self, model_dim=128, dropout=0.2):
        super().__init__()
        self.drug_token_proj = nn.Linear(model_dim, model_dim)
        self.protein_ctx_proj = nn.Linear(model_dim, model_dim)
        self.drug_score = nn.Linear(model_dim, 1)

        self.protein_token_proj = nn.Linear(model_dim, model_dim)
        self.drug_ctx_proj = nn.Linear(model_dim, model_dim)
        self.protein_score = nn.Linear(model_dim, 1)

        self.dropout = nn.Dropout(dropout)

    def forward(self, drug_tokens, protein_tokens):
        drug_ctx = drug_tokens.mean(dim=1)
        protein_ctx = protein_tokens.mean(dim=1)

        drug_logits = self.drug_score(
            torch.tanh(self.drug_token_proj(drug_tokens) + self.protein_ctx_proj(protein_ctx).unsqueeze(1))
        ).squeeze(-1)
        protein_logits = self.protein_score(
            torch.tanh(self.protein_token_proj(protein_tokens) + self.drug_ctx_proj(drug_ctx).unsqueeze(1))
        ).squeeze(-1)

        drug_weight = torch.softmax(drug_logits, dim=1)
        protein_weight = torch.softmax(protein_logits, dim=1)
        drug_summary = torch.sum(drug_weight.unsqueeze(-1) * drug_tokens, dim=1)
        protein_summary = torch.sum(protein_weight.unsqueeze(-1) * protein_tokens, dim=1)

        fused = torch.cat(
            [
                drug_summary,
                protein_summary,
                drug_summary * protein_summary,
                torch.abs(drug_summary - protein_summary),
                drug_ctx * protein_ctx,
            ],
            dim=-1,
        )
        return self.dropout(fused)


class AFDTI(nn.Module):
    """Alignment-then-fusion network for drug-target interaction prediction."""

    def __init__(
        self,
        drug_seq_dim=384,
        protein_seq_dim=1152,
        drug_graph_dim=512,
        protein_graph_dim=1152,
        model_dim=128,
        graph_hidden_dim=512,
        seq_layers=3,
        seq_heads=8,
        graph_layers=4,
        graph_heads=8,
        seq_feedforward_dim=1024,
        drug_max_len=100,
        protein_max_len=1200,
        dropout=0.2,
        use_global_vectors=True,
    ):
        super().__init__()
        self.use_global_vectors = use_global_vectors
        self.drug_seq = SequenceEncoder(
            input_dim=drug_seq_dim,
            model_dim=model_dim,
            max_len=drug_max_len,
            layers=seq_layers,
            heads=seq_heads,
            feedforward_dim=seq_feedforward_dim,
            dropout=dropout,
        )
        self.protein_seq = SequenceEncoder(
            input_dim=protein_seq_dim,
            model_dim=model_dim,
            max_len=protein_max_len,
            layers=seq_layers,
            heads=seq_heads,
            feedforward_dim=seq_feedforward_dim,
            dropout=dropout,
        )
        self.drug_graph = GATv2GraphEncoder(
            input_dim=drug_graph_dim,
            edge_dim=7,
            hidden_dim=graph_hidden_dim,
            output_dim=model_dim,
            layers=graph_layers,
            heads=graph_heads,
            dropout=dropout,
        )
        self.protein_graph = GATv2GraphEncoder(
            input_dim=protein_graph_dim,
            edge_dim=1,
            hidden_dim=graph_hidden_dim,
            output_dim=model_dim,
            layers=graph_layers,
            heads=graph_heads,
            dropout=dropout,
        )

        self.drug_global = nn.Linear(drug_seq_dim, model_dim)
        self.protein_global = nn.Linear(protein_seq_dim, model_dim)

        self.drug_view_align = BidirectionalCrossAlignment(model_dim, seq_heads, dropout)
        self.protein_view_align = BidirectionalCrossAlignment(model_dim, seq_heads, dropout)
        self.interaction_align = BidirectionalCrossAlignment(model_dim, seq_heads, dropout)
        self.fusion = CrossConditionedFusion(model_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(model_dim * 5, model_dim * 4),
            nn.LayerNorm(model_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 4, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, 1),
        )

    def forward(self, batch):
        _, drug_seq_tokens, drug_seq_vec = self.drug_seq(
            batch["drug_mat"].float(),
            batch["drug_mask"].float(),
        )
        _, protein_seq_tokens, protein_seq_vec = self.protein_seq(
            batch["protein_mat"].float(),
            batch["protein_mask"].float(),
        )
        drug_graph_tokens, drug_graph_vec = self.drug_graph(batch["drug_graph"])
        protein_graph_tokens, protein_graph_vec = self.protein_graph(batch["protein_graph"])

        if self.use_global_vectors and "drug_vec" in batch and "protein_vec" in batch:
            drug_global = self.drug_global(batch["drug_vec"].float()).unsqueeze(1)
            protein_global = self.protein_global(batch["protein_vec"].float()).unsqueeze(1)
            drug_seq_tokens = drug_seq_tokens + drug_global
            protein_seq_tokens = protein_seq_tokens + protein_global
            drug_seq_vec = drug_seq_vec + drug_global.squeeze(1)
            protein_seq_vec = protein_seq_vec + protein_global.squeeze(1)

        drug_seq_aligned, drug_graph_aligned = self.drug_view_align(
            drug_seq_tokens,
            drug_graph_tokens,
        )
        protein_seq_aligned, protein_graph_aligned = self.protein_view_align(
            protein_seq_tokens,
            protein_graph_tokens,
        )

        drug_tokens = torch.cat([drug_seq_aligned, drug_graph_aligned], dim=1)
        protein_tokens = torch.cat([protein_seq_aligned, protein_graph_aligned], dim=1)
        drug_inter, protein_inter = self.interaction_align(drug_tokens, protein_tokens)

        fused = self.fusion(drug_inter, protein_inter)
        return self.classifier(fused).squeeze(-1)
