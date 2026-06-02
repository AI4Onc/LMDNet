import torch
import torch.nn as nn
import torch.nn.functional as F


class CoAttentionFusionExpert(nn.Module):
    """
    Co-attention fusion expert for two projected modality features.

    Input:
        x_a: [B, proj_dim]
        x_b: [B, proj_dim]

    Output:
        out: [B, expert_hidden]
    """
    def __init__(
        self,
        proj_dim=128,
        expert_hidden=128,
        num_heads=4,
        dropout=0.3
    ):
        super(CoAttentionFusionExpert, self).__init__()

        assert proj_dim % num_heads == 0, "proj_dim must be divisible by num_heads."

        self.attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(proj_dim)

        self.ffn = nn.Sequential(
            nn.Linear(proj_dim, proj_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, proj_dim),
            nn.Dropout(dropout)
        )

        self.norm2 = nn.LayerNorm(proj_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(proj_dim * 2, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_hidden, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU()
        )

    def forward(self, x_a, x_b):
        # Two modality tokens: [B, 2, proj_dim]
        tokens = torch.stack([x_a, x_b], dim=1)

        # Co-attention / self-attention over modality tokens
        attn_out, attn_weights = self.attn(
            query=tokens,
            key=tokens,
            value=tokens,
            need_weights=True
        )

        tokens = self.norm1(tokens + attn_out)

        ffn_out = self.ffn(tokens)
        tokens = self.norm2(tokens + ffn_out)

        # Flatten two attended tokens: [B, 2 * proj_dim]
        fused = tokens.reshape(tokens.size(0), -1)

        out = self.out_proj(fused)

        return out, attn_weights

class LMDNet(nn.Module):
    def __init__(
        self,
        brainiac_dim=768,
        radiomics_dim=1130,
        clinical_dim=14,
        proj_dim=128,
        expert_hidden=128,
        gate_hidden=32,
        tower_hidden=32,
        dropout=0.3,
        num_heads=4
    ):
        super(LMDNet, self).__init__()

        # --- 1. Modality Projection ---
        self.proj_brainiac = nn.Sequential(
            nn.Linear(brainiac_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.proj_radiomics = nn.Sequential(
            nn.Linear(radiomics_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.proj_clinical = nn.Sequential(
            nn.Linear(clinical_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        fusion_dim = proj_dim * 3

        # --- 2. Single-modality Experts ---
        self.expert_br = nn.Sequential(
            nn.Linear(proj_dim, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_hidden, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU()
        )

        self.expert_ra = nn.Sequential(
            nn.Linear(proj_dim, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_hidden, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU()
        )

        self.expert_cl = nn.Sequential(
            nn.Linear(proj_dim, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_hidden, expert_hidden),
            nn.LayerNorm(expert_hidden),
            nn.GELU()
        )

        # --- 3. Co-attention Fusion Experts ---
        # Expert 4: Brainiac + Clinical
        self.expert_br_cl = CoAttentionFusionExpert(
            proj_dim=proj_dim,
            expert_hidden=expert_hidden,
            num_heads=num_heads,
            dropout=dropout
        )

        # Expert 5: Radiomics + Clinical
        self.expert_ra_cl = CoAttentionFusionExpert(
            proj_dim=proj_dim,
            expert_hidden=expert_hidden,
            num_heads=num_heads,
            dropout=dropout
        )

        # --- 4. Single Task Gate ---
        # 5 experts: Brainiac, Radiomics, Clinical, Brainiac-Clinical, Radiomics-Clinical
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, gate_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(gate_hidden, 5)
        )

        # --- 5. Single Task Tower ---
        self.tower = nn.Sequential(
            nn.Linear(expert_hidden, tower_hidden),
            nn.LayerNorm(tower_hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(tower_hidden, 1)
        )

    def forward(self, x_br, x_ra, x_cl):
        # Step 1: Project each modality into the same feature space
        b_p = self.proj_brainiac(x_br)      # [B, proj_dim]
        r_p = self.proj_radiomics(x_ra)     # [B, proj_dim]
        c_p = self.proj_clinical(x_cl)      # [B, proj_dim]

        fusion_input = torch.cat([b_p, r_p, c_p], dim=1)  # [B, 3 * proj_dim]

        # Step 2: Expert computation
        e1 = self.expert_br(b_p)            # Brainiac expert
        e2 = self.expert_ra(r_p)            # Radiomics expert
        e3 = self.expert_cl(c_p)            # Clinical expert

        e4, attn_br_cl = self.expert_br_cl(b_p, c_p)      # Brainiac + Clinical co-attention
        e5, attn_ra_cl = self.expert_ra_cl(r_p, c_p)      # Radiomics + Clinical co-attention

        # [B, 5, expert_hidden]
        all_experts = torch.stack([e1, e2, e3, e4, e5], dim=1)

        # Step 3: Gate routing
        w = F.softmax(self.gate(fusion_input), dim=1).unsqueeze(1)  # [B, 1, 5]

        # Step 4: Weighted expert fusion
        feat = torch.bmm(w, all_experts).squeeze(1)  # [B, expert_hidden]

        # Step 5: Single-task output
        logits = self.tower(feat).squeeze(-1)        # [B]
        probs = torch.sigmoid(logits)                # [B]

        return {
            "logits": logits,
            "probs": probs,
            "weights": w.squeeze(1),
            "attn_br_cl": attn_br_cl,
            "attn_ra_cl": attn_ra_cl
        }

