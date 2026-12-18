

# --------------------------------------------------------------------------- models
#
# Variants (inputs [batch, steps, features] -> class logits):
#   tcn              input projection -> causal TCN -> pool -> classifier
#   transformer      input projection -> positional encoding -> Transformer encoder -> pool -> classifier
#   tetcn            Transformer encoder then TCN (Wu et al. 2024)        ("TE then TCN")
#   tcnte            TCN then Transformer encoder (the reversed order)
#   tetcn_attention  tetcn with learned attention pooling instead of the mean
#   gdn              input projection -> Gated DeltaNet blocks (Yang et al. 2025) -> pool -> classifier
#   gdntetcn         GDN then Transformer encoder then TCN
#   gdntcnte         GDN then TCN then Transformer encoder
# Stage skips (ModelConfig.skips, user Nov 1): a listed later stage computes x + stage(x), x being the previous
# stage's output (on top of the residual connections inside each stage); needs equal widths across that seam.
# The parts of a hybrid may have different widths (GDN and TE share te_width); a linear bridge then joins
# them (no bridge when widths are equal, so the original models are unchanged).
# Learning-rate groups: "encoder" = Transformer part, "tcn" = TCN part. The input
# projection belongs to the first part, a bridge to the part it feeds, pooling and classifier to the last;
# "gdn" = Gated DeltaNet part (hybrids only; single models use one group, "all").

STAGES = {"tcn": ["tcn"], "transformer": ["te"], "tetcn": ["te", "tcn"], "tetcn_attention": ["te", "tcn"],
          "tcnte": ["tcn", "te"], "gdn": ["gdn"], "gdntetcn": ["gdn", "te", "tcn"], "gdntcnte": ["gdn", "tcn", "te"],
          "igdnte": ["gdn", "te"], "sigdnte": ["tcn", "gdn", "te"]}
MODEL_VARIANTS = tuple(STAGES)
# Interleaved GDN hybrids (user, Nov 25: "Let's add the iGDNTE architecture and its causal variant to the project").
# One repeat is te_layers groups of (gdn_layers / te_layers GDN layers -> 1 Transformer layer), then one attention
# residual: Kimi K3's layer order (3 recurrent layers, then 1 full-attention layer; arXiv 2607.24653, sections 2.1 and
# 2.2) with our layers. No TCN stage. Design notes: final_experiments.md, entries "Nov 25 1:20 AM" and "1:50 AM PST".
INTERLEAVED = ("igdnte", "sigdnte")
# User, Nov 27 (~2 PM PST): "Let's build out the code" for iGDNTE with a minimal TCN stem in front ("sigdnte"): after the input
# projection, one depthwise causal convolution (kernel tcn_kernel_size, one filter per channel) per dilation in
# tcn_dilations, each followed by a per-step LayerNorm, ReLU and dropout; a skip around the whole stem (x + stem(x)). The
# stem mixes no channels: the first GDN layer's projections do. Its output joins the closing attention residual's sources.
STEM_VARIANTS = ("sigdnte",)
GDN_EXPAND_V, GDN_CONV = 2, 4  # Value expansion and short-convolution length (flash-linear-attention defaults).


@dataclass(frozen=True)
class ModelConfig:
    variant: str = "tetcn"
    input_features: int = 5
    num_classes: int = 7
    te_width: int = 32
    te_layers: int = 2
    num_heads: int = 4
    feedforward_dim: int = 128
    tcn_width: int = 32
    tcn_blocks: int = 4
    tcn_kernel_size: int = 3
    tcn_dilations: tuple = ()  # Empty: 1, 2, 4, ... cycling once the receptive field covers the context.
    context: int = 30
    dropout: float = 0.10
    pool: str = "mean"  # "masked_mean": average only over real flows (the anchored inputs' last feature flags padding).
    skips: tuple = ()  # Later stages ("te", "tcn", "gdn") wrapped in a stage-level skip connection.
    # Final experiments (user, Nov 12). Any of these set -> the stacked classifier (StackedClassifier) is built;
    # all unset -> the original classifier, unchanged.
    repeats: int = 1            # The whole stage chain repeated this many times (own weights per repeat).
    gdn_layers: int = 0         # GDN layers per GDN stage; 0 = te_layers. Final hybrids: 3 per TE layer.
    attnres_every: int = 0      # An attention-residual layer after every this-many TE layers (counted over repeats).
    # User, Nov 25 (~6:15 PM PST), the interleaved models' second design: ONE attention residual after the whole stack, over
    # the projected input and every layer's output (each GDN layer and each Transformer layer, in every repeat).
    attnres_final: bool = False
    fourier_features: tuple = ()  # Input feature indices whose values also enter as sin/cos(2^k pi x) features.
    fourier_bands: int = 4
    # Causal variants (user, Nov 20): TE layers attend only to the current and earlier steps; positions=False drops
    # the TE's sinusoidal positions (NoPE: the mask, GDN and TCN supply order); per_step trains a prediction at
    # every step (each step carries its window's label) and answers for the window from the last step.
    causal: bool = False
    positions: bool = True
    per_step: bool = False

    def __post_init__(self):
        if self.pool not in ("mean", "masked_mean"):
            raise ValueError(f"Unknown pooling {self.pool!r}.")
        if self.variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {self.variant!r}.")
        if self.uses_te and (self.te_width % self.num_heads or self.te_layers < 1 or self.te_width < self.num_heads):
            raise ValueError("Transformer width must be a positive multiple of the head count.")
        if self.uses_tcn and (self.tcn_width < 1 or self.tcn_blocks < 1):
            raise ValueError("TCN width and depth must be positive.")
        object.__setattr__(self, "tcn_dilations", tuple(int(d) for d in self.tcn_dilations))
        object.__setattr__(self, "skips", tuple(self.skips))
        object.__setattr__(self, "fourier_features", tuple(int(i) for i in self.fourier_features))
        if self.repeats < 1 or self.gdn_layers < 0 or self.attnres_every < 0 or self.fourier_bands < 1:
            raise ValueError("repeats, gdn_layers, attnres_every and fourier_bands must not be negative.")
        if any(not 0 <= i < self.input_features for i in self.fourier_features):
            raise ValueError("fourier_features must index input features.")
        if (self.causal or self.per_step or not self.positions) and self.pool != "mean":
            raise ValueError("Causal, per-step and no-position models are built for unpadded windows (pool='mean').")
        if self.variant in INTERLEAVED and (not self.gdn_layers or self.gdn_layers % self.te_layers
                                            or self.attnres_every not in (0, self.te_layers)):
            raise ValueError("An interleaved model needs gdn_layers as a multiple of te_layers and one attention residual per repeat.")
        if self.variant in STEM_VARIANTS and not self.attnres_final:
            raise ValueError("The stem model is built with the closing attention residual (attnres_final).")
        if self.attnres_final and (self.variant not in INTERLEAVED or self.attnres_every):
            raise ValueError("attnres_final is the interleaved models' single closing attention residual (attnres_every must be 0).")
        if self.stacked and self.variant == "tetcn_attention":
            raise ValueError("tetcn_attention has no stacked form.")
        if self.stacked and len({self.stage_width(stage) for stage in STAGES[self.variant]}) > 1:
            raise ValueError("Stacked models use one shared width.")
        stages = STAGES[self.variant]
        for stage in self.skips:
            if stage not in stages[1:]:
                raise ValueError(f"A skip needs a later stage of {self.variant}, not {stage!r}.")
            position = stages.index(stage)
            if self.stage_width(stages[position - 1]) != self.stage_width(stage):
                raise ValueError("A stage skip needs the same width on both sides.")

    def stage_width(self, stage):
        return self.tcn_width if stage == "tcn" else self.te_width

    @property
    def stacked(self):
        return bool(self.repeats > 1 or self.gdn_layers or self.attnres_every or self.fourier_features
                    or self.causal or self.per_step or not self.positions or self.variant in INTERLEAVED)

    @property
    def attnres_layers(self):
        """Attention-residual layers: one after every attnres_every-th TE layer over the whole stack."""
        if self.attnres_final:
            return 1
        if not self.attnres_every or "te" not in STAGES[self.variant]:
            return 0
        return self.repeats * self.te_layers // self.attnres_every

    @property
    def uses_te(self):
        return any(stage in ("te", "gdn") for stage in STAGES[self.variant])

    @property
    def uses_tcn(self):
        return "tcn" in STAGES[self.variant]

    def dilations(self):
        if self.tcn_dilations:
            return list(self.tcn_dilations)
        cycle, field = [], 1
        while True:  # Smallest doubling cycle whose receptive field covers the context.
            cycle.append(2 ** len(cycle))
            field += 2 * (self.tcn_kernel_size - 1) * cycle[-1]
            if field >= self.context:
                break
        return [cycle[i % len(cycle)] for i in range(self.tcn_blocks)]


def _torch():
    import torch
    from torch import nn
    from torch.nn import functional as F
    return torch, nn, F


# "" or "chunked" = chunked_gated_delta_rule; "fla" = flash-linear-attention's GPU kernel; anything else = the per-step loop.
GDN_IMPLEMENTATION = os.environ.get("TETCN_GDN", "")
GDN_CHUNK = 16  # Fastest overall on 2 CPU threads (Nov 1 benchmark: 3-5x the per-step loop at contexts 30-240).
_FLA = []


def _fla():
    """flash-linear-attention's chunk_gated_delta_rule (Triton, GPU only), or None if it is not installed."""
    if not _FLA:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            _FLA.append(chunk_gated_delta_rule)
        except Exception:
            _FLA.append(None)
    return _FLA[0]


def chunked_gated_delta_rule(q, k, v, g, beta, chunk=GDN_CHUNK):
    """The gated delta rule in chunked (WY) form, as flash-linear-attention's naive_chunk_gated_delta_rule but
    with a triangular solve instead of its row loop: one recurrent step per chunk of `chunk` flows instead of
    one per flow. Inputs [B, T, H, K|V] and [B, T, H]; q already scaled. Zero-padded tail steps (g = beta = 0)
    leave the state unchanged and are dropped."""
    torch, _, F = _torch()
    B, T, H, K = q.shape
    V = v.shape[-1]
    pad = (-T) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)).transpose(1, 2) for x in (q, k, v))  # [B, H, T', K|V]
    g, beta = (F.pad(x, (0, 0, 0, pad)).transpose(1, 2) for x in (g, beta))      # [B, H, T']
    n = (T + pad) // chunk
    q, k, v = (x.reshape(B, H, n, chunk, x.shape[-1]) for x in (q, k, v))
    g, beta = (x.reshape(B, H, n, chunk) for x in (g, beta))
    cumulative = g.cumsum(-1)                                                   # Log decay from the chunk start.
    lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    decay = (cumulative[..., :, None] - cumulative[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    k_beta = k * beta[..., None]
    strict = (k_beta @ k.transpose(-1, -2) * decay).masked_fill(lower.logical_not().logical_or(torch.eye(
        chunk, dtype=torch.bool, device=q.device)), 0)
    system = strict + torch.eye(chunk, dtype=q.dtype, device=q.device)
    values = torch.linalg.solve_triangular(system, v * beta[..., None], upper=False, unitriangular=True)
    # Nov 25 (user: "drop the calculation in the GDN layers whose result is not used"): `keys` only carries the state into
    # later chunks and the state after the last chunk is never read, so with one chunk (context <= GDN_CHUNK, i.e. context
    # 15) the second triangular solve and the state update are skipped. The state is zero before the first chunk, so
    # the first chunk's terms in it are left out as well. Same result as before up to rounding.
    keys = (torch.linalg.solve_triangular(system, k_beta * cumulative.exp()[..., None], upper=False, unitriangular=True)
            if n > 1 else None)
    scores = q @ k.transpose(-1, -2) * decay                                    # Causal, diagonal included.
    state, outputs = None, []
    for i in range(n):
        if state is None:
            new = values[:, :, i]
            outputs.append(scores[:, :, i] @ new)
        else:
            new = values[:, :, i] - keys[:, :, i] @ state
            outputs.append((q[:, :, i] * cumulative[:, :, i, :, None].exp()) @ state + scores[:, :, i] @ new)
        if i < n - 1:
            last = cumulative[:, :, i, -1]
            write = (k[:, :, i] * (last[..., None] - cumulative[:, :, i]).exp()[..., None]).transpose(-1, -2) @ new
            state = write if state is None else state * last.exp()[..., None, None] + write
    return torch.stack(outputs, dim=2).reshape(B, H, n * chunk, V)[:, :, :T].transpose(1, 2)


def build_model(config):
    torch, nn, F = _torch()

    def causal_mask(x):
        """Steps above the diagonal are masked (step t attends to steps <= t). Float32 path: the -inf float mask in the
        input's dtype, as before. Dec 18 (user, bf16 check): under autocast the attention runs in bfloat16 while the
        residual stream may be float32, so a float mask of either dtype can fail; a boolean mask (True = masked) is
        accepted at any dtype and gives the same attention."""
        if torch.is_autocast_enabled(x.device.type):
            return torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(1)
        return nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device, dtype=x.dtype)

    class SinusoidalPositionalEncoding(nn.Module):
        def __init__(self, model_dim, max_sequence_length):
            super().__init__()
            positions = torch.arange(max_sequence_length, dtype=torch.float32)[:, None]
            frequencies = torch.exp(torch.arange(0, model_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / model_dim))
            angles = positions * frequencies[None, :]
            encoding = torch.zeros(max_sequence_length, model_dim)
            encoding[:, 0::2] = torch.sin(angles)
            encoding[:, 1::2] = torch.cos(angles[:, :encoding[:, 1::2].shape[1]])
            self.register_buffer("encoding", encoding[None, :, :], persistent=False)

        def forward(self, x):
            return x + self.encoding[:, :x.shape[1]].to(dtype=x.dtype)

    class CausalConv1d(nn.Conv1d):
        def __init__(self, channels, kernel_size, dilation):
            super().__init__(channels, channels, kernel_size, dilation=dilation, padding=0)
            self.left_padding = (kernel_size - 1) * dilation

        def forward(self, x):
            return super().forward(F.pad(x, (self.left_padding, 0)))

    class TimeStepLayerNorm(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.norm = nn.LayerNorm(channels)

        def forward(self, x):
            return self.norm(x.transpose(1, 2)).transpose(1, 2).contiguous()

    class CausalResidualTCNBlock(nn.Module):
        def __init__(self, channels, kernel_size, dilation, dropout):
            super().__init__()
            self.layers = nn.Sequential(
                CausalConv1d(channels, kernel_size, dilation), TimeStepLayerNorm(channels), nn.ReLU(), nn.Dropout(dropout),
                CausalConv1d(channels, kernel_size, dilation), TimeStepLayerNorm(channels), nn.ReLU(), nn.Dropout(dropout),
            )
            self.activation = nn.ReLU()

        def forward(self, x):
            return self.activation(x + self.layers(x))

    class TemporalConvNet(nn.Module):
        def __init__(self, channels, kernel_size, dilations, dropout):
            super().__init__()
            self.blocks = nn.Sequential(*[CausalResidualTCNBlock(channels, kernel_size, d, dropout) for d in dilations])
            self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(dilations)

        def forward(self, x):  # [B, T, D] in and out
            return self.blocks(x.transpose(1, 2)).transpose(1, 2)

    class Encoder(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.position = SinusoidalPositionalEncoding(width, max(4096, config.context))
            layer = nn.TransformerEncoderLayer(d_model=width, nhead=config.num_heads, dim_feedforward=config.feedforward_dim,
                                               dropout=config.dropout, activation="gelu", batch_first=True, norm_first=False)
            self.encoder = nn.TransformerEncoder(layer, num_layers=config.te_layers, norm=nn.LayerNorm(width),
                                                 enable_nested_tensor=False)
            for encoder_layer in self.encoder.layers:  # Cloned layers get independent weights.
                for name, parameter in encoder_layer.named_parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
                    elif name.endswith("bias"):
                        nn.init.zeros_(parameter)

        def forward(self, x, padding=None):  # padding: [B, T] True where the step is padding (not attended to).
            return self.encoder(self.position(x), src_key_padding_mask=padding)

    class ShortConvolution(nn.Module):
        """Causal depthwise convolution followed by SiLU (as in flash-linear-attention)."""
        def __init__(self, channels, kernel_size):
            super().__init__()
            self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)
            self.left = kernel_size - 1

        def forward(self, x):  # [B, T, C]
            return F.silu(self.conv(F.pad(x.transpose(1, 2), (self.left, 0))).transpose(1, 2))

    class GatedDeltaNetLayer(nn.Module):
        """Gated DeltaNet token mixer (Yang, Kautz & Hatamizadeh, ICLR 2025), pure PyTorch recurrent form,
        following flash-linear-attention's GatedDeltaNet layer: q/k/v projections with short convolutions,
        L2-normalised q and k, beta = sigmoid(b), gate g = -exp(A_log) * softplus(a + dt_bias), state update
        S_t = exp(g_t) S_{t-1} + beta_t (v_t - exp(g_t) S_{t-1} k_t) k_t^T, output S_t q_t / sqrt(d_k), then a
        gated RMSNorm per head and an output projection. Padding steps (real = 0) neither write nor decay."""
        def __init__(self, width, heads):
            super().__init__()
            self.heads, self.k_dim = heads, width // heads
            self.v_dim = self.k_dim * GDN_EXPAND_V
            key, value = width, width * GDN_EXPAND_V
            self.q_proj, self.k_proj = nn.Linear(width, key, bias=False), nn.Linear(width, key, bias=False)
            self.v_proj, self.g_proj = nn.Linear(width, value, bias=False), nn.Linear(width, value, bias=False)
            self.a_proj, self.b_proj = nn.Linear(width, heads, bias=False), nn.Linear(width, heads, bias=False)
            self.q_conv, self.k_conv = ShortConvolution(key, GDN_CONV), ShortConvolution(key, GDN_CONV)
            self.v_conv = ShortConvolution(value, GDN_CONV)
            self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(0, 16)))
            dt = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # Inverse softplus.
            self.o_norm_weight = nn.Parameter(torch.ones(self.v_dim))
            self.o_proj = nn.Linear(value, width, bias=False)

        def forward(self, x, real=None):  # x [B, T, D]; real [B, T, 1] (1 = real flow) or None
            if torch.is_autocast_enabled(x.device.type):  # Dec 18 (bf16 check): only under autocast; float32 otherwise.
                return self._forward_mixed(x, real)
            B, T, _ = x.shape
            H, K, V = self.heads, self.k_dim, self.v_dim
            q = F.normalize(self.q_conv(self.q_proj(x)).view(B, T, H, K), dim=-1) * K ** -0.5
            k = F.normalize(self.k_conv(self.k_proj(x)).view(B, T, H, K), dim=-1)
            v = self.v_conv(self.v_proj(x)).view(B, T, H, V)
            beta = torch.sigmoid(self.b_proj(x))                                         # [B, T, H]
            g = -self.A_log.exp() * F.softplus(self.a_proj(x) + self.dt_bias)            # [B, T, H], <= 0
            if real is not None:
                beta, g = beta * real, g * real
            o = gated_delta_rule(q, k, v, g, beta)                                       # [B, T, H, V]
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm_weight
            o = o * F.silu(self.g_proj(x).view(B, T, H, V))
            return self.o_proj(o.reshape(B, T, H * V))

        def _forward_mixed(self, x, real=None):
            """Dec 18 (user, bf16 check): the same layer under autocast. Projections and convolutions run in the
            autocast dtype; the delta-rule recurrence (decays, triangular solves, normalised keys, state) runs in
            float32 with autocast switched off, since bfloat16 has no triangular solve and its 8-bit mantissa is
            too coarse for the cumulative decays. Same arithmetic as the float32 path, up to the projections."""
            B, T, _ = x.shape
            H, K, V = self.heads, self.k_dim, self.v_dim
            q = self.q_conv(self.q_proj(x)).float()
            k = self.k_conv(self.k_proj(x)).float()
            v = self.v_conv(self.v_proj(x)).float()
            b, a = self.b_proj(x).float(), self.a_proj(x).float()
            with torch.autocast(device_type=x.device.type, enabled=False):
                q = F.normalize(q.view(B, T, H, K), dim=-1) * K ** -0.5
                k = F.normalize(k.view(B, T, H, K), dim=-1)
                beta = torch.sigmoid(b)                                                  # [B, T, H]
                g = -self.A_log.exp() * F.softplus(a + self.dt_bias)                     # [B, T, H], <= 0
                if real is not None:
                    beta, g = beta * real.float(), g * real.float()
                o = gated_delta_rule(q, k, v.view(B, T, H, V), g, beta)                  # [B, T, H, V], float32
                o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm_weight
            o = o * F.silu(self.g_proj(x).view(B, T, H, V))
            return self.o_proj(o.reshape(B, T, H * V))

    class GatedDeltaNetEncoder(nn.Module):
        """Pre-norm blocks: x + GDN(LN(x)), x + FFN(LN(x)) (FFN as in the Transformer encoder), final LN."""
        def __init__(self, width, layers=None):
            super().__init__()
            layers = config.te_layers if layers is None else layers
            self.mixers = nn.ModuleList(GatedDeltaNetLayer(width, config.num_heads) for _ in range(layers))
            self.mixer_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
            self.ffns = nn.ModuleList(nn.Sequential(nn.Linear(width, config.feedforward_dim), nn.GELU(), nn.Dropout(config.dropout),
                                                    nn.Linear(config.feedforward_dim, width)) for _ in range(layers))
            self.ffn_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
            self.dropout = nn.Dropout(config.dropout)
            self.norm = nn.LayerNorm(width)

        def forward(self, x, real=None):
            for mixer, mixer_norm, ffn, ffn_norm in zip(self.mixers, self.mixer_norms, self.ffns, self.ffn_norms):
                x = x + self.dropout(mixer(mixer_norm(x), real))
                x = x + self.dropout(ffn(ffn_norm(x)))
            return self.norm(x)

    def gated_delta_rule(q, k, v, g, beta):
        """o_t = S_t q_t with S_t = exp(g_t) S_{t-1} + beta_t (v_t - exp(g_t) S_{t-1} k_t) k_t^T (q already scaled).
        The chunked form (chunked_gated_delta_rule) unless GDN_IMPLEMENTATION says "fla" or "recurrent"."""
        implementation = GDN_IMPLEMENTATION or "chunked"
        if implementation == "fla":
            o, _ = _fla()(q, k, v, g, beta, scale=1.0)
            return o
        if implementation == "chunked":
            return chunked_gated_delta_rule(q, k, v, g, beta)
        state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
        decay, outputs = g.exp(), []
        for t in range(q.shape[1]):
            state = state * decay[:, t, :, None, None]
            update = (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)) * beta[:, t, :, None]
            state = state + k[:, t, :, :, None] * update[:, :, None, :]
            outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
        return torch.stack(outputs, dim=1)

    class AttentionTimePooling(nn.Module):
        def __init__(self, width):
            super().__init__()
            hidden = max(1, width // 2)
            self.score = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))

        def forward(self, x):
            weights = torch.softmax(self.score(x).squeeze(-1), dim=1)
            return (x * weights.unsqueeze(-1)).sum(dim=1)

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            variant = config.variant
            order = STAGES[variant]
            widths = {"te": config.te_width, "tcn": config.tcn_width, "gdn": config.te_width}
            self.order = order
            self.input_projection = nn.Linear(config.input_features, widths[order[0]])
            self.transformer = Encoder(config.te_width) if "te" in order else None
            self.gdn = GatedDeltaNetEncoder(config.te_width) if "gdn" in order else None
            self.tcn = TemporalConvNet(config.tcn_width, config.tcn_kernel_size, config.dilations(), config.dropout) if "tcn" in order else None
            self.bridge = (nn.Linear(widths[order[0]], widths[order[1]])
                           if len(order) >= 2 and widths[order[0]] != widths[order[1]] else None)
            self.bridge2 = (nn.Linear(widths[order[1]], widths[order[2]])
                            if len(order) == 3 and widths[order[1]] != widths[order[2]] else None)
            out = widths[order[-1]]
            self.pool = AttentionTimePooling(out) if variant == "tetcn_attention" else None
            self.classifier = nn.Linear(out, config.num_classes)

        def pooled(self, x):
            """The pooled representation [B, width] that feeds the classifier."""
            real = 1.0 - x[..., -1:] if config.pool == "masked_mean" else None  # Padding flag of anchored inputs.
            for position, part in enumerate(self.order):
                if position == 0:
                    x = self.input_projection(x)
                elif position == 1 and self.bridge is not None:
                    x = self.bridge(x)
                elif position == 2 and self.bridge2 is not None:
                    x = self.bridge2(x)
                if part == "te":
                    y = self.transformer(x, padding=(real[..., 0] < 0.5) if real is not None else None)
                elif part == "gdn":
                    y = self.gdn(x, real)
                else:
                    y = self.tcn(x)
                x = x + y if part in config.skips else y
            if real is not None:
                pooled = (x * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
            else:
                pooled = x.mean(dim=1) if self.pool is None else self.pool(x)
            return pooled

        def forward(self, x):
            return self.classifier(self.pooled(x))

        def lr_group_of(self, name):
            first = self.order[0]
            second = self.order[-1]
            label = {"te": "encoder", "tcn": "tcn", "gdn": "gdn"}
            if name.startswith("input_projection."):
                return label[first]
            if name.startswith("transformer."):
                return "encoder"
            if name.startswith("tcn."):
                return "tcn"
            if name.startswith("gdn."):
                return "gdn"
            if name.startswith("bridge2."):
                return label[self.order[2]]
            if name.startswith("bridge."):
                return label[self.order[1]]
            if name.startswith(("pool.", "classifier.")):
                return label[second]
            raise ValueError(f"Parameter without a learning-rate group: {name}")

    class LayerwiseEncoder(nn.Module):
        """The Transformer stage of Encoder (same layers, initialisation and final norm) run layer by layer, so
        an attention-residual layer can follow any of its layers."""
        def __init__(self, width):
            super().__init__()
            self.position = SinusoidalPositionalEncoding(width, max(4096, config.context)) if config.positions else None
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(d_model=width, nhead=config.num_heads, dim_feedforward=config.feedforward_dim,
                                           dropout=config.dropout, activation="gelu", batch_first=True, norm_first=False)
                for _ in range(config.te_layers))
            self.norm = nn.LayerNorm(width)
            for name, parameter in self.layers.named_parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
                elif name.endswith("bias"):
                    nn.init.zeros_(parameter)

        def forward(self, x, padding=None, after_layer=None):
            if self.position is not None:
                x = self.position(x)
            mask = None
            if config.causal:  # -inf above the diagonal: step t attends to steps <= t only.
                mask = causal_mask(x)
            for layer in self.layers:
                x = layer(x, src_mask=mask, src_key_padding_mask=padding, is_causal=mask is not None)
                if after_layer is not None:
                    x = after_layer(x)
            return self.norm(x)

    class InterleavedAttention(LayerwiseEncoder):
        """The Transformer layers of one interleaved repeat, run one at a time between its GDN groups: the same layers
        and initialisation as LayerwiseEncoder; positions (when on) are added on entry to each layer; `norm` closes
        the repeat after the attention residual."""
        def layer(self, index, x, padding=None):
            if self.position is not None:
                x = self.position(x)
            mask = None
            if config.causal:
                mask = causal_mask(x)
            return self.layers[index](x, src_mask=mask, src_key_padding_mask=padding, is_causal=mask is not None)

    class AttentionResidual(nn.Module):
        """Block attention residual (Kimi Team, "Attention Residuals", arXiv 2603.15031, Fig. 2 block_attn_res):
        h = sum_n softmax_n(w . RMSNorm(b_n)) b_n over the sources b_0..b_N, per sample and step, with one
        learned pseudo-query w (zero at the start: uniform weights) and one RMSNorm on the keys.
        Adaptation (user, Nov 12: "after every 3 Transformer layers add an attention residual layer"): the
        sources are b_0 = the projected input and the hidden state after each completed group of
        attnres_every TE layers (the current one last); the paper's sources are sums of layer outputs in a
        pure pre-norm residual stream, which these post-norm TE / TCN / GDN chains do not have."""
        def __init__(self, width):
            super().__init__()
            self.query = nn.Parameter(torch.zeros(width))
            self.key_weight = nn.Parameter(torch.ones(width))

        def forward(self, sources):
            if torch.is_autocast_enabled(sources[0].device.type):  # Dec 18 (bf16 check): one dtype for the stack (float32).
                sources = [source.float() for source in sources]
            values = torch.stack(sources)                                                  # [N+1, B, T, D]
            keys = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + 1e-6) * self.key_weight
            weights = torch.einsum("d,nbtd->nbt", self.query, keys).softmax(0)
            return torch.einsum("nbt,nbtd->btd", weights, values)

    class StackedClassifier(nn.Module):
        """Final-experiment form: the stage chain repeated config.repeats times at one shared width (no
        bridges), gdn_layers GDN layers per GDN stage, attention residuals after every attnres_every-th TE
        layer, and optional Fourier features of chosen inputs. Stage skips apply inside every repeat."""
        def __init__(self):
            super().__init__()
            self.config = config
            self.order = STAGES[config.variant]
            width = config.stage_width(self.order[0])
            extra = 2 * config.fourier_bands * len(config.fourier_features)
            if extra:
                self.register_buffer("fourier_index", torch.tensor(config.fourier_features), persistent=False)
                self.register_buffer("fourier_scale", math.pi * 2.0 ** torch.arange(config.fourier_bands), persistent=False)
            self.input_projection = nn.Linear(config.input_features + extra, width)
            make = {"te": lambda: LayerwiseEncoder(width),
                    "gdn": lambda: GatedDeltaNetEncoder(width, config.gdn_layers or config.te_layers),
                    "tcn": lambda: TemporalConvNet(width, config.tcn_kernel_size, config.dilations(), config.dropout)}
            self.interleaved = config.variant in INTERLEAVED
            if self.interleaved:  # Per repeat: te_layers GDN groups (each closed by its LayerNorm) and as many Transformer layers.
                per_group = config.gdn_layers // config.te_layers
                self.units = nn.ModuleList(nn.ModuleDict({
                    "gdn": nn.ModuleList(GatedDeltaNetEncoder(width, per_group) for _ in range(config.te_layers)),
                    "te": InterleavedAttention(width)}) for _ in range(config.repeats))
            else:
                self.units = nn.ModuleList(nn.ModuleDict({stage: make[stage]() for stage in self.order})
                                           for _ in range(config.repeats))
            self.attnres = nn.ModuleList(AttentionResidual(width) for _ in range(config.attnres_layers))
            self.classifier = nn.Linear(width, config.num_classes)
            self.stem = None
            if config.variant in STEM_VARIANTS:
                self.stem = nn.ModuleList(nn.ModuleDict({
                    "conv": nn.Conv1d(width, width, config.tcn_kernel_size, dilation=r, groups=width),
                    "norm": TimeStepLayerNorm(width)}) for r in config.dilations())
                self.stem_dilations = list(config.dilations())
                self.stem_dropout = nn.Dropout(config.dropout)

        def pooled(self, x):
            """The pooled representation [B, width] that feeds the classifier (per-step models: the last step)."""
            hidden, real = self.hidden(x)
            if config.per_step:
                return hidden[:, -1]
            if real is not None:
                return (hidden * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
            return hidden.mean(dim=1)

        def step_logits(self, x):
            """Logits at every step [B, T, classes] (per-step training)."""
            return self.classifier(self.hidden(x)[0])

        def hidden(self, x):
            """Hidden states [B, T, width] after the last stage, and the real-step mask (None unless masked_mean)."""
            real = 1.0 - x[..., -1:] if config.pool == "masked_mean" else None
            padding = (real[..., 0] < 0.5) if real is not None else None
            if config.fourier_features:
                angles = x[..., self.fourier_index, None] * self.fourier_scale.to(x.dtype)  # [B, T, n, bands]
                x = torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1)
            x = self.input_projection(x)
            projected, stem_out = x, None
            if self.stem is not None:  # Depthwise dilated causal stem with a skip around it (STEM_VARIANTS).
                y = x.transpose(1, 2)  # [B, D, T]
                for layer, r in zip(self.stem, self.stem_dilations):
                    y = F.pad(y, ((config.tcn_kernel_size - 1) * r, 0))
                    y = self.stem_dropout(torch.relu(layer["norm"](layer["conv"](y))))
                x = x + y.transpose(1, 2)
                stem_out = x
            if self.interleaved:
                # x = h + TE(h) after each GDN group (the skip of the GDN hybrids, here around each Transformer layer when
                # "te" is in skips); the attention residual mixes the projected input, the state after the last
                # Transformer layer of each earlier repeat and the states after this repeat's Transformer layers.
                embedding, ends = projected, []
                if config.attnres_final:
                    # Second design (user, Nov 25 ~6:15 PM PST): per repeat GDN group(s) -> Transformer layer (x = h + TE(h)
                    # with the skip), the repeat closed by its LayerNorm; after the last repeat ONE attention residual mixes
                    # the projected input and every layer's output: each GDN group's (h) and each repeat's closed state.
                    sources = [embedding] if stem_out is None else [embedding, stem_out]  # Stem model: + the stem's output.
                    for unit in self.units:
                        for group, mixers in enumerate(unit["gdn"]):
                            h = mixers(x, real)
                            y = unit["te"].layer(group, h, padding)
                            x = h + y if "te" in config.skips else y
                            sources.append(h)
                        x = unit["te"].norm(x)
                        sources.append(x)
                    return self.attnres[0](sources), real
                for index, unit in enumerate(self.units):
                    states = []
                    for group, mixers in enumerate(unit["gdn"]):
                        h = mixers(x, real)
                        y = unit["te"].layer(group, h, padding)
                        x = h + y if "te" in config.skips else y
                        states.append(x)
                    if config.attnres_every:
                        x = self.attnres[index]([embedding] + ends + states)
                    ends.append(states[-1])
                    x = unit["te"].norm(x)
                return x, real
            history, seen = [x], [0]

            def after_layer(h):
                seen[0] += 1
                if not config.attnres_every or seen[0] % config.attnres_every:
                    return h
                mixed = self.attnres[seen[0] // config.attnres_every - 1](history + [h])
                history.append(h)
                return mixed

            for unit in self.units:
                for position, stage in enumerate(self.order):
                    if stage == "te":
                        y = unit[stage](x, padding=padding, after_layer=after_layer)
                    elif stage == "gdn":
                        y = unit[stage](x, real)
                    else:
                        y = unit[stage](x)
                    x = x + y if position and stage in config.skips else y
            return x, real

        def forward(self, x):
            return self.classifier(self.pooled(x))

        def lr_group_of(self, name):
            label = {"te": "encoder", "tcn": "tcn", "gdn": "gdn"}
            if name.startswith("input_projection."):
                return label[self.order[0]]
            if name.startswith("units."):
                return label[name.split(".")[2]]
            if name.startswith(("stem.", "stem_dropout.")):
                return "tcn"
            if name.startswith("attnres."):
                return "encoder"
            if name.startswith("classifier."):
                return label[self.order[-1]]
            raise ValueError(f"Parameter without a learning-rate group: {name}")

    return StackedClassifier() if config.stacked else Classifier()


def count_parameters(config):
    return sum(p.numel() for p in build_model(config).parameters() if p.requires_grad)


def parameter_count_formula(config):
    """Closed-form parameter count (matches count_parameters; used to solve widths quickly)."""
    F_in, C, k = config.input_features, config.num_classes, config.tcn_kernel_size
    order = STAGES[config.variant]
    widths = {"te": config.te_width, "tcn": config.tcn_width, "gdn": config.te_width}
    first, out = widths[order[0]], widths[order[-1]]
    d, w, f, h, e = config.te_width, config.tcn_width, config.feedforward_dim, config.num_heads, GDN_EXPAND_V
    # One sum for both forms: an original model has 1 repeat, te_layers GDN layers and no Fourier inputs, attention
    # residuals or stem; a stacked model has one shared width, so no bridges, and no attention pooling.
    unit = stem = 0
    if "gdn" in order:
        mixer = 2 * d * d + 2 * e * d * d + 2 * d * h + 2 * h + (2 * d + e * d) * GDN_CONV + e * (d // h) + e * d * d
        # One closing LayerNorm per GDN stage; an interleaved repeat has te_layers GDN groups, each with its own.
        closing = config.te_layers if config.variant in INTERLEAVED else 1
        unit += (config.gdn_layers or config.te_layers) * (mixer + 4 * d + 2 * d * f + f + d) + closing * 2 * d
    if "te" in order:
        unit += config.te_layers * (4 * d * d + 4 * d + 2 * d * f + f + d + 4 * d) + 2 * d
    if config.variant in STEM_VARIANTS:  # Depthwise: k weights + 1 bias per channel and dilation, then a LayerNorm.
        stem = len(config.dilations()) * (k * first + first + 2 * first)
    elif "tcn" in order:
        unit += config.tcn_blocks * (2 * (w * w * k + w) + 4 * w)
    inputs = F_in + 2 * config.fourier_bands * len(config.fourier_features)
    total = inputs * first + first + stem + config.repeats * unit + 2 * first * config.attnres_layers
    for before, after in zip(order, order[1:]):  # Bridges.
        if widths[before] != widths[after]:
            total += widths[before] * widths[after] + widths[after]
    if config.variant == "tetcn_attention":
        h = max(1, out // 2)
        total += out * h + h + h + 1
    return total + out * C + C


def lr_parameter_groups(model, learning_rates):
    named = list(model.named_parameters())
    if set(learning_rates) == {"all"}:
        return [{"params": [p for _, p in named], "lr": float(learning_rates["all"]), "group": "all"}]
    groups = {}
    for name, parameter in named:
        groups.setdefault(model.lr_group_of(name), []).append(parameter)
    if set(groups) != set(learning_rates):
        raise ValueError(f"Learning rates {sorted(learning_rates)} do not match parameter groups {sorted(groups)}.")
    return [{"params": params, "lr": float(learning_rates[g]), "group": g} for g, params in groups.items()]
