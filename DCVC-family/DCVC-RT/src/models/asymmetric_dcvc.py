# Copyright (c) AsymmetricDCVC Refactoring based on DCVC-RT (Microsoft Corporation).
# Licensed under the MIT License.

"""Asymmetric Neural Video Codec (AsymmetricDCVC) built on top of DCVC-RT.

Decouples DCVC-RT into:
  1. EdgeEncoder: 0.5x channel-pruned encoder with DepthwiseSeparableConv2d
     replacing all standard 3x3 convolutions, plus a 1x1 output projection
     guaranteeing exact latent y shape (B, 128, H_pad // 16, W_pad // 16).
  2. CloudDecoder: Strictly frozen official pretrained DCVC-RT decoder &
     entropy model (100% bitstream-compatible with DCVC-RT), followed by a
     trainable RefinementNet (4x NAFBlock + global residual skip connection)
     to recover high-frequency details lost by the lightweight edge encoder.
"""

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

import src.layers.cuda_inference as _cuda_inf_mod
import src.layers.layers as _layers_mod
import src.models.image_model as _image_mod
import src.models.video_model as _video_mod
from src.layers.cuda_inference import (
    replicate_pad,
    round_and_to_int8,
)
from src.layers.layers import (
    DepthConvBlock,
    ResidualBlockWithStride2,
    SubpelConv2x,
    WSiLU,
    WSiLUChunkAdd,
)
from src.models.common_model import CompressionModel
from src.models.quant_crossplatform import (
    DeterministicBoundaryQuantizer,
    LSQConv2d,
    PureInt16Conv2d,
    apply_lsq_int8_qat,
)
from src.models.video_model import (
    DMC,
    Decoder,
    Encoder,
    FeatureExtractor,
    HyperDecoder,
    HyperEncoder,
    PriorFusion,
    ReconGeneration,
    RefFrame,
    SpatialPrior,
    extra_qp,
    g_ch_d,
    g_ch_recon,
    g_ch_src_d,
    g_ch_y,
    g_ch_z,
    qp_shift,
)


def set_customized_cuda_inference(enabled: bool) -> bool:
    """Toggle DCVC-RT custom inference-only CUDA kernels across all modules.

    DCVC-RT's custom C++/CUDA inference extension (`DepthConvProxy`,
    `SubpelConv2xProxy`, etc.) enforces `B == 1`, has no autograd backward
    support, and does not support `bfloat16` training. Disabling it cleanly
    falls back to exact PyTorch ops while keeping rANS `EntropyCoder` active.

    Returns:
        Previous state of `CUSTOMIZED_CUDA_INFERENCE`.
    """
    prev = _cuda_inf_mod.CUSTOMIZED_CUDA_INFERENCE
    _cuda_inf_mod.CUSTOMIZED_CUDA_INFERENCE = enabled
    _layers_mod.CUSTOMIZED_CUDA_INFERENCE = enabled
    _video_mod.CUSTOMIZED_CUDA_INFERENCE = enabled
    _image_mod.CUSTOMIZED_CUDA_INFERENCE = enabled
    return prev


@contextmanager
def torch_ops_context():
    """Temporarily force pure PyTorch execution for autograd/bf16/batched ops."""
    prev = set_customized_cuda_inference(False)
    try:
        yield
    finally:
        set_customized_cuda_inference(prev)


def _select_q_param(
    q_table: torch.Tensor,
    qp: Union[int, torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Index per-QP scaling table for either scalar int or batched (B,) tensor."""
    if isinstance(qp, int):
        q = q_table[qp : qp + 1]
    elif isinstance(qp, torch.Tensor):
        qp_idx = qp.to(device=q_table.device, dtype=torch.long).reshape(-1)
        if qp_idx.numel() == 1 and batch_size > 1:
            q = q_table[qp_idx].expand(batch_size, -1, -1, -1)
        else:
            q = q_table[qp_idx]
    else:
        raise TypeError(f"Unsupported qp type: {type(qp)}")
    return q.to(device=device, dtype=dtype)


def _qp_to_index_tensor(
    qp: Union[int, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert scalar or tensor QP into a (B,) int64 tensor for BitEstimator."""
    if isinstance(qp, int):
        return torch.full((batch_size,), qp, dtype=torch.long, device=device)
    qp_t = qp.to(device=device, dtype=torch.long).reshape(-1)
    if qp_t.numel() == 1 and batch_size > 1:
        qp_t = qp_t.expand(batch_size)
    return qp_t


def _ste_round_clamp(x: torch.Tensor, min_val: float = -128.0, max_val: float = 127.0) -> torch.Tensor:
    """Straight-through estimator for rounded and int8-clamped quantization."""
    q = torch.clamp(torch.round(x), min_val, max_val)
    return (q - x).detach() + x


# ---------------------------------------------------------------------------
# Lightweight Edge Building Blocks (0.5x Pruned + Depthwise Separable Conv)
# ---------------------------------------------------------------------------


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise Separable 2D Convolution: 3x3 Depthwise Conv -> 1x1 Pointwise Conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class LightweightDepthConvBlock(nn.Module):
    """Lightweight replacement for DCVC-RT `DepthConvBlock` used in `EdgeEncoder`.

    Uses `DepthwiseSeparableConv2d` for spatial 3x3 mixing and operates at
    pruned channel width (`out_ch = C // 2`, with bottleneck/FFN scaled down
    by 50% relative to the original 256-channel block).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        shortcut: bool = False,
        force_adaptor: bool = False,
        dilation: int = 1,
    ):
        super().__init__()
        self.adaptor = None
        if in_ch != out_ch or force_adaptor:
            self.adaptor = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.shortcut = shortcut
        self.dc = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            WSiLU(),
            DepthwiseSeparableConv2d(
                out_ch, out_ch, kernel_size=3, stride=1, padding=dilation, dilation=dilation
            ),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(out_ch, out_ch * 4, kernel_size=1),
            WSiLUChunkAdd(),
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adaptor is not None:
            x = self.adaptor(x)
        out = self.dc(x) + x
        out = self.ffn(out) + out
        if self.shortcut:
            out = out + x
        return out


class PretrainedPrunedFeatureExtractor(nn.Module):
    """v.8: 256-ch Pretrained-Subspace Structured-Depth FeatureExtractor.

    Uses official DCVC-RT `DepthConvBlock(256, 256)` initialized directly from
    pretrained `DMC.feature_extractor.conv1[:part1_blocks]` and `conv2[:part2_blocks]`.
    Keeps exact 256-ch temporal representation space (`ctx_t` & `ctx` require zero
    channel-projection bottleneck) while cutting `conv2` depth by 50% (-34.4 GMACs).
    """

    def __init__(
        self,
        ch_d: int = g_ch_d,
        part1_blocks: int = 2,
        part2_blocks: int = 2,
    ):
        super().__init__()
        self.ch_d = ch_d
        self.part1_blocks = max(1, int(part1_blocks))
        self.part2_blocks = max(1, int(part2_blocks))
        self.conv1 = nn.Sequential(*[DepthConvBlock(ch_d, ch_d) for _ in range(self.part1_blocks)])
        self.conv2 = nn.Sequential(*[DepthConvBlock(ch_d, ch_d) for _ in range(self.part2_blocks)])

    def forward(self, x: torch.Tensor, quant: Optional[torch.Tensor] = None) -> torch.Tensor:
        x1 = self.conv1(x)
        return self.conv2(x1)

    def forward_with_ctx_t(
        self, x: torch.Tensor, quant: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of official DCVC-RT `FeatureExtractor` (conv2 consumes pre-quant x1)."""
        x1 = self.conv1(x)
        ctx_t = x1 * quant if quant is not None else x1
        ctx = self.conv2(x1)
        return ctx, ctx_t


class PretrainedPrunedStateDecoder(nn.Module):
    """v.8 / v.8.1: 256-ch Pretrained-Subspace Edge State Decoder.

    v.8: `num_blocks=1` (~33.2 GMACs vs 67.6G Official 3-blk).
    v.8.1: `num_blocks=2` (~50.4 GMACs) + `gated_memory=True` Bounded Convex Memory Gate
           `h_t = (1 - g) * prev_state + g * cand` (`g = hardsigmoid(...) in [0, 1]`,
           bias=+1.5 warm-start + Pure-INT16 exact integer convex blend -> mathematically
           impossible to overflow INT16 when combined with --int16_range_reg!).
    """

    def __init__(
        self,
        ch_y: int = g_ch_y,
        ch_d: int = g_ch_d,
        num_blocks: int = 1,
        num_qp: int = 72,
        gated_memory: bool = False,
    ):
        super().__init__()
        self.num_blocks = max(1, int(num_blocks))
        self.ch_d = ch_d
        self.gated_memory = bool(gated_memory)
        self.up = SubpelConv2x(ch_y, ch_d, kernel_size=3, padding=1)
        blocks = [DepthConvBlock(ch_d * 2, ch_d)]
        for _ in range(self.num_blocks - 1):
            blocks.append(DepthConvBlock(ch_d, ch_d))
        self.conv1 = nn.Sequential(*blocks)
        self.conv2 = nn.Conv2d(ch_d, ch_d, kernel_size=1)
        self.q_light_dec = nn.Parameter(torch.ones((num_qp, ch_d, 1, 1)))
        if self.gated_memory:
            self.gate_conv: Optional[nn.Module] = nn.Conv2d(ch_d * 2, ch_d, kernel_size=1)
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.constant_(self.gate_conv.bias, 1.5)
        else:
            self.gate_conv = None

    def forward(
        self,
        y_hat: torch.Tensor,
        ctx_edge: torch.Tensor,
        qp: Optional[Union[int, torch.Tensor]] = None,
        prev_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        up_feat = self.up(y_hat)
        cat_in = torch.cat((up_feat, ctx_edge), dim=1)
        out = self.conv1(cat_in)
        out = self.conv2(out)
        if qp is not None:
            q_scale = _select_q_param(self.q_light_dec, qp, out.shape[0], out.device, out.dtype)
            out = out * q_scale
        if self.gate_conv is not None and prev_state is not None:
            gate_raw = self.gate_conv(cat_in)
            if isinstance(self.gate_conv, PureInt16Conv2d):
                k_a = float(self.gate_conv.k_a)
                g_int = torch.clamp(torch.round(F.hardsigmoid(gate_raw.double()) * k_a), 0.0, k_a)
                p_int = torch.clamp(torch.round(prev_state.double() * k_a), -32767.0, 32767.0)
                c_int = torch.clamp(torch.round(out.double() * k_a), -32767.0, 32767.0)
                mix_int = torch.floor(((k_a - g_int) * p_int + g_int * c_int + (k_a // 2)) / k_a)
                out = (torch.clamp(mix_int, -32767.0, 32767.0) / k_a).to(dtype=out.dtype)
            else:
                g = F.hardsigmoid(gate_raw)
                out = (1.0 - g) * prev_state.to(dtype=out.dtype) + g * out
        return out


class EdgeFeatureExtractor(nn.Module):
    """0.5x channel-pruned mirror of DCVC-RT `FeatureExtractor` (256 -> 128)."""

    def __init__(
        self,
        ch_d: int = g_ch_d // 2,
        part1_blocks: int = 2,
        part2_blocks: int = 4,
        dilated: bool = False,
    ):
        super().__init__()
        self.ch_d = ch_d
        self.part1_blocks = max(2, int(part1_blocks))
        self.part2_blocks = max(1, int(part2_blocks))
        self.dilated = bool(dilated)
        self.conv1 = nn.Sequential(
            *[LightweightDepthConvBlock(ch_d, ch_d) for _ in range(self.part1_blocks)]
        )
        self.conv2 = nn.Sequential(
            *[
                LightweightDepthConvBlock(
                    ch_d,
                    ch_d,
                    dilation=(2 if (self.dilated and (i % 2 == 1)) else 1),
                )
                for i in range(self.part2_blocks)
            ]
        )

    def forward(self, x: torch.Tensor, quant: Optional[torch.Tensor] = None) -> torch.Tensor:
        x1 = self.conv1(x)
        if quant is not None:
            x1 = x1 * quant
        ctx = self.conv2(x1)
        return ctx

    def forward_with_ctx_t(
        self, x: torch.Tensor, quant: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return both `(ctx, ctx_t_edge)` mirroring DCVC-RT `FeatureExtractor`."""
        x1 = self.conv1(x)
        ctx_t_edge = x1 * quant if quant is not None else x1
        ctx = self.conv2(ctx_t_edge)
        return ctx, ctx_t_edge


class EdgeLightStateUpdater(nn.Module):
    """Lightweight 128-ch DSC state updater replacing heavy 256-ch CloudDecoder loop on Edge (v.3-v.6).

    v.3: `num_blocks=1` (~10.2 GMACs).
    v.3.1: `num_blocks=3` + QP-conditioned `q_light_dec` + 1x1 out_conv (~22 GMACs).
    v.6: `gated_memory=True` adds MLVC-inspired hardware-friendly hard-sigmoid gated residual
         memory `h_t = (1 - g) * h_{t-1} + g * cand` (exact identity preservation on static
         backgrounds across 96+ frames, 100% Pure-INT16 cross-platform deterministic).
    """

    def __init__(
        self,
        ch_y: int = g_ch_y,
        ch_d_edge: int = g_ch_d // 2,
        num_blocks: int = 1,
        num_qp: int = 72,
        gated_memory: bool = False,
    ):
        super().__init__()
        self.num_blocks = max(1, int(num_blocks))
        self.ch_d_edge = ch_d_edge
        self.gated_memory = bool(gated_memory)
        self.up = SubpelConv2x(ch_y, ch_d_edge, kernel_size=3, padding=1)
        if self.num_blocks == 1:
            self.fuse = LightweightDepthConvBlock(ch_d_edge * 2, ch_d_edge)
            self.out_conv = None
            self.q_light_dec = None
        else:
            blocks = [LightweightDepthConvBlock(ch_d_edge * 2, ch_d_edge)]
            for _ in range(self.num_blocks - 1):
                blocks.append(LightweightDepthConvBlock(ch_d_edge, ch_d_edge))
            self.fuse = nn.Sequential(*blocks)
            self.out_conv = nn.Conv2d(ch_d_edge, ch_d_edge, kernel_size=1)
            self.q_light_dec = nn.Parameter(torch.ones((num_qp, ch_d_edge, 1, 1)))
        if self.gated_memory:
            self.gate_conv: Optional[nn.Module] = nn.Conv2d(ch_d_edge * 2, ch_d_edge, kernel_size=1)
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.constant_(self.gate_conv.bias, -1.5)
        else:
            self.gate_conv = None

    def forward(
        self,
        y_hat: torch.Tensor,
        ctx_edge: torch.Tensor,
        qp: Optional[Union[int, torch.Tensor]] = None,
        prev_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        up_feat = self.up(y_hat)
        cat_in = torch.cat((up_feat, ctx_edge), dim=1)
        out = self.fuse(cat_in)
        if self.out_conv is not None:
            out = self.out_conv(out)
        if self.q_light_dec is not None and qp is not None:
            q_scale = _select_q_param(self.q_light_dec, qp, out.shape[0], out.device, out.dtype)
            out = out * q_scale
        if self.gate_conv is not None and prev_state is not None:
            gate_raw = self.gate_conv(cat_in)
            if isinstance(self.gate_conv, PureInt16Conv2d):
                k_a = float(self.gate_conv.k_a)
                g_int = torch.clamp(torch.round(F.hardsigmoid(gate_raw.double()) * k_a), 0.0, k_a)
                p_int = torch.clamp(torch.round(prev_state.double() * k_a), -32767.0, 32767.0)
                c_int = torch.clamp(torch.round(out.double() * k_a), -32767.0, 32767.0)
                mix_int = torch.floor(((k_a - g_int) * p_int + g_int * c_int + (k_a // 2)) / k_a)
                out = (torch.clamp(mix_int, -32767.0, 32767.0) / k_a).to(dtype=out.dtype)
            else:
                g = F.hardsigmoid(gate_raw)
                out = (1.0 - g) * prev_state.to(dtype=out.dtype) + g * out
        return out


class EdgeContextualEncoder(nn.Module):
    """0.5x channel-pruned + DSC mirror of DCVC-RT `Encoder`.

    Internal channels are halved (`g_ch_d -> g_ch_d // 2 = 128`,
    `g_ch_y -> g_ch_y // 2 = 64`), all 3x3 convolutions are replaced with
    `DepthwiseSeparableConv2d`, and a final `1x1` projection (`out_proj`)
    restores the exact original latent dimension `g_ch_y = 128`.
    """

    def __init__(
        self,
        ch_src: int = g_ch_src_d,
        ch_d: int = g_ch_d // 2,
        ch_y_mid: int = g_ch_y // 2,
        ch_y_out: int = g_ch_y,
    ):
        super().__init__()
        self.ch_d = ch_d
        self.ch_y_mid = ch_y_mid
        self.ch_y_out = ch_y_out

        self.conv1 = nn.Conv2d(ch_src, ch_d, kernel_size=1)
        self.conv2 = nn.Sequential(
            LightweightDepthConvBlock(ch_d * 2, ch_d),
            LightweightDepthConvBlock(ch_d, ch_d),
        )
        self.conv3 = LightweightDepthConvBlock(ch_d, ch_d)
        # Replace original standard 3x3 stride-2 Conv2d with DepthwiseSeparableConv2d
        self.down = DepthwiseSeparableConv2d(ch_d, ch_y_mid, kernel_size=3, stride=2, padding=1)
        # 1x1 projection restoring exact original latent y channel count (g_ch_y = 128)
        self.out_proj = nn.Conv2d(ch_y_mid, ch_y_out, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        quant_step: torch.Tensor,
    ) -> torch.Tensor:
        feature = F.pixel_unshuffle(x, 8)
        feature = self.conv1(feature)
        feature = self.conv2(torch.cat((feature, ctx), dim=1))
        feature = self.conv3(feature)
        feature = feature * quant_step
        feature = self.down(feature)
        y = self.out_proj(feature)
        return y


class EdgeEncoder(nn.Module):
    """Decoupled lightweight Edge Encoder for AsymmetricDCVC.

    Encapsulates `feature_adaptor_i`, `feature_adaptor_p`,
    `feature_extractor` (`EdgeFeatureExtractor`), and `encoder`
    (`EdgeContextualEncoder`), all operating at 0.5x channel width with
    `DepthwiseSeparableConv2d`.

    Output latent `y` has shape `(B, 128, H_pad // 16, W_pad // 16)`,
    100% identical to official DCVC-RT `DMC.encoder`.
    """

    def __init__(
        self,
        channel_scale: float = 0.5,
        y_mid_channels: Optional[int] = None,
        light_dpb: bool = False,
        light_updater_blocks: int = 1,
        fe_part1_blocks: int = 2,
        fe_part2_blocks: int = 4,
        pretrained_edge_enc: bool = False,
        gated_light_dpb: bool = False,
        dilated_edge_fe: bool = False,
        pretrained_edge_loop: bool = False,
    ):
        super().__init__()
        self.pretrained_edge_loop = bool(pretrained_edge_loop)
        if self.pretrained_edge_loop:
            channel_scale = 1.0
            pretrained_edge_enc = True
            light_dpb = True
        ch_d_edge = max(16, int(round(g_ch_d * channel_scale)))
        ch_y_mid = (
            int(y_mid_channels)
            if (y_mid_channels is not None and y_mid_channels > 0)
            else max(16, int(round(g_ch_y * channel_scale)))
        )
        self.ch_d_edge = ch_d_edge
        self.ch_y_mid = g_ch_y if pretrained_edge_enc else ch_y_mid
        self.ch_y_out = g_ch_y
        self.light_dpb = bool(light_dpb)
        self.light_updater_blocks = max(1, int(light_updater_blocks))
        self.fe_part1_blocks = max(1 if self.pretrained_edge_loop else 2, int(fe_part1_blocks))
        self.fe_part2_blocks = max(1, int(fe_part2_blocks))
        self.pretrained_edge_enc = bool(pretrained_edge_enc)
        self.gated_light_dpb = bool(gated_light_dpb)
        self.dilated_edge_fe = bool(dilated_edge_fe)
        self._last_base_state: Optional[torch.Tensor] = None
        self.num_qp = CompressionModel.get_qp_num() + extra_qp

        if self.pretrained_edge_loop:
            # v.8: Full 256-ch Pretrained-Subspace Structured-Depth Edge Loop
            self.feature_adaptor_i = DepthConvBlock(g_ch_src_d, g_ch_d)
            self.feature_adaptor_p = nn.Conv2d(g_ch_d, g_ch_d, kernel_size=1)
            self.feature_extractor = PretrainedPrunedFeatureExtractor(
                ch_d=g_ch_d,
                part1_blocks=self.fe_part1_blocks,
                part2_blocks=self.fe_part2_blocks,
            )
            self.encoder = Encoder()
            self.ctx_up: Optional[nn.Module] = None
            self.q_encoder = nn.Parameter(torch.ones((self.num_qp, g_ch_d, 1, 1)))
            self.q_feature = nn.Parameter(torch.ones((self.num_qp, g_ch_d, 1, 1)))
            self.ctx_t_proj = None
            self.light_updater = PretrainedPrunedStateDecoder(
                ch_y=g_ch_y,
                ch_d=g_ch_d,
                num_blocks=self.light_updater_blocks,
                num_qp=self.num_qp,
                gated_memory=self.gated_light_dpb,
            )
        else:
            self.feature_adaptor_i = LightweightDepthConvBlock(g_ch_src_d, ch_d_edge)
            # v.3+ light_dpb consumes Edge's own 128-ch light state; v.1/v.2 consume Cloud's 256-ch feature
            in_p_ch = ch_d_edge if self.light_dpb else g_ch_d
            self.feature_adaptor_p = nn.Conv2d(in_p_ch, ch_d_edge, kernel_size=1)
            self.feature_extractor = EdgeFeatureExtractor(
                ch_d=ch_d_edge,
                part1_blocks=self.fe_part1_blocks,
                part2_blocks=self.fe_part2_blocks,
                dilated=self.dilated_edge_fe,
            )

            if self.pretrained_edge_enc:
                # v.5: Full pretrained DCVC-RT 256-ch Encoder (only 59.85 GMACs!) + 1x1 ctx lift (1.07G)
                self.encoder = Encoder()
                self.ctx_up = nn.Conv2d(ch_d_edge, g_ch_d, kernel_size=1)
                self.q_encoder = nn.Parameter(torch.ones((self.num_qp, g_ch_d, 1, 1)))
            else:
                self.encoder = EdgeContextualEncoder(
                    ch_src=g_ch_src_d,
                    ch_d=ch_d_edge,
                    ch_y_mid=ch_y_mid,
                    ch_y_out=g_ch_y,
                )
                self.ctx_up = None
                self.q_encoder = nn.Parameter(torch.ones((self.num_qp, ch_d_edge, 1, 1)))

            self.q_feature = nn.Parameter(torch.ones((self.num_qp, ch_d_edge, 1, 1)))

            if self.light_dpb:
                if self.light_updater_blocks > 1:
                    self.ctx_t_proj = nn.Sequential(
                        LightweightDepthConvBlock(ch_d_edge, ch_d_edge),
                        nn.Conv2d(ch_d_edge, g_ch_d, kernel_size=1),
                    )
                else:
                    self.ctx_t_proj = nn.Conv2d(ch_d_edge, g_ch_d, kernel_size=1)
                self.light_updater = EdgeLightStateUpdater(
                    ch_y=g_ch_y,
                    ch_d_edge=ch_d_edge,
                    num_blocks=self.light_updater_blocks,
                    num_qp=self.num_qp,
                    gated_memory=self.gated_light_dpb,
                )
            else:
                self.ctx_t_proj = None
                self.light_updater = None

    def extract_light_context(
        self,
        ref_frame: Optional[torch.Tensor],
        ref_feature: Optional[torch.Tensor],
        qp: Union[int, torch.Tensor],
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract Edge temporal context `(ctx_edge, ctx_t_light)` for v.3-v.8 `light_dpb`."""
        assert self.light_dpb
        if ref_feature is not None:
            B = ref_feature.shape[0]
            device = ref_feature.device
            base_state = ref_feature.to(dtype=dtype)
            feat = self.feature_adaptor_p(base_state)
        elif ref_frame is not None:
            B = ref_frame.shape[0]
            device = ref_frame.device
            feat = self.feature_adaptor_i(F.pixel_unshuffle(ref_frame.to(dtype=dtype), 8))
            base_state = feat
        else:
            raise ValueError("Either ref_frame or ref_feature must be provided.")
        self._last_base_state = base_state
        q_feat = _select_q_param(self.q_feature, qp, B, device, dtype)
        ctx_edge, ctx_t_edge = self.feature_extractor.forward_with_ctx_t(feat, q_feat)
        ctx_t_light = self.ctx_t_proj(ctx_t_edge) if self.ctx_t_proj is not None else ctx_t_edge
        return ctx_edge, ctx_t_light

    def update_light_state(
        self,
        y_hat: torch.Tensor,
        ctx_edge: torch.Tensor,
        qp: Optional[Union[int, torch.Tensor]] = None,
        prev_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute next lightweight Edge DPB state `(B, ch_d_edge, H/8, W/8)`."""
        assert self.light_dpb and self.light_updater is not None
        base = prev_state if prev_state is not None else self._last_base_state
        self._last_base_state = None
        return self.light_updater(y_hat, ctx_edge, qp=qp, prev_state=base)

    def set_light_loop_dtype(self, dtype: torch.dtype) -> None:
        """Keep shared light-loop submodules in a deterministic dtype (float32) for rANS sync."""
        self.feature_adaptor_i.to(dtype=dtype)
        self.feature_adaptor_p.to(dtype=dtype)
        self.feature_extractor.to(dtype=dtype)
        self.q_feature.data = self.q_feature.data.to(dtype=dtype)
        if self.ctx_t_proj is not None:
            self.ctx_t_proj.to(dtype=dtype)
        if self.light_updater is not None:
            self.light_updater.to(dtype=dtype)

    @torch.no_grad()
    def init_qp_from_pretrained_dmc(self, dmc_state_dict: Dict[str, torch.Tensor]) -> None:
        """Warm-start QP scaling curves (and full 256-ch DMC.encoder in v.5 / Edge loop in v.8) from pretrained DCVC-RT."""
        if self.pretrained_edge_loop:
            def _load_prefix(mod: nn.Module, prefix: str) -> None:
                sub = {k[len(prefix) :]: v for k, v in dmc_state_dict.items() if k.startswith(prefix)}
                cur = mod.state_dict()
                matched = {k: v for k, v in sub.items() if k in cur and cur[k].shape == v.shape}
                mod.load_state_dict(matched, strict=False)

            _load_prefix(self.feature_adaptor_i, "feature_adaptor_i.")
            _load_prefix(self.feature_adaptor_p, "feature_adaptor_p.")
            _load_prefix(self.feature_extractor, "feature_extractor.")
            if self.light_updater is not None:
                _load_prefix(self.light_updater, "decoder.")

        if self.pretrained_edge_enc:
            enc_sd = {
                k[len("encoder.") :]: v
                for k, v in dmc_state_dict.items()
                if k.startswith("encoder.")
            }
            if enc_sd:
                incompat = self.encoder.load_state_dict(enc_sd, strict=False)
                bad_missing = [
                    k for k in incompat.missing_keys
                    if ".weight_quant." not in k and ".act_quant." not in k
                ]
                if bad_missing or incompat.unexpected_keys:
                    raise RuntimeError(
                        f"Unexpected state_dict mismatch loading pretrained encoder: "
                        f"missing={bad_missing}, unexpected={incompat.unexpected_keys}"
                    )
                for m in self.encoder.modules():
                    if isinstance(m, LSQConv2d):
                        m.weight_quant.init_from_tensor(m.weight)
            if "q_encoder" in dmc_state_dict:
                self.q_encoder.data.copy_(dmc_state_dict["q_encoder"].to(self.q_encoder.dtype))
        elif "q_encoder" in dmc_state_dict:
            src_q = dmc_state_dict["q_encoder"].float()
            # Average adjacent channel pairs when halving 256 -> 128
            if src_q.shape[1] == self.ch_d_edge * 2:
                init_q = 0.5 * (src_q[:, 0::2] + src_q[:, 1::2])
            else:
                init_q = src_q[:, : self.ch_d_edge]
            self.q_encoder.data.copy_(init_q.to(self.q_encoder.dtype))

        if "q_feature" in dmc_state_dict:
            src_qf = dmc_state_dict["q_feature"].float()
            if src_qf.shape[1] == self.ch_d_edge * 2:
                init_qf = 0.5 * (src_qf[:, 0::2] + src_qf[:, 1::2])
            else:
                init_qf = src_qf[:, : self.ch_d_edge]
            self.q_feature.data.copy_(init_qf.to(self.q_feature.dtype))

        if (
            self.light_updater is not None
            and getattr(self.light_updater, "q_light_dec", None) is not None
            and "q_decoder" in dmc_state_dict
        ):
            src_qd = dmc_state_dict["q_decoder"].float()
            if src_qd.shape[1] == self.ch_d_edge * 2:
                init_qd = 0.5 * (src_qd[:, 0::2] + src_qd[:, 1::2])
            else:
                init_qd = src_qd[:, : self.ch_d_edge]
            self.light_updater.q_light_dec.data.copy_(init_qd.to(self.light_updater.q_light_dec.dtype))

    def forward(
        self,
        x: torch.Tensor,
        ref_frame: Optional[torch.Tensor] = None,
        ref_feature: Optional[torch.Tensor] = None,
        qp: Union[int, torch.Tensor] = 32,
    ) -> torch.Tensor:
        """Encode current frame `x` into latent tensor `y`.

        Args:
            x: Current frame `(B, 3, H, W)` in `[0, 1]` (padded to multiple of 16).
            ref_frame: Reference reconstructed frame `(B, 3, H, W)` if `ref_feature` is None.
            ref_feature: Reference decoder feature `(B, 256, H//8, W//8)` from DPB.
            qp: Quantization parameter `int` in `[0, 71]` or `(B,)` tensor.

        Returns:
            Latent `y` of shape `(B, 128, H // 16, W // 16)`.
        """
        B = x.shape[0]
        q_enc = _select_q_param(self.q_encoder, qp, B, x.device, x.dtype)
        q_feat = _select_q_param(self.q_feature, qp, B, x.device, x.dtype)

        if ref_feature is not None:
            feat = self.feature_adaptor_p(ref_feature.to(dtype=x.dtype))
        else:
            if ref_frame is None:
                ref_frame = x
            feat = self.feature_adaptor_i(F.pixel_unshuffle(ref_frame.to(dtype=x.dtype), 8))

        ctx = self.feature_extractor(feat, q_feat)
        if self.ctx_up is not None:
            ctx = self.ctx_up(ctx)
        y = self.encoder(x, ctx, q_enc)
        return y


# ---------------------------------------------------------------------------
# Cloud Post-Decoding Refinement Network (4x NAFBlock + Global Residual Skip)
# ---------------------------------------------------------------------------


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for (N, C, H, W) tensors, stable under bf16/fp16."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        mean = x_f32.mean(dim=1, keepdim=True)
        var = (x_f32 - mean).pow(2).mean(dim=1, keepdim=True)
        normed = (x_f32 - mean) * torch.rsqrt(var + self.eps)
        out = normed.to(orig_dtype)
        return out * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    """Elementwise gated activation from NAFNet."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Nonlinear Activation Free Block (NAFNet, ECCV 2022) for detail restoration."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        init_scale: float = 0.1,
    ):
        super().__init__()
        dw_ch = channels * dw_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        # Simplified Channel Attention (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, bias=True)

        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        x = x + y * self.beta

        y = self.norm2(x)
        y = self.conv4(y)
        y = self.sg(y)
        y = self.conv5(y)
        return x + y * self.gamma


class RefinementNet(nn.Module):
    """Trainable post-decoding detail refinement network with global residual skip.

    `out = decoded_frame + refine(decoded_frame)`
    """

    def __init__(
        self,
        in_channels: int = 3,
        mid_channels: int = 32,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.intro = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[NAFBlock(mid_channels) for _ in range(num_blocks)])
        self.outro = nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1)

        # Near-identity initialization: starts virtually identical to frozen decoder
        # while allowing non-zero gradients to reach all blocks on step 1.
        nn.init.normal_(self.outro.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.outro.bias)

    def forward(self, decoded_frame: torch.Tensor) -> torch.Tensor:
        feat = self.intro(decoded_frame)
        feat = self.blocks(feat)
        residual = self.outro(feat)
        return decoded_frame + residual


class QPFeatureRefinementNet(nn.Module):
    """QP-Conditioned Feature-Domain Refinement at 1/8 resolution (v.2+).

    Operates on 256-ch decoder features `(B, 256, H/8, W/8)` right before
    `ReconGeneration` (64x fewer pixels than 1080p pixel-space RefinementNet),
    using QP-conditioned FiLM modulation + NAFBlocks + residual skip.
    """

    def __init__(
        self,
        in_channels: int = g_ch_d,
        mid_channels: int = 128,
        num_blocks: int = 4,
        num_qp: int = 72,
    ):
        super().__init__()
        self.qp_embed = nn.Embedding(num_qp, mid_channels * 2)
        nn.init.zeros_(self.qp_embed.weight)
        self.intro = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.blocks = nn.Sequential(*[NAFBlock(mid_channels) for _ in range(num_blocks)])
        self.outro = nn.Conv2d(mid_channels, in_channels, kernel_size=1)

        # Near-identity init so Stage 1 / Step 1 starts cleanly at pretrained decoder output
        nn.init.normal_(self.outro.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.outro.bias)

    def forward(self, feat: torch.Tensor, qp: Union[int, torch.Tensor]) -> torch.Tensor:
        B = feat.shape[0]
        qp_idx = _qp_to_index_tensor(qp, B, feat.device).clamp(0, self.qp_embed.num_embeddings - 1)
        gamma_beta = self.qp_embed(qp_idx).to(dtype=feat.dtype).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)

        h = self.intro(feat)
        h = h * (1.0 + gamma) + beta
        h = self.blocks(h)
        return feat + self.outro(h)


class WindowCrossAttention2d(nn.Module):
    """4x4 Window Cross-Attention (WCA-4, Effortless Cross-Platform Tab. 3) at 1/8 resolution.

    Queries come from current Cloud decoder features; Keys/Values come from the
    previous Cloud frame's high-capacity features to mine multi-frame details
    strictly on the Cloud GPU (0 Edge MACs).
    """

    def __init__(self, dim: int = 192, window_size: int = 4, num_heads: int = 6):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.ws = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm_q = LayerNorm2d(dim)
        self.norm_kv = LayerNorm2d(dim)
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.kv_proj = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def forward(self, curr: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        B, C, H, W = curr.shape
        ws = self.ws
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws

        q_in = self.q_proj(self.norm_q(curr))
        kv_in = self.kv_proj(self.norm_kv(prev))
        if pad_h > 0 or pad_w > 0:
            q_in = F.pad(q_in, (0, pad_w, 0, pad_h), mode="replicate")
            kv_in = F.pad(kv_in, (0, pad_w, 0, pad_h), mode="replicate")

        Hp, Wp = q_in.shape[-2], q_in.shape[-1]
        nh, nw = Hp // ws, Wp // ws
        k_in, v_in = kv_in.chunk(2, dim=1)

        def _win_part(t: torch.Tensor) -> torch.Tensor:
            # (B, C, nh*ws, nw*ws) -> (B*nh*nw, num_heads, ws*ws, head_dim)
            t = t.view(B, self.num_heads, self.head_dim, nh, ws, nw, ws)
            t = t.permute(0, 3, 5, 1, 4, 6, 2).contiguous()
            return t.view(B * nh * nw, self.num_heads, ws * ws, self.head_dim)

        q = _win_part(q_in)
        k = _win_part(k_in)
        v = _win_part(v_in)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.view(B, nh, nw, self.num_heads, ws, ws, self.head_dim)
        attn = attn.permute(0, 3, 6, 1, 4, 2, 5).contiguous().view(B, C, Hp, Wp)
        if pad_h > 0 or pad_w > 0:
            attn = attn[:, :, :H, :W]
        return curr + self.out_proj(attn) * self.alpha


class CloudWCARefinementNet(nn.Module):
    """Cloud-Heavy Multi-Frame WCA-4 + Expanded QP-FiLM Synthesis Network (v.3, 0 Edge MACs).

    Combines:
      - Multi-frame 4x4 Window Cross-Attention (`WCA-4`) between current and previous
        Cloud decoder features at 1/8 resolution.
      - Expanded 192-ch x 6 NAFBlocks with QP FiLM conditioning (`DCVC-RT-Large` capacity shift).
    """

    def __init__(
        self,
        in_channels: int = g_ch_d,
        mid_channels: int = 192,
        num_blocks: int = 6,
        window_size: int = 4,
        num_heads: int = 6,
        num_qp: int = 72,
    ):
        super().__init__()
        self.qp_embed = nn.Embedding(num_qp, mid_channels * 2)
        nn.init.zeros_(self.qp_embed.weight)
        self.intro_curr = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.intro_prev = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.wca = WindowCrossAttention2d(dim=mid_channels, window_size=window_size, num_heads=num_heads)
        self.blocks = nn.Sequential(*[NAFBlock(mid_channels) for _ in range(num_blocks)])
        self.outro = nn.Conv2d(mid_channels, in_channels, kernel_size=1)

        nn.init.normal_(self.outro.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.outro.bias)

    def forward(
        self,
        feat: torch.Tensor,
        qp: Union[int, torch.Tensor],
        prev_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = feat.shape[0]
        qp_idx = _qp_to_index_tensor(qp, B, feat.device).clamp(0, self.qp_embed.num_embeddings - 1)
        gamma_beta = self.qp_embed(qp_idx).to(dtype=feat.dtype).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)

        h_curr = self.intro_curr(feat)
        h_prev = self.intro_prev(prev_feat if prev_feat is not None else feat)
        h = h_curr * (1.0 + gamma) + beta
        h = self.wca(h, h_prev)
        h = self.blocks(h)
        return feat + self.outro(h)


class CloudSuperRestorer(nn.Module):
    """v.8: Asymmetric Cloud Super-Decoder (0 Edge MACs).

    Combines three Cloud-only journal-grade restoration mechanisms:
      1. Dual-Reference Multi-Frame Window Cross-Attention (`DualRef-WCA-4`):
         attends to BOTH short-term `prev_feat (t-1)` AND Long-Term Reference
         `anchor_feat` (I-frame / periodic refresh feature, inspired by MLVC LTR)
         to eliminate static-background drift and restore occluded textures.
      2. Deep QP-Conditioned `NAFNet` Feature Restorer at `1/8` resolution (`8x 256ch`).
      3. Multi-Scale `1/4` Spatial Detail Restoration Head (`SubpelConv2x -> 2x NAFBlock(96ch)
         -> PixelShuffle(4)` residual added to `ReconGeneration`), breaking DCVC-RT's
         single-step `1/8 -> 1/1` bottleneck for sharp edges and fine textures.
    """

    def __init__(
        self,
        in_channels: int = g_ch_d,
        mid_channels: int = 256,
        num_blocks: int = 8,
        detail_channels: int = 96,
        detail_blocks: int = 2,
        window_size: int = 4,
        num_heads: int = 8,
        num_qp: int = 72,
    ):
        super().__init__()
        self.qp_embed = nn.Embedding(num_qp, mid_channels * 2)
        nn.init.zeros_(self.qp_embed.weight)
        self.intro_curr = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.intro_prev = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.intro_ltr = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.wca_short = WindowCrossAttention2d(dim=mid_channels, window_size=window_size, num_heads=num_heads)
        self.wca_ltr = WindowCrossAttention2d(dim=mid_channels, window_size=window_size, num_heads=num_heads)
        self.blocks = nn.Sequential(*[NAFBlock(mid_channels) for _ in range(num_blocks)])
        self.outro = nn.Conv2d(mid_channels, in_channels, kernel_size=1)
        nn.init.normal_(self.outro.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.outro.bias)

        # Multi-scale 1/4 spatial detail restoration head (16x fewer px than 1080p, 4x finer than 1/8)
        self.detail_up = SubpelConv2x(in_channels, detail_channels, kernel_size=3, padding=1)
        self.detail_qp_embed = nn.Embedding(num_qp, detail_channels * 2)
        nn.init.zeros_(self.detail_qp_embed.weight)
        self.detail_blocks = nn.Sequential(*[NAFBlock(detail_channels) for _ in range(detail_blocks)])
        self.detail_head = nn.Conv2d(detail_channels, 3 * 16, kernel_size=1)
        nn.init.normal_(self.detail_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.detail_head.bias)

    def forward(
        self,
        feat: torch.Tensor,
        qp: Union[int, torch.Tensor],
        prev_feat: Optional[torch.Tensor] = None,
        anchor_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = feat.shape[0]
        qp_idx = _qp_to_index_tensor(qp, B, feat.device).clamp(0, self.qp_embed.num_embeddings - 1)
        gamma_beta = self.qp_embed(qp_idx).to(dtype=feat.dtype).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)

        h_curr = self.intro_curr(feat)
        h_prev = self.intro_prev(prev_feat if prev_feat is not None else feat)
        h_ltr = self.intro_ltr(anchor_feat if anchor_feat is not None else feat)
        h = h_curr * (1.0 + gamma) + beta
        h = self.wca_short(h, h_prev)
        h = self.wca_ltr(h, h_ltr)
        h = self.blocks(h)
        refined_feat = feat + self.outro(h)

        # 1/4 spatial detail residual
        d_gb = self.detail_qp_embed(qp_idx).to(dtype=refined_feat.dtype).unsqueeze(-1).unsqueeze(-1)
        d_gamma, d_beta = d_gb.chunk(2, dim=1)
        dh = self.detail_up(refined_feat)
        dh = dh * (1.0 + d_gamma) + d_beta
        dh = self.detail_blocks(dh)
        detail_delta = F.pixel_shuffle(self.detail_head(dh), 4)
        return refined_feat, detail_delta


class CloudContextFusion(nn.Module):
    """Cloud-side Dual-DPB Context Fusion adapter (v.3.2+, ZERO Edge MACs).

    Fuses Edge's bit-exact mirrored `ctx_edge` (128ch) into Cloud's `ctx_cloud` (256ch)
    before `CloudDecoder.decoder` so Cloud decodes `y_hat` conditioned on the aligned
    temporal context that Edge actually used during encoding, eliminating the Frame-2
    Dual-DPB conditioning split. Near-zero residual initialization ensures seamless
    warm-start from v.3.1 checkpoints.
    """

    def __init__(self, cloud_ch: int = g_ch_d, edge_ch: int = 128, mid_ch: int = 128):
        super().__init__()
        self.proj_in = nn.Conv2d(cloud_ch + edge_ch, mid_ch, kernel_size=1, bias=True)
        self.dw = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.proj_out = nn.Conv2d(mid_ch, cloud_ch, kernel_size=1, bias=True)
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, ctx_cloud: torch.Tensor, ctx_edge: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(torch.cat((ctx_cloud, ctx_edge.to(dtype=ctx_cloud.dtype)), dim=1))
        h = self.act(self.dw(h))
        return ctx_cloud + self.proj_out(h)


# ---------------------------------------------------------------------------
# Cloud Decoder (Frozen Pretrained DCVC-RT Decoder + Entropy Model + Refinement)
# ---------------------------------------------------------------------------


class CloudDecoder(CompressionModel):
    """Enhanced Cloud Decoder wrapping frozen pretrained DCVC-RT + RefinementNet.

    Holds all pretrained DCVC-RT decoding & entropy-modeling components
    (strictly frozen via `requires_grad_(False)`), plus the trainable
    `RefinementNet` applied to the reconstructed frame output.
    """

    _FROZEN_SUBMODULE_NAMES = (
        "bit_estimator_z",
        "feature_adaptor_i",
        "feature_adaptor_p",
        "feature_extractor",
        "hyper_encoder",
        "hyper_decoder",
        "temporal_prior_encoder",
        "y_prior_fusion",
        "y_spatial_prior",
        "decoder",
        "recon_generation_net",
    )
    _FROZEN_PARAM_NAMES = (
        "q_decoder",
        "q_feature",
        "q_recon",
    )
    # Submodules unfrozen in v.2+ Joint Fine-Tuning (context extractor & z-CDF stay frozen)
    _JOINT_UNFREEZE_SUBMODULES = (
        "hyper_encoder",
        "hyper_decoder",
        "temporal_prior_encoder",
        "y_prior_fusion",
        "y_spatial_prior",
        "decoder",
        "recon_generation_net",
    )
    _JOINT_UNFREEZE_PARAMS = (
        "q_decoder",
        "q_recon",
    )

    # Extra Cloud context extractor modules unfrozen when ctx_fusion=True (v.3.2+)
    _CTX_UNFREEZE_SUBMODULES = (
        "feature_adaptor_i",
        "feature_adaptor_p",
        "feature_extractor",
    )
    _CTX_UNFREEZE_PARAMS = (
        "q_feature",
    )

    def __init__(
        self,
        refine_channels: int = 32,
        refine_blocks: int = 4,
        refine_mode: str = "pixel",
        unfreeze_cloud: bool = False,
        ctx_fusion: bool = False,
        edge_ctx_channels: int = 128,
        sem_single_scale: bool = False,
    ):
        super().__init__(z_channel=g_ch_z, extra_qp=extra_qp)
        assert refine_mode in ("pixel", "feature", "wca_large", "super_ltr"), f"Invalid refine_mode: {refine_mode}"
        self.qp_shift = qp_shift
        self.refine_mode = refine_mode
        self.unfreeze_cloud = False
        self.ctx_fusion_enabled = bool(ctx_fusion)
        self.edge_ctx_channels = int(edge_ctx_channels)
        self.sem_single_scale = bool(sem_single_scale)
        self.det_boundary: Optional[DeterministicBoundaryQuantizer] = None

        # Exact DCVC-RT pretrained architecture (excluding original `encoder` & `q_encoder`)
        self.feature_adaptor_i = DepthConvBlock(g_ch_src_d, g_ch_d)
        self.feature_adaptor_p = nn.Conv2d(g_ch_d, g_ch_d, 1)
        self.feature_extractor = FeatureExtractor()

        self.hyper_encoder = HyperEncoder()
        self.hyper_decoder = HyperDecoder()
        self.temporal_prior_encoder = ResidualBlockWithStride2(g_ch_d, g_ch_y * 2)
        self.y_prior_fusion = PriorFusion()
        self.y_spatial_prior = SpatialPrior()
        self.decoder = Decoder()
        self.recon_generation_net = ReconGeneration()

        self.q_decoder = nn.Parameter(torch.ones((self.get_qp_num() + extra_qp, g_ch_d, 1, 1)))
        self.q_feature = nn.Parameter(torch.ones((self.get_qp_num() + extra_qp, g_ch_d, 1, 1)))
        self.q_recon = nn.Parameter(torch.ones((self.get_qp_num() + extra_qp, g_ch_recon, 1, 1)))

        # Optional v.3.2+ Cloud-side Context Fusion (fuses Edge ctx_edge into Cloud ctx)
        self.ctx_fusion: Optional[CloudContextFusion] = (
            CloudContextFusion(
                cloud_ch=g_ch_d,
                edge_ch=self.edge_ctx_channels,
                mid_ch=(192 if self.edge_ctx_channels >= g_ch_d else 128),
            )
            if self.ctx_fusion_enabled
            else None
        )

        # Trainable refinement module (v.1 pixel, v.2 1/8 feature, v.3-v.7 WCA-4, v.8 Super-LTR + 1/4 Detail)
        if refine_mode == "super_ltr":
            self.refinement_net = CloudSuperRestorer(
                in_channels=g_ch_d,
                mid_channels=refine_channels,
                num_blocks=refine_blocks,
                detail_channels=96,
                detail_blocks=2,
                window_size=4,
                num_heads=8 if refine_channels % 8 == 0 else (6 if refine_channels % 6 == 0 else 4),
                num_qp=self.get_qp_num() + extra_qp,
            )
        elif refine_mode == "wca_large":
            self.refinement_net = CloudWCARefinementNet(
                in_channels=g_ch_d,
                mid_channels=refine_channels,
                num_blocks=refine_blocks,
                window_size=4,
                num_heads=6 if refine_channels % 6 == 0 else 4,
                num_qp=self.get_qp_num() + extra_qp,
            )
        elif refine_mode == "feature":
            self.refinement_net = QPFeatureRefinementNet(
                in_channels=g_ch_d,
                mid_channels=refine_channels,
                num_blocks=refine_blocks,
                num_qp=self.get_qp_num() + extra_qp,
            )
        else:
            self.refinement_net = RefinementNet(
                in_channels=3,
                mid_channels=refine_channels,
                num_blocks=refine_blocks,
            )

        # Configure freeze policy
        self.freeze_pretrained()
        if unfreeze_cloud:
            self.set_cloud_unfreeze(True)

        # Decoder-side Decoded Picture Buffer (DPB) + multi-frame WCA/LTR reference cache
        self.dpb: List[RefFrame] = []
        self.prev_cloud_feat: Optional[torch.Tensor] = None
        self.anchor_cloud_feat: Optional[torch.Tensor] = None
        self.max_dpb_size = 1
        self.curr_poc = 0

    def _active_unfreeze_submodules(self) -> Tuple[str, ...]:
        if not self.unfreeze_cloud:
            return ()
        if self.ctx_fusion_enabled:
            return self._JOINT_UNFREEZE_SUBMODULES + self._CTX_UNFREEZE_SUBMODULES
        return self._JOINT_UNFREEZE_SUBMODULES

    def _active_unfreeze_params(self) -> Tuple[str, ...]:
        if not self.unfreeze_cloud:
            return ()
        if self.ctx_fusion_enabled:
            return self._JOINT_UNFREEZE_PARAMS + self._CTX_UNFREEZE_PARAMS
        return self._JOINT_UNFREEZE_PARAMS

    def _active_frozen_submodules(self) -> Tuple[str, ...]:
        if not self.unfreeze_cloud:
            return self._FROZEN_SUBMODULE_NAMES
        unfrozen = set(self._active_unfreeze_submodules())
        return tuple(n for n in self._FROZEN_SUBMODULE_NAMES if n not in unfrozen)

    def _active_frozen_params(self) -> Tuple[str, ...]:
        if not self.unfreeze_cloud:
            return self._FROZEN_PARAM_NAMES
        unfrozen = set(self._active_unfreeze_params())
        return tuple(n for n in self._FROZEN_PARAM_NAMES if n not in unfrozen)

    def freeze_pretrained(self) -> None:
        """Strictly freeze all official DCVC-RT pretrained parameters."""
        self.unfreeze_cloud = False
        for name in self._FROZEN_SUBMODULE_NAMES:
            mod = getattr(self, name)
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
        for name in self._FROZEN_PARAM_NAMES:
            p = getattr(self, name)
            p.requires_grad_(False)

    def set_cloud_unfreeze(self, enabled: bool) -> None:
        """Enable or disable Stage-2 joint fine-tuning of CloudDecoder synthesis & entropy priors."""
        self.freeze_pretrained()
        self.unfreeze_cloud = bool(enabled)
        if self.unfreeze_cloud:
            for name in self._active_unfreeze_submodules():
                mod = getattr(self, name)
                for p in mod.parameters():
                    p.requires_grad_(True)
            for name in self._active_unfreeze_params():
                p = getattr(self, name)
                p.requires_grad_(True)

    def unfrozen_cloud_parameters(self) -> List[nn.Parameter]:
        """Return trainable pretrained CloudDecoder parameters (excluding refinement_net & ctx_fusion)."""
        if not self.unfreeze_cloud:
            return []
        params: List[nn.Parameter] = []
        for name in self._active_unfreeze_submodules():
            params.extend(p for p in getattr(self, name).parameters() if p.requires_grad)
        for name in self._active_unfreeze_params():
            p = getattr(self, name)
            if p.requires_grad:
                params.append(p)
        return params

    def get_unfrozen_cloud_state_dict(self) -> Dict[str, Union[Dict[str, torch.Tensor], torch.Tensor]]:
        """Export fine-tuned CloudDecoder submodule weights for compact v.2+ checkpointing."""
        state: Dict[str, Union[Dict[str, torch.Tensor], torch.Tensor]] = {}
        for name in self._active_unfreeze_submodules():
            state[name] = getattr(self, name).state_dict()
        for name in self._active_unfreeze_params():
            state[name] = getattr(self, name).detach().cpu()
        return state

    def load_unfrozen_cloud_state_dict(
        self, state: Dict[str, Union[Dict[str, torch.Tensor], torch.Tensor]]
    ) -> None:
        """Load fine-tuned CloudDecoder submodule weights."""
        all_mods = self._JOINT_UNFREEZE_SUBMODULES + self._CTX_UNFREEZE_SUBMODULES
        all_params = self._JOINT_UNFREEZE_PARAMS + self._CTX_UNFREEZE_PARAMS
        for name in all_mods:
            if name in state:
                getattr(self, name).load_state_dict(state[name], strict=True)
        for name in all_params:
            if name in state:
                param = getattr(self, name)
                param.data.copy_(state[name].to(device=param.device, dtype=param.dtype))

    def frozen_named_parameters(self) -> Iterator[Tuple[str, nn.Parameter]]:
        """Yield `(name, param)` for every currently frozen pretrained parameter."""
        frozen_mods = set(self._active_frozen_submodules())
        frozen_pnames = set(self._active_frozen_params())
        for name, param in self.named_parameters():
            if name.startswith("refinement_net.") or name.startswith("ctx_fusion."):
                continue
            top = name.split(".", 1)[0]
            if top in frozen_mods or name in frozen_pnames:
                yield name, param

    def train(self, mode: bool = True):
        """Keep strictly frozen submodules in eval mode; toggle trainable modules."""
        super().train(mode)
        for name in self._active_frozen_submodules():
            getattr(self, name).eval()
        self.refinement_net.train(mode)
        if self.ctx_fusion is not None:
            self.ctx_fusion.train(mode)
        return self

    def load_pretrained_dmc(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load official DCVC-RT `DMC` checkpoint (dropping original encoder keys)."""
        was_unfrozen = self.unfreeze_cloud
        filtered = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith("encoder.") and k != "q_encoder"
        }
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        non_refine_missing = [
            k for k in missing if not k.startswith("refinement_net.") and not k.startswith("ctx_fusion.")
        ]
        if non_refine_missing or unexpected:
            raise RuntimeError(
                f"Pretrained DMC checkpoint mismatch! "
                f"Missing non-refinement keys: {non_refine_missing}, "
                f"Unexpected keys: {unexpected}"
            )
        self.set_cloud_unfreeze(was_unfrozen)

    # ----- DPB management (mirrors DMC) -----

    def reset_ref_feature(self) -> None:
        if len(self.dpb) > 0:
            self.dpb[0].feature = None

    def add_ref_frame(
        self,
        feature: Optional[torch.Tensor] = None,
        frame: Optional[torch.Tensor] = None,
        increase_poc: bool = True,
    ) -> None:
        ref_frame = RefFrame()
        ref_frame.poc = self.curr_poc
        ref_frame.frame = frame
        ref_frame.feature = feature
        if len(self.dpb) >= self.max_dpb_size:
            self.dpb.pop(-1)
        self.dpb.insert(0, ref_frame)
        if increase_poc:
            self.curr_poc += 1

    def clear_dpb(self) -> None:
        self.dpb.clear()
        self.prev_cloud_feat = None
        self.anchor_cloud_feat = None

    def set_curr_poc(self, poc: int) -> None:
        self.curr_poc = poc

    def shift_qp(self, qp: int, fa_idx: int) -> int:
        return qp + self.qp_shift[fa_idx]

    def apply_feature_adaptor_from_dpb(self, dpb: List[RefFrame]) -> torch.Tensor:
        if dpb[0].feature is None:
            return self.feature_adaptor_i(F.pixel_unshuffle(dpb[0].frame, 8))
        return self.feature_adaptor_p(dpb[0].feature)

    def apply_feature_adaptor(self) -> torch.Tensor:
        return self.apply_feature_adaptor_from_dpb(self.dpb)

    def extract_context(
        self,
        ref_frame: Optional[torch.Tensor],
        ref_feature: Optional[torch.Tensor],
        qp: Union[int, torch.Tensor],
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract frozen DCVC-RT temporal context `(ctx, ctx_t)`."""
        if ref_feature is not None:
            B = ref_feature.shape[0]
            device = ref_feature.device
        elif ref_frame is not None:
            B = ref_frame.shape[0]
            device = ref_frame.device
        else:
            raise ValueError("Either ref_frame or ref_feature must be provided.")

        with torch.amp.autocast(device_type=device.type, enabled=(dtype != torch.float32)):
            if ref_feature is not None:
                feat = self.feature_adaptor_p(ref_feature.to(dtype=dtype))
            else:
                feat = self.feature_adaptor_i(F.pixel_unshuffle(ref_frame.to(dtype=dtype), 8))

            q_feat = _select_q_param(self.q_feature, qp, B, device, dtype)
            ctx, ctx_t = self.feature_extractor(feat, q_feat)
        return ctx, ctx_t

    def res_prior_param_decoder(self, z_hat: torch.Tensor, ctx_t: torch.Tensor) -> torch.Tensor:
        hierarchical_params = self.hyper_decoder(z_hat)
        temporal_params = self.temporal_prior_encoder(ctx_t)
        _, _, H, W = temporal_params.shape
        hierarchical_params = hierarchical_params[:, :, :H, :W].contiguous()
        params = self.y_prior_fusion(torch.cat((hierarchical_params, temporal_params), dim=1))
        return params

    def get_recon_and_feature(
        self,
        y_hat: torch.Tensor,
        ctx: torch.Tensor,
        q_decoder: torch.Tensor,
        q_recon: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = self.decoder(y_hat, ctx, q_decoder)
        x_hat_raw = self.recon_generation_net(feature, q_recon)
        return x_hat_raw, feature

    def prepare_feature_adaptor_i_on_dpb(self, dpb: List[RefFrame], last_qp: int) -> None:
        if len(dpb) > 0 and dpb[0].frame is None:
            dtype = dpb[0].feature.dtype
            q_recon = self.q_recon[last_qp : last_qp + 1].to(dtype=dtype)
            feat_in = dpb[0].feature
            if self.refine_mode == "super_ltr":
                feat_in, detail_delta = self.refinement_net(
                    feat_in, last_qp, prev_feat=self.prev_cloud_feat, anchor_feat=self.anchor_cloud_feat
                )
                x_rec = self.recon_generation_net(feat_in, q_recon) + detail_delta.to(dtype=feat_in.dtype)
                dpb[0].frame = x_rec.clamp_(0.0, 1.0)
                dpb[0].feature = None
                return
            elif self.refine_mode == "feature":
                feat_in = self.refinement_net(feat_in, last_qp)
            elif self.refine_mode == "wca_large":
                feat_in = self.refinement_net(feat_in, last_qp, prev_feat=self.prev_cloud_feat)
            dpb[0].frame = self.recon_generation_net(feat_in, q_recon).clamp_(0.0, 1.0)
            dpb[0].feature = None

    def entropy_bottleneck_differentiable(
        self,
        y: torch.Tensor,
        ctx_t: torch.Tensor,
        qp: Union[int, torch.Tensor],
        frame_hw: Tuple[int, int],
        use_noise: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Differentiable entropy model forced strictly in float32.

        Computes quantized `y_hat` (via STE) and exact differentiable bitrate
        estimates `bpp_y`, `bpp_z`, and total `bpp`.
        """
        device = y.device
        B = y.shape[0]
        H_img, W_img = frame_hw
        num_pixels = float(B * H_img * W_img)

        # Strictly disable autocast and enforce float32 for entropy modeling
        with torch.amp.autocast(device_type=device.type, enabled=False):
            y_f32 = y.float()
            ctx_t_f32 = ctx_t.float()

            # 1. Hyperprior z
            hyper_inp = self.pad_for_y(y_f32)
            z = self.hyper_encoder(hyper_inp)
            z_hat = _ste_round_clamp(z, -128.0, 127.0)
            if use_noise and self.training:
                z_tilde = z + torch.empty_like(z).uniform_(-0.5, 0.5)
            else:
                z_tilde = z_hat

            qp_index = _qp_to_index_tensor(qp, B, device)
            z_prob = self.bit_estimator_z(z_tilde + 0.5, qp_index) - self.bit_estimator_z(
                z_tilde - 0.5, qp_index
            )
            z_prob = torch.clamp(z_prob, min=1e-6)
            bits_z = -torch.log2(z_prob)

            # 2. Prior fusion + 2-step checkerboard spatial prior for y
            if self.det_boundary is not None:
                ctx_t_f32 = self.det_boundary.quantize_ctx(ctx_t_f32)
            params = self.res_prior_param_decoder(z_hat, ctx_t_f32)
            q_dec, scales, means = params.chunk(3, dim=1)
            q_dec = torch.clamp_min(q_dec, 0.5)
            if self.det_boundary is not None:
                q_dec = self.det_boundary.quantize_mean(q_dec)
                scales = self.det_boundary.quantize_scale(scales)
                means = self.det_boundary.quantize_mean(means)
                params = torch.cat((q_dec, scales, means), dim=1)
            q_enc = torch.reciprocal(q_dec)
            y_scaled = y_f32 * q_enc

            _, C, H_y, W_y = y_scaled.shape
            mask_0, mask_1 = self.get_mask_2x(B, C, H_y, W_y, torch.float32, device)

            # Step 0 (mask_0)
            means_0 = means * mask_0
            scales_0 = scales * mask_0
            y_res_0 = (y_scaled - means_0) * mask_0
            y_q_0 = _ste_round_clamp(y_res_0, -128.0, 127.0) * mask_0
            y_hat_0 = (y_q_0 + means_0) * mask_0

            # Step 1 (mask_1) conditioned on y_hat_0
            cat_params = torch.cat((y_hat_0, params), dim=1)
            scales_1_full, means_1_full = self.y_spatial_prior(cat_params).chunk(2, dim=1)
            if self.det_boundary is not None:
                scales_1_full = self.det_boundary.quantize_scale(scales_1_full)
                means_1_full = self.det_boundary.quantize_mean(means_1_full)
            means_1 = means_1_full * mask_1
            # DCVC-UF SEM (v.7): single-step scale estimation from params; 2-step progressive mean
            scales_1 = (scales if self.sem_single_scale else scales_1_full) * mask_1
            y_res_1 = (y_scaled - means_1) * mask_1
            y_q_1 = _ste_round_clamp(y_res_1, -128.0, 127.0) * mask_1
            y_hat_1 = (y_q_1 + means_1) * mask_1

            y_hat = (y_hat_0 + y_hat_1) * q_dec

            # Exact Gaussian likelihood in float32 using erfc tail formulation
            y_res = y_res_0 + y_res_1
            if use_noise and self.training:
                y_res_tilde = y_res + torch.empty_like(y_res).uniform_(-0.5, 0.5)
            else:
                y_res_tilde = y_q_0 + y_q_1

            scales_hat = torch.clamp(
                scales_0 + scales_1,
                min=self.gaussian_encoder.scale_min,
                max=self.gaussian_encoder.scale_max,
            )
            abs_y = torch.abs(y_res_tilde)
            inv_std = 1.0 / (scales_hat * math.sqrt(2.0))
            upper = 0.5 * torch.erfc((abs_y - 0.5) * inv_std)
            lower = 0.5 * torch.erfc((abs_y + 0.5) * inv_std)
            y_prob = torch.clamp(upper - lower, min=1e-6)
            bits_y = -torch.log2(y_prob)

            bpp_y = bits_y.sum() / num_pixels
            bpp_z = bits_z.sum() / num_pixels
            bpp = bpp_y + bpp_z

        return {
            "y_hat": y_hat,
            "z_hat": z_hat,
            "bpp_y": bpp_y,
            "bpp_z": bpp_z,
            "bpp": bpp,
        }

    def forward_decode_latent(
        self,
        y_hat: torch.Tensor,
        ctx: torch.Tensor,
        qp: Union[int, torch.Tensor],
        prev_cloud_feat: Optional[torch.Tensor] = None,
        external_ctx_edge: Optional[torch.Tensor] = None,
        anchor_cloud_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode quantized latent `y_hat` + refine in pixel (v.1), 1/8 feature (v.2), WCA-4 (v.3+), or Super-LTR (v.8)."""
        B = y_hat.shape[0]
        device = y_hat.device
        dtype = y_hat.dtype
        q_dec = _select_q_param(self.q_decoder, qp, B, device, dtype)
        q_recon = _select_q_param(self.q_recon, qp, B, device, dtype)

        with torch_ops_context():
            ctx_in = ctx.to(dtype=dtype)
            if self.ctx_fusion is not None and external_ctx_edge is not None:
                ctx_in = self.ctx_fusion(ctx_in, external_ctx_edge.to(dtype=dtype))
            feature = self.decoder.forward_torch(y_hat, ctx_in, q_dec)
            if self.refine_mode == "super_ltr":
                prev_in = prev_cloud_feat.to(dtype=feature.dtype) if prev_cloud_feat is not None else None
                anc_in = anchor_cloud_feat.to(dtype=feature.dtype) if anchor_cloud_feat is not None else None
                refined_feature, detail_delta = self.refinement_net(
                    feature, qp, prev_feat=prev_in, anchor_feat=anc_in
                )
                self._last_refined_feature = refined_feature
                x_hat_raw = self.recon_generation_net.forward_torch(refined_feature, q_recon)
                x_hat_refined = x_hat_raw + detail_delta.to(dtype=x_hat_raw.dtype)
            elif self.refine_mode == "wca_large":
                prev_in = prev_cloud_feat.to(dtype=feature.dtype) if prev_cloud_feat is not None else None
                refined_feature = self.refinement_net(feature, qp, prev_feat=prev_in)
                self._last_refined_feature = refined_feature
                x_hat_refined = self.recon_generation_net.forward_torch(refined_feature, q_recon)
                x_hat_raw = x_hat_refined
            elif self.refine_mode == "feature":
                refined_feature = self.refinement_net(feature, qp)
                self._last_refined_feature = refined_feature
                x_hat_refined = self.recon_generation_net.forward_torch(refined_feature, q_recon)
                x_hat_raw = x_hat_refined
            else:
                self._last_refined_feature = feature
                x_hat_raw = self.recon_generation_net.forward_torch(feature, q_recon)
                x_hat_refined = self.refinement_net(x_hat_raw)

        if not self.training:
            x_hat_refined = torch.clamp(x_hat_refined, 0.0, 1.0)
        return x_hat_refined, x_hat_raw, feature

    def forward(
        self,
        y_hat: torch.Tensor,
        ref_frame: Optional[torch.Tensor] = None,
        ref_feature: Optional[torch.Tensor] = None,
        z_hat: Optional[torch.Tensor] = None,
        qp: Union[int, torch.Tensor] = 32,
    ) -> torch.Tensor:
        """Full CloudDecoder forward (used for standalone inference & MAC profiling).

        Runs frozen feature extraction, hyperprior/spatial prior decoding,
        frozen frame reconstruction, and `RefinementNet`.
        """
        device = y_hat.device
        dtype = y_hat.dtype
        B, _, H_y, W_y = y_hat.shape

        if ref_frame is None and ref_feature is None:
            ref_frame = torch.zeros((B, 3, H_y * 16, W_y * 16), device=device, dtype=dtype)
        if z_hat is None:
            z_h = (H_y + 3) // 4
            z_w = (W_y + 3) // 4
            z_hat = torch.zeros((B, g_ch_z, z_h, z_w), device=device, dtype=dtype)

        with torch_ops_context():
            ctx, ctx_t = self.extract_context(ref_frame, ref_feature, qp, dtype=dtype)
            params = self.res_prior_param_decoder(z_hat, ctx_t)
            _ = self.y_spatial_prior(torch.cat((y_hat, params), dim=1))
            x_hat_refined, _, _ = self.forward_decode_latent(y_hat, ctx, qp)
        return x_hat_refined

    def _snap_params_det(self, params: torch.Tensor) -> torch.Tensor:
        if self.det_boundary is None:
            return params
        q_dec, scales, means = params.chunk(3, dim=1)
        q_dec = self.det_boundary.quantize_mean(torch.clamp_min(q_dec, 0.5))
        scales = self.det_boundary.quantize_scale(scales)
        means = self.det_boundary.quantize_mean(means)
        return torch.cat((q_dec, scales, means), dim=1)

    def _spatial_prior_callable(self):
        if self.det_boundary is None:
            return self.y_spatial_prior
        det = self.det_boundary
        sp = self.y_spatial_prior

        def _wrapped(inp: torch.Tensor) -> torch.Tensor:
            s, m = sp(inp).chunk(2, dim=1)
            return torch.cat((det.quantize_scale(s), det.quantize_mean(m)), dim=1)

        return _wrapped

    def compress_prior_sem_single_scale(
        self, y: torch.Tensor, common_params: torch.Tensor, y_spatial_prior
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """DCVC-UF Sec. 3.4 SEM: Single-step scale estimation + 2-step progressive mean."""
        y_scaled, q_dec, scales, means = self.separate_prior_for_video_encoding(common_params, y)
        dtype, device = y_scaled.dtype, y_scaled.device
        B, C, H, W = y_scaled.size()
        mask_0, mask_1 = self.get_mask_2x(B, C, H, W, dtype, device)
        _, y_q_0, y_hat_0, s_hat_0 = self.process_with_mask(y_scaled, scales, means, mask_0)
        cat_params = torch.cat((y_hat_0, common_params), dim=1)
        _, means_1 = y_spatial_prior(cat_params).chunk(2, dim=1)
        _, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(y_scaled, scales, means_1, mask_1)
        y_hat = (y_hat_0 + y_hat_1) * q_dec
        return (y_q_0 + y_q_1).contiguous(), (s_hat_0 + s_hat_1).contiguous(), y_hat

    def decompress_prior_sem_single_scale(
        self, common_params: torch.Tensor, y_spatial_prior
    ) -> torch.Tensor:
        """DCVC-UF Sec. 3.4 SEM: Consolidated single-step rANS decode + pure-GPU 2-step mean."""
        q_dec, scales, means = self.separate_prior_for_video_decoding(common_params)
        dtype, device = means.dtype, means.device
        B, C, H, W = means.size()
        mask_0, mask_1 = self.get_mask_2x(B, C, H, W, dtype, device)
        y_q_all = self.gaussian_encoder.decode_and_get_y(scales.clone(), dtype, device)
        y_hat_0 = (y_q_all + means) * mask_0
        cat_params = torch.cat((y_hat_0, common_params), dim=1)
        _, means_1 = y_spatial_prior(cat_params).chunk(2, dim=1)
        y_hat_1 = (y_q_all + means_1) * mask_1
        return (y_hat_0 + y_hat_1) * q_dec

    @torch.no_grad()
    def decompress(
        self,
        bit_stream: bytes,
        sps: Dict,
        qp: int,
        external_ctx_t: Optional[torch.Tensor] = None,
        external_ctx_edge: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decompress actual `.bin` rANS bitstream strictly in float32 + Cloud Refinement."""
        dtype = torch.float32
        device = next(self.parameters()).device

        with torch_ops_context():
            q_decoder = self.q_decoder[qp : qp + 1].to(device=device, dtype=dtype)
            q_feature = self.q_feature[qp : qp + 1].to(device=device, dtype=dtype)
            q_recon = self.q_recon[qp : qp + 1].to(device=device, dtype=dtype)

            self.entropy_coder.set_use_two_entropy_coders(sps["ec_part"] == 1)
            self.entropy_coder.set_stream(bit_stream)
            z_size = self.get_downsampled_shape(sps["height"], sps["width"], 64)
            self.bit_estimator_z.decode_z(z_size, qp)

            feature = self.apply_feature_adaptor().to(dtype=dtype)
            if self.dpb[0].feature is None:
                self.anchor_cloud_feat = feature.detach()
            c1, ctx_t_cloud = self.feature_extractor.forward_part1(feature, q_feature)
            ctx_t_ent = external_ctx_t.to(device=device, dtype=dtype) if external_ctx_t is not None else ctx_t_cloud
            if self.det_boundary is not None:
                ctx_t_ent = self.det_boundary.quantize_ctx(ctx_t_ent)

            z_hat = self.bit_estimator_z.get_z(z_size, device, dtype)
            params = self._snap_params_det(self.res_prior_param_decoder(z_hat, ctx_t_ent))
            ctx = self.feature_extractor.forward_part2(c1)
            if self.ctx_fusion is not None and external_ctx_edge is not None:
                ctx = self.ctx_fusion(ctx, external_ctx_edge.to(device=device, dtype=dtype))
            if self.sem_single_scale:
                y_hat = self.decompress_prior_sem_single_scale(params, self._spatial_prior_callable())
            else:
                infos = self.decompress_prior_2x_part1(params)
                y_hat = self.decompress_prior_2x_part2(params, self._spatial_prior_callable(), infos)

            if self.refine_mode == "super_ltr":
                dec_feature = self.decoder(y_hat, ctx, q_decoder)
                refined_feature, detail_delta = self.refinement_net(
                    dec_feature, qp, prev_feat=self.prev_cloud_feat, anchor_feat=self.anchor_cloud_feat
                )
                x_hat_base = self.recon_generation_net(refined_feature, q_recon)
                x_hat_refined = torch.clamp(x_hat_base + detail_delta.to(dtype=x_hat_base.dtype), 0.0, 1.0)
                x_hat_raw = torch.clamp(x_hat_base, 0.0, 1.0)
                self.prev_cloud_feat = refined_feature
                self.add_ref_frame(dec_feature, x_hat_refined)
            elif self.refine_mode == "wca_large":
                dec_feature = self.decoder(y_hat, ctx, q_decoder)
                refined_feature = self.refinement_net(dec_feature, qp, prev_feat=self.prev_cloud_feat)
                x_hat_refined = torch.clamp(
                    self.recon_generation_net(refined_feature, q_recon), 0.0, 1.0
                )
                x_hat_raw = x_hat_refined
                self.prev_cloud_feat = refined_feature
                self.add_ref_frame(dec_feature, x_hat_refined)
            elif self.refine_mode == "feature":
                dec_feature = self.decoder(y_hat, ctx, q_decoder)
                refined_feature = self.refinement_net(dec_feature, qp)
                x_hat_refined = torch.clamp(
                    self.recon_generation_net(refined_feature, q_recon), 0.0, 1.0
                )
                x_hat_raw = x_hat_refined
                # Store dec_feature & x_hat_refined (matches prepare_feature_adaptor_i_on_dpb)
                self.add_ref_frame(dec_feature, x_hat_refined)
            else:
                x_hat_raw, dec_feature = self.get_recon_and_feature(y_hat, ctx, q_decoder, q_recon)
                # Store unrefined x_hat_raw & dec_feature in DPB to guarantee zero drift
                # against encoder-side DPB when reset_interval (use_ada_i) triggers.
                self.add_ref_frame(dec_feature, x_hat_raw)
                x_hat_refined = torch.clamp(self.refinement_net(x_hat_raw), 0.0, 1.0)

        return {
            "x_hat": x_hat_refined,
            "x_hat_raw": x_hat_raw,
            "y_hat": y_hat,
        }


# ---------------------------------------------------------------------------
# Full AsymmetricDCVC Wrapper (Decoupled EdgeEncoder + CloudDecoder)
# ---------------------------------------------------------------------------


class AsymmetricDCVC(nn.Module):
    """End-to-end Asymmetric Neural Video Codec combining `EdgeEncoder` & `CloudDecoder`.

    - Only `edge_encoder` and `cloud_decoder.refinement_net` are trainable.
    - All official DCVC-RT decoder & entropy-model weights inside `cloud_decoder`
      are strictly frozen (`requires_grad=False`) and 100% bitstream-compatible.
    - Maintains separate encoder/decoder DPBs so sequential or interleaved
      `.bin` compression and decompression never interfere with each other.
    """

    def __init__(
        self,
        channel_scale: float = 0.5,
        y_mid_channels: Optional[int] = None,
        refine_channels: int = 32,
        refine_blocks: int = 4,
        refine_mode: str = "pixel",
        unfreeze_cloud: bool = False,
        light_dpb: bool = False,
        light_updater_blocks: int = 1,
        fe_part1_blocks: int = 2,
        fe_part2_blocks: int = 4,
        pretrained_edge_enc: bool = False,
        gated_light_dpb: bool = False,
        dilated_edge_fe: bool = False,
        ctx_fusion: bool = False,
        qat_int8: bool = False,
        det_entropy_grid: bool = False,
        sem_single_scale: bool = False,
        pretrained_edge_loop: bool = False,
    ):
        super().__init__()
        self.pretrained_edge_loop = bool(pretrained_edge_loop)
        if self.pretrained_edge_loop:
            channel_scale = 1.0
            pretrained_edge_enc = True
            light_dpb = True
        self.channel_scale = channel_scale
        self.y_mid_channels = y_mid_channels
        self.refine_channels = refine_channels
        self.refine_blocks = refine_blocks
        self.refine_mode = refine_mode
        self.light_dpb = bool(light_dpb)
        self.light_updater_blocks = max(1, int(light_updater_blocks))
        self.fe_part1_blocks = max(1 if self.pretrained_edge_loop else 2, int(fe_part1_blocks))
        self.fe_part2_blocks = max(1, int(fe_part2_blocks))
        self.pretrained_edge_enc = bool(pretrained_edge_enc)
        self.gated_light_dpb = bool(gated_light_dpb)
        self.dilated_edge_fe = bool(dilated_edge_fe)
        self.ctx_fusion = bool(ctx_fusion)
        self.qat_int8 = bool(qat_int8)
        self.det_entropy_grid = bool(det_entropy_grid)
        self.sem_single_scale = bool(sem_single_scale)
        self.edge_encoder = EdgeEncoder(
            channel_scale=channel_scale,
            y_mid_channels=y_mid_channels,
            light_dpb=self.light_dpb,
            light_updater_blocks=self.light_updater_blocks,
            fe_part1_blocks=self.fe_part1_blocks,
            fe_part2_blocks=self.fe_part2_blocks,
            pretrained_edge_enc=self.pretrained_edge_enc,
            gated_light_dpb=self.gated_light_dpb,
            dilated_edge_fe=self.dilated_edge_fe,
            pretrained_edge_loop=self.pretrained_edge_loop,
        )
        if self.qat_int8:
            # v.4: LSQ W8A8 INT8 QAT on EdgeContextualEncoder for Jetson Xavier NX 21 TOPS INT8
            apply_lsq_int8_qat(self.edge_encoder.encoder, w_bits=8, a_bits=8)
        self.cloud_decoder = CloudDecoder(
            refine_channels=refine_channels,
            refine_blocks=refine_blocks,
            refine_mode=refine_mode,
            unfreeze_cloud=unfreeze_cloud,
            ctx_fusion=self.ctx_fusion,
            edge_ctx_channels=self.edge_encoder.ch_d_edge,
            sem_single_scale=self.sem_single_scale,
        )
        if self.det_entropy_grid:
            self.cloud_decoder.det_boundary = DeterministicBoundaryQuantizer(
                k_ctx=512.0, k_mean=512.0, scale_min=0.05, scale_max=64.0, scale_levels=64
            )
        # Dedicated encoder-side DPB (decoupled from cloud_decoder.dpb)
        self.enc_dpb: List[RefFrame] = []
        # Decoder-side mirror of Edge's light DPB when light_dpb=True (v.3)
        self.dec_light_dpb: List[RefFrame] = []
        self.max_dpb_size = 1
        self.enc_curr_poc = 0

    @staticmethod
    def get_qp_num() -> int:
        return CompressionModel.get_qp_num()

    @staticmethod
    def get_padding_size(height: int, width: int, p: int = 16) -> Tuple[int, int]:
        return CompressionModel.get_padding_size(height, width, p)

    def load_pretrained_dmc(self, state_dict: Dict[str, torch.Tensor], warm_start_qp: bool = True) -> None:
        """Load official DCVC-RT `DMC` weights into frozen CloudDecoder."""
        self.cloud_decoder.load_pretrained_dmc(state_dict)
        if warm_start_qp:
            self.edge_encoder.init_qp_from_pretrained_dmc(state_dict)

    def trainable_parameters(self) -> List[nn.Parameter]:
        """Return all currently trainable parameters (EdgeEncoder + RefinementNet + ContextFusion + optional unfrozen Cloud)."""
        ctx_f = list(self.cloud_decoder.ctx_fusion.parameters()) if self.cloud_decoder.ctx_fusion is not None else []
        params = (
            list(self.edge_encoder.parameters())
            + list(self.cloud_decoder.refinement_net.parameters())
            + ctx_f
            + self.cloud_decoder.unfrozen_cloud_parameters()
        )
        return [p for p in params if p.requires_grad]

    def trainable_param_groups(self, edge_lr: float, cloud_lr: float) -> List[Dict]:
        """Return optimizer parameter groups with differential LR for unfrozen CloudDecoder."""
        ctx_f = list(self.cloud_decoder.ctx_fusion.parameters()) if self.cloud_decoder.ctx_fusion is not None else []
        edge_and_ref = [
            p
            for p in (
                list(self.edge_encoder.parameters())
                + list(self.cloud_decoder.refinement_net.parameters())
                + ctx_f
            )
            if p.requires_grad
        ]
        groups: List[Dict] = [{"params": edge_and_ref, "lr": edge_lr}]
        cloud_params = self.cloud_decoder.unfrozen_cloud_parameters()
        if cloud_params:
            groups.append({"params": cloud_params, "lr": cloud_lr})
        return groups

    def frozen_named_parameters(self) -> Iterator[Tuple[str, nn.Parameter]]:
        return self.cloud_decoder.frozen_named_parameters()

    def get_student_state_dict(self) -> Dict[str, Union[Dict[str, torch.Tensor], object]]:
        """Export trainable student modules (and fine-tuned cloud weights if unfrozen)."""
        payload: Dict[str, Union[Dict[str, torch.Tensor], object]] = {
            "edge_encoder": self.edge_encoder.state_dict(),
            "refinement_net": self.cloud_decoder.refinement_net.state_dict(),
            "arch_config": {
                "channel_scale": self.channel_scale,
                "y_mid_channels": self.edge_encoder.ch_y_mid,
                "refine_channels": self.refine_channels,
                "refine_blocks": self.refine_blocks,
                "refine_mode": self.refine_mode,
                "unfreeze_cloud": self.cloud_decoder.unfreeze_cloud,
                "light_dpb": self.light_dpb,
                "light_updater_blocks": self.light_updater_blocks,
                "fe_part1_blocks": self.fe_part1_blocks,
                "fe_part2_blocks": self.fe_part2_blocks,
                "pretrained_edge_enc": self.pretrained_edge_enc,
                "gated_light_dpb": self.gated_light_dpb,
                "dilated_edge_fe": self.dilated_edge_fe,
                "ctx_fusion": self.ctx_fusion,
                "qat_int8": self.qat_int8,
                "det_entropy_grid": self.det_entropy_grid,
                "sem_single_scale": self.sem_single_scale,
                "pretrained_edge_loop": self.pretrained_edge_loop,
            },
        }
        if self.cloud_decoder.ctx_fusion is not None:
            payload["ctx_fusion"] = self.cloud_decoder.ctx_fusion.state_dict()
        if self.cloud_decoder.unfreeze_cloud:
            payload["cloud_decoder_unfrozen"] = self.cloud_decoder.get_unfrozen_cloud_state_dict()
        return payload

    def load_student_state_dict(
        self,
        student_ckpt: Dict[str, Dict[str, torch.Tensor]],
        allow_partial: bool = False,
    ) -> None:
        """Load trained student weights (`edge_encoder` + `refinement_net` + optional ctx_fusion & cloud)."""
        if "edge_encoder" in student_ckpt:
            if allow_partial:
                cur_sd = self.edge_encoder.state_dict()
                matched = {
                    k: v for k, v in student_ckpt["edge_encoder"].items()
                    if k in cur_sd and cur_sd[k].shape == v.shape
                }
                missing, unexpected = self.edge_encoder.load_state_dict(matched, strict=False)
                print(
                    f"[WarmStart] edge_encoder loaded {len(matched)}/{len(cur_sd)} tensors "
                    f"(new/skipped={len(missing)})"
                )
                if self.qat_int8:
                    for m in self.edge_encoder.modules():
                        if isinstance(m, LSQConv2d):
                            m.weight_quant.init_from_tensor(m.weight)
                            m.act_quant.initialized.zero_()
            elif self.qat_int8:
                missing, unexpected = self.edge_encoder.load_state_dict(
                    student_ckpt["edge_encoder"], strict=False
                )
                non_qat_missing = [
                    k for k in missing if (".weight_quant." not in k and ".act_quant." not in k)
                ]
                if non_qat_missing or unexpected:
                    raise RuntimeError(
                        f"QAT EdgeEncoder ckpt mismatch: missing={non_qat_missing}, unexpected={unexpected}"
                    )
                if missing:
                    # Warm-starting QAT from non-QAT checkpoint (e.g., v.3.3 -> v.4): init weight scales
                    for m in self.edge_encoder.modules():
                        if isinstance(m, LSQConv2d):
                            m.weight_quant.init_from_tensor(m.weight)
                            m.act_quant.initialized.zero_()
            else:
                self.edge_encoder.load_state_dict(student_ckpt["edge_encoder"], strict=True)
        if "refinement_net" in student_ckpt:
            self.cloud_decoder.refinement_net.load_state_dict(
                student_ckpt["refinement_net"], strict=True
            )
        if "ctx_fusion" in student_ckpt and self.cloud_decoder.ctx_fusion is not None:
            self.cloud_decoder.ctx_fusion.load_state_dict(student_ckpt["ctx_fusion"], strict=True)
        if "cloud_decoder_unfrozen" in student_ckpt:
            self.cloud_decoder.load_unfrozen_cloud_state_dict(student_ckpt["cloud_decoder_unfrozen"])
        self.cloud_decoder.set_cloud_unfreeze(self.cloud_decoder.unfreeze_cloud)

    def train(self, mode: bool = True):
        super().train(mode)
        self.edge_encoder.train(mode)
        self.cloud_decoder.train(mode)
        return self

    def update(self, force_zero_thres: Optional[float] = None) -> None:
        """Build rANS CDF tables in float32 on the frozen entropy model."""
        self.cloud_decoder.update(force_zero_thres=force_zero_thres)

    def set_use_two_entropy_coders(self, use_two_entropy_coders: bool) -> None:
        self.cloud_decoder.set_use_two_entropy_coders(use_two_entropy_coders)

    # ----- Synchronized & independent DPB helpers -----

    def clear_enc_dpb(self) -> None:
        self.enc_dpb.clear()

    def clear_dec_dpb(self) -> None:
        self.cloud_decoder.clear_dpb()
        self.dec_light_dpb.clear()

    def clear_dpb(self) -> None:
        self.clear_enc_dpb()
        self.clear_dec_dpb()

    def set_curr_poc(self, poc: int) -> None:
        self.enc_curr_poc = poc
        self.cloud_decoder.set_curr_poc(poc)

    def _push_dpb(
        self,
        dpb_list: List[RefFrame],
        poc: int,
        feature: Optional[torch.Tensor],
        frame: Optional[torch.Tensor],
    ) -> None:
        ref = RefFrame()
        ref.poc = poc
        ref.frame = frame
        ref.feature = feature
        if len(dpb_list) >= self.max_dpb_size:
            dpb_list.pop(-1)
        dpb_list.insert(0, ref)

    def add_enc_ref_frame(
        self,
        feature: Optional[torch.Tensor] = None,
        frame: Optional[torch.Tensor] = None,
        increase_poc: bool = True,
    ) -> None:
        self._push_dpb(self.enc_dpb, self.enc_curr_poc, feature, frame)
        if increase_poc:
            self.enc_curr_poc += 1

    def add_dec_ref_frame(
        self,
        feature: Optional[torch.Tensor] = None,
        frame: Optional[torch.Tensor] = None,
        increase_poc: bool = True,
    ) -> None:
        if self.light_dpb and feature is None and frame is not None:
            # I-frame initialization for decoder's mirrored light DPB
            self._push_dpb(self.dec_light_dpb, self.cloud_decoder.curr_poc, None, frame)
        self.cloud_decoder.add_ref_frame(feature=feature, frame=frame, increase_poc=increase_poc)

    def add_ref_frame(
        self,
        feature: Optional[torch.Tensor] = None,
        frame: Optional[torch.Tensor] = None,
        increase_poc: bool = True,
    ) -> None:
        self.add_enc_ref_frame(feature=feature, frame=frame, increase_poc=increase_poc)
        self.add_dec_ref_frame(feature=feature, frame=frame, increase_poc=increase_poc)

    def prepare_feature_adaptor_i(self, last_qp: int) -> None:
        if self.light_dpb:
            # Edge has no ReconGeneration in light_dpb mode; light_dpb runs drift-free
            return
        self.cloud_decoder.prepare_feature_adaptor_i_on_dpb(self.enc_dpb, last_qp)

    def reset_dec_ref_feature(self) -> None:
        self.cloud_decoder.reset_ref_feature()

    def shift_qp(self, qp: int, fa_idx: int) -> int:
        return self.cloud_decoder.shift_qp(qp, fa_idx)

    # ----- Differentiable Forward Pass (Stage 1 KD & Stage 2 RD Training) -----

    def forward(
        self,
        x: torch.Tensor,
        ref_frame: Optional[torch.Tensor] = None,
        ref_feature: Optional[torch.Tensor] = None,
        qp: Union[int, torch.Tensor] = 32,
        use_noise: bool = True,
        light_ref_frame: Optional[torch.Tensor] = None,
        light_ref_feature: Optional[torch.Tensor] = None,
        prev_cloud_feat: Optional[torch.Tensor] = None,
        anchor_cloud_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Differentiable end-to-end forward pass supporting bfloat16 autocast.

        - Backbone (`EdgeEncoder`, `Decoder`, `ReconGeneration`, `RefinementNet`)
          runs under the caller's autocast context (e.g., `bfloat16`).
        - Entropy model (`hyper_encoder`, `hyper_decoder`, `temporal_prior_encoder`,
          `y_prior_fusion`, `y_spatial_prior`, `bit_estimator_z`, Gaussian CDF)
          is strictly forced to `float32`.
        """
        orig_h, orig_w = x.shape[-2], x.shape[-1]
        pad_r, pad_b = self.get_padding_size(orig_h, orig_w, 16)
        x_in = replicate_pad(x, pad_b, pad_r) if (pad_r > 0 or pad_b > 0) else x

        ref_frame_in = ref_frame
        if ref_frame_in is not None and (pad_r > 0 or pad_b > 0):
            ref_frame_in = replicate_pad(ref_frame_in, pad_b, pad_r)

        l_ref_frame_in = light_ref_frame if light_ref_frame is not None else ref_frame
        if l_ref_frame_in is not None and (pad_r > 0 or pad_b > 0):
            l_ref_frame_in = replicate_pad(l_ref_frame_in, pad_b, pad_r)

        ctx_t_light = None
        ctx_t_cloud = None
        ctx_edge = None
        ctx_edge_up = None
        light_next_feature = None
        anchor_feat_out = anchor_cloud_feat

        with torch_ops_context():
            if ref_feature is None and ref_frame_in is not None and self.refine_mode == "super_ltr":
                with torch.no_grad():
                    anchor_feat_out = self.cloud_decoder.feature_adaptor_i(
                        F.pixel_unshuffle(ref_frame_in.to(dtype=torch.float32), 8)
                    ).detach()
            if self.light_dpb:
                # v.3+ True Asymmetric Decoupling: Edge extracts BOTH ctx_edge and ctx_t_light
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    ctx_edge, ctx_t_light = self.edge_encoder.extract_light_context(
                        ref_frame=l_ref_frame_in,
                        ref_feature=light_ref_feature,
                        qp=qp,
                        dtype=torch.float32,
                    )
                B = x_in.shape[0]
                q_enc = _select_q_param(self.edge_encoder.q_encoder, qp, B, x_in.device, x_in.dtype)
                if self.edge_encoder.ctx_up is not None:
                    ctx_edge_up = self.edge_encoder.ctx_up(ctx_edge.to(dtype=x_in.dtype))
                    y = self.edge_encoder.encoder(x_in, ctx_edge_up, q_enc)
                else:
                    if self.pretrained_edge_loop:
                        ctx_edge_up = ctx_edge
                    y = self.edge_encoder.encoder(x_in, ctx_edge.to(dtype=x_in.dtype), q_enc)

                # Cloud-side context (unfrozen when ctx_fusion + unfreeze_cloud enabled in v.3.2+)
                if self.ctx_fusion and self.cloud_decoder.unfreeze_cloud:
                    ctx, ctx_t_cloud = self.cloud_decoder.extract_context(
                        ref_frame=ref_frame_in,
                        ref_feature=ref_feature,
                        qp=qp,
                        dtype=x_in.dtype,
                    )
                else:
                    with torch.no_grad():
                        ctx, ctx_t_cloud = self.cloud_decoder.extract_context(
                            ref_frame=ref_frame_in,
                            ref_feature=ref_feature,
                            qp=qp,
                            dtype=torch.float32,
                        )

                # Entropy Model strictly in float32 using Edge's ctx_t_light
                ent_out = self.cloud_decoder.entropy_bottleneck_differentiable(
                    y=y,
                    ctx_t=ctx_t_light,
                    qp=qp,
                    frame_hw=(orig_h, orig_w),
                    use_noise=use_noise,
                )

                # Edge lightweight state update (replaces heavy 256-ch CloudDecoder loop on Edge)
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    light_next_feature = self.edge_encoder.update_light_state(
                        ent_out["y_hat"].float(), ctx_edge.float(), qp=qp
                    )
            else:
                # v.1 / v.2 path
                y = self.edge_encoder(
                    x_in,
                    ref_frame=ref_frame_in,
                    ref_feature=ref_feature,
                    qp=qp,
                )
                with torch.no_grad():
                    ctx, ctx_t = self.cloud_decoder.extract_context(
                        ref_frame=ref_frame_in,
                        ref_feature=ref_feature,
                        qp=qp,
                        dtype=torch.float32,
                    )
                ent_out = self.cloud_decoder.entropy_bottleneck_differentiable(
                    y=y,
                    ctx_t=ctx_t,
                    qp=qp,
                    frame_hw=(orig_h, orig_w),
                    use_noise=use_noise,
                )

            # Cloud Decoder + Optional Context Fusion + Multi-Frame WCA/LTR / Refinement + ReconGeneration
            x_hat_refined, x_hat_raw, dec_feature = self.cloud_decoder.forward_decode_latent(
                y_hat=ent_out["y_hat"],
                ctx=ctx,
                qp=qp,
                prev_cloud_feat=prev_cloud_feat,
                external_ctx_edge=ctx_edge if self.ctx_fusion else None,
                anchor_cloud_feat=anchor_feat_out,
            )

        if pad_r > 0 or pad_b > 0:
            x_hat_refined = x_hat_refined[:, :, :orig_h, :orig_w]
            x_hat_raw = x_hat_raw[:, :, :orig_h, :orig_w]

        out_dict = {
            "y": y,
            "y_hat": ent_out["y_hat"],
            "z_hat": ent_out["z_hat"],
            "bpp_y": ent_out["bpp_y"],
            "bpp_z": ent_out["bpp_z"],
            "bpp": ent_out["bpp"],
            "x_hat_raw": x_hat_raw,
            "x_hat": x_hat_refined,
            "feature": dec_feature,
            "refined_feature": getattr(self.cloud_decoder, "_last_refined_feature", dec_feature),
        }
        if ctx_t_light is not None:
            out_dict["ctx_t_light"] = ctx_t_light
        if ctx_t_cloud is not None:
            out_dict["ctx_t_cloud"] = ctx_t_cloud
        if ctx_edge_up is not None:
            out_dict["ctx_edge_up"] = ctx_edge_up
        if light_next_feature is not None:
            out_dict["light_feature"] = light_next_feature
        if anchor_feat_out is not None:
            out_dict["anchor_feature"] = anchor_feat_out
        return out_dict

    # ----- Real `.bin` Bitstream Compression & Decompression -----

    @torch.no_grad()
    def compress(
        self,
        x: torch.Tensor,
        qp: int,
        fp16_encoder: bool = False,
    ) -> Dict[str, Union[bytes, torch.Tensor]]:
        """Compress padded frame `x` into a DCVC-RT-compatible rANS bitstream.

        When `light_dpb=True` (v.3), Edge NEVER executes CloudDecoder's heavy
        256-ch `feature_extractor` or `decoder`; it runs only `EdgeEncoder` +
        `EdgeLightStateUpdater` + FP32 Entropy Model.
        """
        device = x.device
        ref = self.enc_dpb[0]

        with torch_ops_context():
            if self.light_dpb:
                # Keep shared light-loop strictly float32 so Edge & Cloud ctx_t_light are bit-exact
                self.edge_encoder.set_light_loop_dtype(torch.float32)
                ctx_edge, ctx_t_light = self.edge_encoder.extract_light_context(
                    ref_frame=ref.frame,
                    ref_feature=ref.feature,
                    qp=qp,
                    dtype=torch.float32,
                )

                enc_dtype = torch.float16 if fp16_encoder else torch.float32
                if next(self.edge_encoder.encoder.parameters()).dtype != enc_dtype:
                    self.edge_encoder.encoder.to(dtype=enc_dtype)
                    self.edge_encoder.q_encoder.data = self.edge_encoder.q_encoder.data.to(dtype=enc_dtype)
                if self.edge_encoder.ctx_up is not None and next(self.edge_encoder.ctx_up.parameters()).dtype != enc_dtype:
                    self.edge_encoder.ctx_up.to(dtype=enc_dtype)

                q_enc = _select_q_param(self.edge_encoder.q_encoder, qp, x.shape[0], device, enc_dtype)
                ctx_for_enc = ctx_edge.to(dtype=enc_dtype)
                if self.edge_encoder.ctx_up is not None:
                    ctx_for_enc = self.edge_encoder.ctx_up(ctx_for_enc)
                y_raw = self.edge_encoder.encoder(
                    x.to(dtype=enc_dtype), ctx_for_enc, q_enc
                )
                y = y_raw.to(dtype=torch.float32)

                # Entropy Model strictly in float32 using Edge's ctx_t_light
                hyper_inp = self.cloud_decoder.pad_for_y(y)
                z = self.cloud_decoder.hyper_encoder(hyper_inp)
                z_hat, z_hat_write = round_and_to_int8(z)

                ctx_t_ent = (
                    self.cloud_decoder.det_boundary.quantize_ctx(ctx_t_light)
                    if self.cloud_decoder.det_boundary is not None
                    else ctx_t_light
                )
                params = self.cloud_decoder._snap_params_det(
                    self.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t_ent)
                )
                if self.cloud_decoder.sem_single_scale:
                    y_q_all, s_all, y_hat = self.cloud_decoder.compress_prior_sem_single_scale(
                        y, params, self.cloud_decoder._spatial_prior_callable()
                    )
                    light_next = self.edge_encoder.update_light_state(y_hat, ctx_edge, qp=qp)
                    self.cloud_decoder.entropy_coder.reset()
                    self.cloud_decoder.bit_estimator_z.encode_z(z_hat_write, qp)
                    self.cloud_decoder.gaussian_encoder.encode_y(y_q_all, s_all)
                    self.cloud_decoder.entropy_coder.flush()
                    bit_stream = self.cloud_decoder.entropy_coder.get_encoded_stream()
                else:
                    y_q_w_0, y_q_w_1, s_w_0, s_w_1, y_hat = self.cloud_decoder.compress_prior_2x(
                        y, params, self.cloud_decoder._spatial_prior_callable()
                    )
                    # Lightweight Edge state update (ZERO heavy CloudDecoder calls!)
                    light_next = self.edge_encoder.update_light_state(y_hat, ctx_edge, qp=qp)
                    # rANS Bitstream Encoding
                    self.cloud_decoder.entropy_coder.reset()
                    self.cloud_decoder.bit_estimator_z.encode_z(z_hat_write, qp)
                    self.cloud_decoder.gaussian_encoder.encode_y(y_q_w_0, s_w_0)
                    self.cloud_decoder.gaussian_encoder.encode_y(y_q_w_1, s_w_1)
                    self.cloud_decoder.entropy_coder.flush()
                    bit_stream = self.cloud_decoder.entropy_coder.get_encoded_stream()

                if device.type == "cuda":
                    torch.cuda.synchronize(device=device)

                self.add_enc_ref_frame(light_next, None)
            else:
                # v.1 / v.2 path
                enc_dtype = torch.float16 if fp16_encoder else torch.float32
                if next(self.edge_encoder.parameters()).dtype != enc_dtype:
                    self.edge_encoder.to(dtype=enc_dtype)
                x_enc = x.to(dtype=enc_dtype)
                ref_frame_enc = ref.frame.to(dtype=enc_dtype) if ref.frame is not None else None
                ref_feat_enc = ref.feature.to(dtype=enc_dtype) if ref.feature is not None else None

                y_raw = self.edge_encoder(
                    x_enc,
                    ref_frame=ref_frame_enc,
                    ref_feature=ref_feat_enc,
                    qp=qp,
                )

                y = y_raw.to(dtype=torch.float32)
                q_decoder = self.cloud_decoder.q_decoder[qp : qp + 1].to(device=device, dtype=torch.float32)
                q_feature = self.cloud_decoder.q_feature[qp : qp + 1].to(device=device, dtype=torch.float32)

                feature_ctx = self.cloud_decoder.apply_feature_adaptor_from_dpb(self.enc_dpb).to(
                    dtype=torch.float32
                )
                ctx, ctx_t = self.cloud_decoder.feature_extractor(feature_ctx, q_feature)

                hyper_inp = self.cloud_decoder.pad_for_y(y)
                z = self.cloud_decoder.hyper_encoder(hyper_inp)
                z_hat, z_hat_write = round_and_to_int8(z)

                params = self.cloud_decoder.res_prior_param_decoder(z_hat, ctx_t)
                y_q_w_0, y_q_w_1, s_w_0, s_w_1, y_hat = self.cloud_decoder.compress_prior_2x(
                    y, params, self.cloud_decoder.y_spatial_prior
                )

                feature_next = self.cloud_decoder.decoder(y_hat, ctx, q_decoder)

                self.cloud_decoder.entropy_coder.reset()
                self.cloud_decoder.bit_estimator_z.encode_z(z_hat_write, qp)
                self.cloud_decoder.gaussian_encoder.encode_y(y_q_w_0, s_w_0)
                self.cloud_decoder.gaussian_encoder.encode_y(y_q_w_1, s_w_1)
                self.cloud_decoder.entropy_coder.flush()
                bit_stream = self.cloud_decoder.entropy_coder.get_encoded_stream()

                if device.type == "cuda":
                    torch.cuda.synchronize(device=device)

                self.add_enc_ref_frame(feature_next, None)

        return {
            "bit_stream": bit_stream,
            "y": y,
            "y_hat": y_hat,
        }

    @torch.no_grad()
    def decompress(self, bit_stream: bytes, sps: Dict, qp: int) -> Dict[str, torch.Tensor]:
        """Decompress `.bin` bitstream using CloudDecoder (float32) + Cloud Refinement."""
        if self.light_dpb:
            with torch_ops_context():
                self.edge_encoder.set_light_loop_dtype(torch.float32)
                lref = self.dec_light_dpb[0]
                ctx_edge, ctx_t_light = self.edge_encoder.extract_light_context(
                    ref_frame=lref.frame,
                    ref_feature=lref.feature,
                    qp=qp,
                    dtype=torch.float32,
                )
            dec_out = self.cloud_decoder.decompress(
                bit_stream=bit_stream,
                sps=sps,
                qp=qp,
                external_ctx_t=ctx_t_light,
                external_ctx_edge=ctx_edge if self.ctx_fusion else None,
            )
            with torch_ops_context():
                light_next = self.edge_encoder.update_light_state(
                    dec_out["y_hat"].to(dtype=torch.float32), ctx_edge, qp=qp
                )
            self._push_dpb(self.dec_light_dpb, self.cloud_decoder.curr_poc, light_next, None)
            return dec_out
        return self.cloud_decoder.decompress(bit_stream=bit_stream, sps=sps, qp=qp)


# ---------------------------------------------------------------------------
# Teacher Helper for Official Pretrained DCVC-RT `DMC`
# ---------------------------------------------------------------------------


@torch.no_grad()
def teacher_encode_latent(
    teacher_dmc: DMC,
    x: torch.Tensor,
    ref_frame: Optional[torch.Tensor] = None,
    ref_feature: Optional[torch.Tensor] = None,
    qp: Union[int, torch.Tensor] = 32,
    return_teacher_feature: bool = False,
) -> Dict[str, torch.Tensor]:
    """Run frozen official DCVC-RT `DMC` encoder to obtain ground-truth `y_teacher`.

    Supports arbitrary batch sizes (`B >= 1`) and scalar or batched `qp`.
    """
    orig_h, orig_w = x.shape[-2], x.shape[-1]
    pad_r, pad_b = CompressionModel.get_padding_size(orig_h, orig_w, 16)
    x_in = replicate_pad(x, pad_b, pad_r) if (pad_r > 0 or pad_b > 0) else x

    ref_frame_in = ref_frame
    if ref_frame_in is not None and (pad_r > 0 or pad_b > 0):
        ref_frame_in = replicate_pad(ref_frame_in, pad_b, pad_r)

    B = x_in.shape[0]
    device = x_in.device
    dtype = torch.float32

    q_encoder = _select_q_param(teacher_dmc.q_encoder, qp, B, device, dtype)
    q_feature = _select_q_param(teacher_dmc.q_feature, qp, B, device, dtype)

    with torch_ops_context(), torch.amp.autocast(device_type=device.type, enabled=False):
        x_f32 = x_in.to(dtype=dtype)
        if ref_feature is not None:
            feat = teacher_dmc.feature_adaptor_p(ref_feature.to(dtype=dtype))
        elif ref_frame_in is not None:
            feat = teacher_dmc.feature_adaptor_i(F.pixel_unshuffle(ref_frame_in.to(dtype=dtype), 8))
        else:
            feat = teacher_dmc.feature_adaptor_i(F.pixel_unshuffle(x_f32, 8))

        ctx, ctx_t = teacher_dmc.feature_extractor(feat, q_feature)
        y_teacher = teacher_dmc.encoder.forward_torch(
            F.pixel_unshuffle(x_f32, 8), ctx, q_encoder
        )
        t_feat = None
        if return_teacher_feature:
            q_decoder = _select_q_param(teacher_dmc.q_decoder, qp, B, device, dtype)
            t_feat = teacher_dmc.decoder.forward_torch(y_teacher, ctx, q_decoder)

    res = {
        "y_teacher": y_teacher,
        "ctx": ctx,
        "ctx_t": ctx_t,
    }
    if t_feat is not None:
        res["teacher_feature"] = t_feat
    return res
