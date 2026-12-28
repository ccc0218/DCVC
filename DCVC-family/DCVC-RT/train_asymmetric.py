# Copyright (c) AsymmetricDCVC Refactoring based on DCVC-RT (Microsoft Corporation).
# Licensed under the MIT License.

"""Two-Stage Feature Distillation & Rate-Distortion Fine-Tuning for AsymmetricDCVC.

Stage 1 (Feature Alignment Distillation, --stage 1):
    Loss_KD = MSE(y_student, y_teacher) + 0.1 * MSE(x_hat_student, x_gt)

Stage 2 (End-to-End Rate-Distortion Fine-Tuning, --stage 2):
    Loss_RD = R(y_hat) + lambda(qp) * MSE(x_hat_refined, x_gt)

Backbone runs with `torch.amp.autocast('cuda', dtype=torch.bfloat16)` while the
frozen DCVC-RT Entropy Model is strictly kept in `float32`. Only `EdgeEncoder`
and `RefinementNet` receive gradient updates.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.models.asymmetric_dcvc import (
    AsymmetricDCVC,
    set_customized_cuda_inference,
    teacher_encode_latent,
    torch_ops_context,
)
from src.models.image_model import DMCI
from src.models.video_model import DMC, qp_shift
from src.utils.common import create_folder, get_state_dict
from src.utils.transforms import rgb2ycbcr, ycbcr2rgb


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AsymmetricDCVC (Stage 1: KD Distillation, Stage 2: R-D Fine-Tuning)"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="",
        help="Path to Vimeo-90K root (contains sequences/) or a folder of video frames.",
    )
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default="./checkpoints/cvpr2025_video.pth.tar",
        help="Path to official pretrained DCVC-RT video checkpoint (DMC).",
    )
    parser.add_argument(
        "--pretrained_i_ckpt",
        type=str,
        default="./checkpoints/cvpr2025_image.pth.tar",
        help="Path to official pretrained DCVC-RT image checkpoint (DMCI) for realistic I-frame training.",
    )
    parser.add_argument(
        "--use_dmci_iframe",
        action="store_true",
        help="Compress clip[:,0] with frozen official DMCI at base_qp instead of feeding lossless GT frame (v.3.3).",
    )
    parser.add_argument(
        "--hierarchical_qp",
        action="store_true",
        help="Use exact DCVC-RT hierarchical index_map=[0,1,0,2,0,2,0,2] and lambda(curr_qp) (v.3.3).",
    )
    parser.add_argument(
        "--train_refresh_prob",
        type=float,
        default=0.0,
        help="Probability of simulating Cloud use_ada_i refresh at t=9 during seq>=11 training (v.3.3=0.5).",
    )
    parser.add_argument(
        "--static_prob",
        type=float,
        default=0.0,
        help="Probability of static/slow-motion clip augmentation to eliminate static-scene drift (v.3.3=0.15).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Optional student checkpoint (.pth) to resume from (e.g., Stage 1 ckpt for Stage 2).",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Training stage: 1 = Feature/Multi-Point KD, 2 = Joint R-D, 3 = Long-Sequence R-D.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./checkpoints/asymmetric",
        help="Directory to save checkpoints and training logs.",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial AdamW learning rate.")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum cosine-annealing LR.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max gradient L2 norm.")
    parser.add_argument(
        "--crop_size",
        type=int,
        default=256,
        help="Random spatial crop size (must be divisible by 64).",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=3,
        help="Number of consecutive frames per clip (>= 2; 3 trains both adaptor_i and adaptor_p).",
    )
    parser.add_argument("--qp_min", type=int, default=0, help="Minimum base QP in [0, 63].")
    parser.add_argument("--qp_max", type=int, default=63, help="Maximum base QP in [0, 63].")
    parser.add_argument(
        "--lambda_min",
        type=float,
        default=85.0,
        help="DCVC-RT Stage-2 R-D lambda at qp=0 (for [0, 1] MSE).",
    )
    parser.add_argument(
        "--lambda_max",
        type=float,
        default=7680.0,
        help="DCVC-RT Stage-2 R-D lambda at qp=63 (for [0, 1] MSE).",
    )
    parser.add_argument(
        "--colorspace",
        type=str,
        choices=["ycbcr", "rgb"],
        default="ycbcr",
        help="Training colorspace (`ycbcr` matches official DCVC-RT pretrained weights).",
    )
    parser.add_argument("--channel_scale", type=float, default=0.5, help="EdgeEncoder channel ratio.")
    parser.add_argument(
        "--y_mid_channels",
        type=int,
        default=0,
        help="Optional override for EdgeContextualEncoder bottleneck channels before out_proj (0=auto, v.2=96).",
    )
    parser.add_argument(
        "--refine_mode",
        type=str,
        choices=["pixel", "feature", "wca_large", "super_ltr"],
        default="pixel",
        help="Refinement mode: 'pixel' (v.1), 'feature' (v.2), 'wca_large' (v.3-v.7), or 'super_ltr' (v.8 DualRef-WCA+1/4 Detail).",
    )
    parser.add_argument(
        "--light_dpb",
        action="store_true",
        help="Enable v.3/v.3.1 true asymmetric decoupling: EdgeLightStateUpdater replaces heavy CloudDecoder loop on Edge.",
    )
    parser.add_argument(
        "--light_updater_blocks",
        type=int,
        default=1,
        help="Number of DSC blocks in EdgeLightStateUpdater (v.3=1, v.3.1=3 with QP modulation).",
    )
    parser.add_argument(
        "--fe_part1_blocks",
        type=int,
        default=2,
        help="Number of DSC blocks in EdgeFeatureExtractor.conv1 feeding ctx_t_light (v.3=2, v.3.1=3).",
    )
    parser.add_argument(
        "--fe_part2_blocks",
        type=int,
        default=4,
        help="Number of DSC blocks in EdgeFeatureExtractor.conv2 feeding ctx_edge (v.3=4, v.5=2).",
    )
    parser.add_argument(
        "--pretrained_edge_enc",
        action="store_true",
        help="v.5: Keep full pretrained 256-ch DCVC-RT Encoder (59.85G) on Edge + 128->256 ctx_up.",
    )
    parser.add_argument(
        "--pretrained_edge_loop",
        action="store_true",
        help="v.8: Full 256-ch Pretrained-Subspace Structured-Depth Edge Loop (FE 2+2 + Enc 3 + StateDec 1).",
    )
    parser.add_argument(
        "--kd_state_weight",
        type=float,
        default=0.0,
        help="v.8 Stage 1: State-feature alignment KD weight MSE(light_feature, teacher_feature).",
    )
    parser.add_argument(
        "--int16_range_reg",
        type=float,
        default=0.0,
        help="v.8 Stage 2/3: Activation range regularization keeping shared loop within Pure-INT16 [-48, 48] safe margin.",
    )
    parser.add_argument(
        "--gated_light_dpb",
        action="store_true",
        help="v.6: MLVC-inspired hardware-friendly hard-sigmoid gated residual memory in EdgeLightStateUpdater.",
    )
    parser.add_argument(
        "--dilated_edge_fe",
        action="store_true",
        help="v.6: Alternating d=2 dilated 3x3 depthwise conv in EdgeFE.conv2 (0 extra MACs, wider motion RF).",
    )
    parser.add_argument(
        "--warm_start_partial",
        action="store_true",
        help="Allow partial state_dict warm-start from prior version checkpoint (e.g. v.5 -> v.6).",
    )
    parser.add_argument(
        "--dual_colorspace_loss",
        action="store_true",
        help="Use combined distortion loss: (1-w)*MSE(YCbCr) + w*MSE(RGB).",
    )
    parser.add_argument(
        "--rgb_loss_weight",
        type=float,
        default=0.5,
        help="RGB MSE weight w when --dual_colorspace_loss is enabled (v.3=0.5, v.3.1=0.25).",
    )
    parser.add_argument(
        "--kd_bpp_weight",
        type=float,
        default=0.0,
        help="Optional bitrate regularization weight during Stage 1 KD (v.3.1=0.15 prevents ctx_t_light bpp spike).",
    )
    parser.add_argument(
        "--ctx_fusion",
        action="store_true",
        help="Enable v.3.2 Cloud-side Context Fusion (fuses Edge ctx_edge into Cloud ctx + unfreezes Cloud FE, 0 Edge MACs).",
    )
    parser.add_argument(
        "--ctx_align_weight",
        type=float,
        default=0.0,
        help="Optional Stage 2/3 ctx_t_light -> ctx_t_cloud alignment regularization weight (v.3.2=0.2 prevents F8..F31 chroma drift).",
    )
    parser.add_argument(
        "--qat_int8",
        action="store_true",
        help="Enable v.4 LSQ W8A8 INT8 Quantization-Aware Training on EdgeContextualEncoder (Xavier NX 21 TOPS INT8).",
    )
    parser.add_argument(
        "--det_entropy_grid",
        action="store_true",
        help="Enable v.4 Cross-Platform Deterministic INT16/64-Scale Entropy Boundary (DCVC-RT Sec.4.5 + MLVC).",
    )
    parser.add_argument(
        "--sem_single_scale",
        action="store_true",
        help="Enable v.7 DCVC-UF Streamlined Entropy Model (Single-Step Scale + 2-Step Progressive Mean, 1 rANS call).",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=1,
        help="Gradient accumulation steps (allows effective batch_size=8 at half peak VRAM).",
    )
    parser.add_argument(
        "--bptt_steps",
        type=int,
        default=2,
        help="Truncated BPTT horizon for Edge light_feature (and Cloud ref_feature when > 2, v.5.1=4).",
    )
    parser.add_argument("--refine_channels", type=int, default=32, help="RefinementNet hidden channels.")
    parser.add_argument("--refine_blocks", type=int, default=4, help="Number of NAFBlocks in RefinementNet.")
    parser.add_argument(
        "--unfreeze_cloud",
        action="store_true",
        help="Unfreeze CloudDecoder synthesis & entropy priors in Stage 2 (v.2 joint fine-tuning).",
    )
    parser.add_argument(
        "--cloud_lr",
        type=float,
        default=2e-5,
        help="Differential learning rate for unfrozen CloudDecoder parameters.",
    )
    parser.add_argument(
        "--yuv611_loss",
        action="store_true",
        help="Use YUV 6:1:1 weighted MSE distortion (MobileNVC Eq. 4) instead of 1:1:1.",
    )
    parser.add_argument(
        "--yuv_weights",
        type=float,
        nargs=3,
        default=None,
        help="Optional explicit Y U V MSE weights (e.g., --yuv_weights 2 1 1). Overrides --yuv611_loss.",
    )
    parser.add_argument(
        "--temporal_tau",
        type=float,
        default=1.0,
        help="Exponential P-frame loss modulation factor tau (MobileNVC Tab. 3: 1.2; 1.0=equal weights).",
    )
    parser.add_argument(
        "--version_name",
        type=str,
        default="",
        help="Optional version prefix for checkpoints/logs (e.g., Asymmetric_DCVC-RT_v.2).",
    )
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument(
        "--use_thread_loader",
        action="store_true",
        help="Use multithreaded in-process batch loader (avoids Docker /dev/shm Bus errors).",
    )
    parser.add_argument("--log_interval", type=int, default=50, help="Steps between progress logs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no_bf16",
        action="store_true",
        help="Disable bfloat16 autocast and train entirely in float32.",
    )
    parser.add_argument(
        "--sanity_check",
        action="store_true",
        help="Run a 1-batch synthetic 1080p training & gradient verification step and exit.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dataset Supporting Vimeo-90K & General Video Frame Folders
# ---------------------------------------------------------------------------


def _list_sorted_images(folder: Path) -> List[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


class VideoSequenceDataset(Dataset):
    """Loads multi-frame clips from either Vimeo-90K or arbitrary frame directories."""

    def __init__(
        self,
        dataset_dir: str,
        crop_size: int = 256,
        seq_len: int = 3,
        colorspace: str = "ycbcr",
        static_prob: float = 0.0,
    ):
        super().__init__()
        self.crop_size = crop_size
        self.seq_len = max(2, seq_len)
        self.colorspace = colorspace
        self.static_prob = float(static_prob)

        # Support comma-separated multi-dataset specs: "dirA:4,dirB:4,dirC:1"
        self.clips: List[List[Path]] = []
        for raw_spec in [s.strip() for s in dataset_dir.split(",") if s.strip()]:
            if ":" in raw_spec and raw_spec.rsplit(":", 1)[1].isdigit():
                path_str, rep_str = raw_spec.rsplit(":", 1)
                repeat = max(1, int(rep_str))
            else:
                path_str, repeat = raw_spec, 1
            root = Path(path_str)
            if not root.exists():
                raise FileNotFoundError(f"Dataset directory does not exist: {root}")
            found = self._discover_clips(root)
            print(f"[Data] Source '{root}': {len(found)} clips x{repeat} = {len(found) * repeat}")
            for _ in range(repeat):
                self.clips.extend(found)

        if len(self.clips) == 0:
            raise RuntimeError(
                f"No valid frame sequences (length >= 2) found under {dataset_dir}. "
                f"Expected Vimeo-90K/BVI (`sequences/...`) or image folders."
            )

    def _discover_clips(self, root: Path) -> List[List[Path]]:
        clips: List[List[Path]] = []

        # Case 1: Vimeo-90K / BVI septuplet/triplet with list file
        seq_root = root / "sequences"
        for list_name in ("sep_trainlist.txt", "tri_trainlist.txt"):
            list_file = root / list_name
            if list_file.is_file() and seq_root.is_dir():
                with open(list_file, "r", encoding="utf-8") as f:
                    for line in f:
                        rel = line.strip()
                        if not rel:
                            continue
                        clip_dir = seq_root / rel
                        if clip_dir.is_dir():
                            imgs = _list_sorted_images(clip_dir)
                            if len(imgs) >= 2:
                                clips.append(imgs)
                if clips:
                    return clips

        # Case 2: Vimeo-90K sequences/ without list file or generic nested frame folders
        search_root = seq_root if seq_root.is_dir() else root

        # Check if search_root itself directly contains a sequence of frames
        direct_imgs = _list_sorted_images(search_root)
        if len(direct_imgs) >= 2:
            # Slice long single-folder sequences into overlapping clips
            step = max(1, self.seq_len - 1)
            for i in range(0, len(direct_imgs) - 1, step):
                sub = direct_imgs[i : i + max(self.seq_len, 2)]
                if len(sub) >= 2:
                    clips.append(sub)
            return clips

        # Otherwise recursively find leaf directories containing frame images
        for dirpath, _, filenames in os.walk(search_root):
            imgs = sorted(
                Path(dirpath) / fn
                for fn in filenames
                if Path(fn).suffix.lower() in IMAGE_EXTS
            )
            if len(imgs) >= 2:
                clips.append(imgs)
        return clips

    def __len__(self) -> int:
        return len(self.clips)

    def _load_rgb_tensor(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __getitem__(self, idx: int) -> torch.Tensor:
        frame_paths = self.clips[idx]
        n_avail = len(frame_paths)

        if n_avail >= self.seq_len:
            start = random.randint(0, n_avail - self.seq_len)
            chosen = frame_paths[start : start + self.seq_len]
        else:
            # Repeat last frame if folder only has 2 frames and seq_len > 2
            chosen = list(frame_paths) + [frame_paths[-1]] * (self.seq_len - n_avail)

        # Static-camera / slow-motion / semi-static surveillance augmentation
        # (teaches zero-drift & static background skipping on Class E / HoneyBee / BQTerrace / IPCam)
        do_semi_static = False
        if self.static_prob > 0.0:
            r_aug = random.random()
            if r_aug < self.static_prob * 0.35:
                chosen = [chosen[0]] * self.seq_len
            elif r_aug < self.static_prob * 0.65:
                chosen = [chosen[i // 3] for i in range(self.seq_len)]
            elif r_aug < self.static_prob:
                do_semi_static = True

        # Cache identical paths to avoid redundant PNG decoding on repeated static frames
        cache = {}
        frames = []
        for p in chosen:
            if p not in cache:
                cache[p] = self._load_rgb_tensor(p)
            frames.append(cache[p])
        clip = torch.stack(frames, dim=0)  # (T, 3, H, W)

        _, _, H, W = clip.shape
        # Pad if image is smaller than crop_size
        if H < self.crop_size or W < self.crop_size:
            pad_h = max(0, self.crop_size - H)
            pad_w = max(0, self.crop_size - W)
            clip = F.pad(clip, (0, pad_w, 0, pad_h), mode="replicate")
            _, _, H, W = clip.shape

        top = random.randint(0, H - self.crop_size)
        left = random.randint(0, W - self.crop_size)
        clip = clip[:, :, top : top + self.crop_size, left : left + self.crop_size]

        # Random horizontal flip consistently across all frames in clip
        if random.random() < 0.5:
            clip = torch.flip(clip, dims=[-1])

        if do_semi_static and self.seq_len >= 2:
            # Freeze 65%-85% background from frame 0 while a random foreground box moves naturally
            cs = self.crop_size
            box_h = random.randint(cs // 4, int(cs * 0.55))
            box_w = random.randint(cs // 4, int(cs * 0.55))
            y0 = random.randint(0, cs - box_h)
            x0 = random.randint(0, cs - box_w)
            bg = clip[0:1].expand_as(clip).clone()
            bg[:, :, y0 : y0 + box_h, x0 : x0 + box_w] = clip[:, :, y0 : y0 + box_h, x0 : x0 + box_w]
            clip = bg

        if self.colorspace == "ycbcr":
            clip = rgb2ycbcr(clip)

        return clip


class ThreadedBatchLoader:
    """In-process multithreaded DataLoader avoiding /dev/shm IPC limits in Docker.

    PIL PNG decoding releases the Python GIL, so a small ThreadPoolExecutor +
    bounded prefetch queue overlaps disk I/O with GPU compute at 0 /dev/shm cost.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 4,
        drop_last: bool = True,
        prefetch_batches: int = 4,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = max(1, num_workers)
        self.drop_last = drop_last
        self.prefetch_batches = max(2, prefetch_batches)

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
        n_batches = len(self)
        batches = [
            indices[i * self.batch_size : (i + 1) * self.batch_size]
            for i in range(n_batches)
        ]

        q: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)
        sentinel = object()
        stop_event = threading.Event()

        def producer():
            try:
                with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                    for batch_idx in batches:
                        if stop_event.is_set():
                            break
                        samples = list(pool.map(self.dataset.__getitem__, batch_idx))
                        q.put(torch.stack(samples, dim=0))
            except Exception as exc:
                q.put(exc)
            finally:
                q.put(sentinel)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_event.set()
            t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# DCVC-RT Lambda Schedule & Loss Functions
# ---------------------------------------------------------------------------


def compute_lambda_from_qp(
    qp: torch.Tensor,
    lambda_min: float = 85.0,
    lambda_max: float = 7680.0,
    max_qp: int = 63,
    max_clamp: int = 63,
) -> torch.Tensor:
    """DCVC-RT exponential QP-to-lambda schedule for MSE in [0, 1].

    lambda(qp) = lambda_min * (lambda_max / lambda_min) ** (qp / 63)
    """
    qp_clamped = torch.clamp(qp.float(), 0.0, float(max_clamp))
    ratio = lambda_max / lambda_min
    return lambda_min * torch.pow(
        torch.tensor(ratio, device=qp.device, dtype=torch.float32),
        qp_clamped / float(max_qp),
    )


@torch.no_grad()
def dmci_reconstruct_batch(
    i_net: DMCI,
    x: torch.Tensor,
    base_qp: torch.Tensor,
) -> torch.Tensor:
    """Fast batched frozen official DMCI I-frame reconstruction (pure PyTorch, exact match to inference)."""
    device = x.device
    qp_idx = base_qp.clamp(0, i_net.q_scale_enc.shape[0] - 1)
    with torch_ops_context(), torch.amp.autocast(device_type=device.type, enabled=False):
        x_f32 = x.float()
        q_enc = i_net.q_scale_enc[qp_idx].to(device=device, dtype=torch.float32)
        q_dec = i_net.q_scale_dec[qp_idx].to(device=device, dtype=torch.float32)
        y = i_net.enc(x_f32, q_enc)
        y_pad = i_net.pad_for_y(y)
        z = i_net.hyper_enc(y_pad)
        z_hat = torch.clamp(torch.round(z), -128.0, 127.0)
        params = i_net.y_prior_fusion(i_net.hyper_dec(z_hat))
        _, _, yH, yW = y.shape
        params = params[:, :, :yH, :yW].contiguous()

        q_enc_y, q_dec_y, scales, means = i_net.separate_prior(params, False)
        common_params = i_net.y_spatial_prior_reduction(params)
        B, C, H, W = y.size()
        mask_0, mask_1, mask_2, mask_3 = i_net.get_mask_4x(B, C, H, W, torch.float32, device)
        y_s = y * q_enc_y
        _, _, y_hat_0, _ = i_net.process_with_mask(y_s, scales, means, mask_0)
        y_hat_so_far = y_hat_0
        for adaptor, mask in (
            (i_net.y_spatial_prior_adaptor_1, mask_1),
            (i_net.y_spatial_prior_adaptor_2, mask_2),
            (i_net.y_spatial_prior_adaptor_3, mask_3),
        ):
            sc, mn = i_net.y_spatial_prior(
                adaptor(torch.cat((y_hat_so_far, common_params), dim=1))
            ).chunk(2, 1)
            _, _, y_hat_k, _ = i_net.process_with_mask(y_s, sc, mn, mask)
            y_hat_so_far = y_hat_so_far + y_hat_k
        y_hat = y_hat_so_far * q_dec_y
        x_hat = i_net.dec(y_hat, q_dec).clamp_(0.0, 1.0)
    return x_hat


def verify_freeze_integrity(model: AsymmetricDCVC) -> None:
    """Assert that every frozen CloudDecoder pretrained parameter has requires_grad=False
    and no accumulated gradients."""
    for name, param in model.frozen_named_parameters():
        if param.requires_grad:
            raise AssertionError(f"Frozen CloudDecoder parameter leaked requires_grad=True: {name}")
        if param.grad is not None:
            raise AssertionError(f"Frozen CloudDecoder parameter received non-None grad: {name}")


def run_train_step(
    student: AsymmetricDCVC,
    teacher: Optional[DMC],
    clip: torch.Tensor,
    stage: int,
    qp_min: int,
    qp_max: int,
    lambda_min: float,
    lambda_max: float,
    use_bf16: bool,
    yuv611_loss: bool = False,
    temporal_tau: float = 1.0,
    yuv_weights: Optional[Tuple[float, float, float]] = None,
    dual_colorspace_loss: bool = False,
    rgb_loss_weight: float = 0.5,
    kd_bpp_weight: float = 0.0,
    ctx_align_weight: float = 0.0,
    i_net: Optional[DMCI] = None,
    hierarchical_qp: bool = False,
    train_refresh_prob: float = 0.0,
    bptt_steps: int = 2,
    kd_state_weight: float = 0.0,
    int16_range_reg: float = 0.0,
) -> Tuple[torch.Tensor, dict]:
    """Execute one multi-frame forward + loss computation for Stage 1, 2, or 3.

    Args:
        clip: `(B, T, 3, H, W)` tensor in `[0, 1]`.
    """
    device = clip.device
    B, T, _, _, _ = clip.shape
    assert T >= 2, "Need at least 2 frames (ref + target) per training clip."

    base_qp = torch.randint(qp_min, qp_max + 1, (B,), device=device, dtype=torch.long)
    amp_enabled = use_bf16 and (device.type == "cuda")

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    metrics = {"loss": 0.0, "kd_y": 0.0, "mse_x": 0.0, "bpp": 0.0, "psnr": 0.0}

    # Realistic DMCI-compressed I-frame when i_net is supplied (v.3.3+)
    if i_net is not None:
        init_frame = dmci_reconstruct_batch(i_net, clip[:, 0], base_qp)
    else:
        init_frame = clip[:, 0]

    ref_frame: Optional[torch.Tensor] = init_frame
    ref_feature: Optional[torch.Tensor] = None
    light_ref_frame: Optional[torch.Tensor] = init_frame
    light_ref_feature: Optional[torch.Tensor] = None
    prev_cloud_feat: Optional[torch.Tensor] = None
    anchor_cloud_feat: Optional[torch.Tensor] = None
    prev_x_hat: Optional[torch.Tensor] = init_frame
    num_p_frames = T - 1

    # Official DCVC-RT hierarchical index_map: F1/F9 get +8 QP, F3/F5/F7 get +4 QP
    index_map = [0, 1, 0, 2, 0, 2, 0, 2]
    do_mid_refresh = bool(train_refresh_prob > 0.0 and T >= 11 and random.random() < train_refresh_prob)
    refresh_t = random.choice([9, 17]) if (do_mid_refresh and T >= 19) else 9

    # Normalized exponential P-frame weights w_t = tau^(t-1) (MobileNVC Sec. 3.3)
    raw_weights = [float(temporal_tau) ** i for i in range(num_p_frames)]
    w_sum = sum(raw_weights)
    frame_weights = [w / w_sum for w in raw_weights]

    for t in range(1, T):
        x_gt = clip[:, t]
        if hierarchical_qp:
            shift_val = qp_shift[index_map[t % 8]]
        else:
            shift_val = qp_shift[(t - 1) % len(qp_shift)]
        curr_qp = base_qp + shift_val

        # Simulate periodic Cloud use_ada_i refresh (mirrors reset_interval=32 at F33/F65)
        if do_mid_refresh and t == refresh_t and prev_x_hat is not None:
            ref_frame = prev_x_hat.detach().clamp(0.0, 1.0)
            ref_feature = None
            anchor_cloud_feat = None

        # Ground-truth Teacher latent & ctx_t (Stage 1 only) in float32
        y_teacher = None
        ctx_teacher = None
        ctx_t_teacher = None
        feat_teacher = None
        if stage == 1:
            assert teacher is not None
            t_out = teacher_encode_latent(
                teacher_dmc=teacher,
                x=x_gt,
                ref_frame=ref_frame,
                ref_feature=ref_feature,
                qp=curr_qp,
                return_teacher_feature=(kd_state_weight > 0.0),
            )
            y_teacher = t_out["y_teacher"]
            ctx_teacher = t_out["ctx"]
            ctx_t_teacher = t_out["ctx_t"]
            feat_teacher = t_out.get("teacher_feature", None)

        # Student forward: backbone in bf16 autocast, entropy model strictly in float32
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            s_out = student(
                x=x_gt,
                ref_frame=ref_frame,
                ref_feature=ref_feature,
                qp=curr_qp,
                use_noise=True,
                light_ref_frame=light_ref_frame,
                light_ref_feature=light_ref_feature,
                prev_cloud_feat=prev_cloud_feat,
                anchor_cloud_feat=anchor_cloud_feat,
            )

        y_student = s_out["y"].float()
        x_hat = s_out["x_hat"].float()
        x_gt_f32 = x_gt.float()
        bpp = s_out["bpp"].float()

        diff_sq = (x_hat - x_gt_f32).pow(2)
        if dual_colorspace_loss:
            # Combined YUV (+ optional luma-weighted YUV) + RGB MSE loss
            if yuv_weights is not None:
                wy, wu, wv = yuv_weights
                w_tot = wy + wu + wv
                mse_yuv = (
                    wy * diff_sq[:, 0].mean(dim=(1, 2))
                    + wu * diff_sq[:, 1].mean(dim=(1, 2))
                    + wv * diff_sq[:, 2].mean(dim=(1, 2))
                ) / w_tot
            else:
                mse_yuv = diff_sq.mean(dim=(1, 2, 3))
            rgb_hat = ycbcr2rgb(x_hat, clamp=False)
            rgb_gt = ycbcr2rgb(x_gt_f32, clamp=False)
            mse_rgb = (rgb_hat - rgb_gt).pow(2).mean(dim=(1, 2, 3))
            w_rgb = float(rgb_loss_weight)
            mse_per_sample = (1.0 - w_rgb) * mse_yuv + w_rgb * mse_rgb
        elif yuv_weights is not None:
            wy, wu, wv = yuv_weights
            w_tot = wy + wu + wv
            mse_y = diff_sq[:, 0].mean(dim=(1, 2))
            mse_u = diff_sq[:, 1].mean(dim=(1, 2))
            mse_v = diff_sq[:, 2].mean(dim=(1, 2))
            mse_per_sample = (wy * mse_y + wu * mse_u + wv * mse_v) / w_tot
        elif yuv611_loss:
            mse_y = diff_sq[:, 0].mean(dim=(1, 2))
            mse_u = diff_sq[:, 1].mean(dim=(1, 2))
            mse_v = diff_sq[:, 2].mean(dim=(1, 2))
            mse_per_sample = (6.0 * mse_y + mse_u + mse_v) / 8.0
        else:
            mse_per_sample = diff_sq.mean(dim=(1, 2, 3))
        mse_x = mse_per_sample.mean()

        if stage == 1:
            # Stage 1: Multi-Point + Rate-Aware Feature Alignment Distillation
            kd_y = F.mse_loss(y_student, y_teacher.float())
            step_loss = kd_y + 0.1 * mse_x
            if "ctx_t_light" in s_out and ctx_t_teacher is not None:
                kd_ctx = F.mse_loss(s_out["ctx_t_light"].float(), ctx_t_teacher.float())
                step_loss = step_loss + 1.0 * kd_ctx
            if "ctx_edge_up" in s_out and ctx_teacher is not None:
                kd_ctx_up = F.mse_loss(s_out["ctx_edge_up"].float(), ctx_teacher.float())
                step_loss = step_loss + 1.0 * kd_ctx_up
            if kd_state_weight > 0.0 and "light_feature" in s_out and feat_teacher is not None:
                kd_state = F.mse_loss(s_out["light_feature"].float(), feat_teacher.float())
                step_loss = step_loss + float(kd_state_weight) * kd_state
            if kd_bpp_weight > 0.0:
                step_loss = step_loss + float(kd_bpp_weight) * bpp
            metrics["kd_y"] += kd_y.item()
        else:
            # Stage 2 / Stage 3: End-to-End Rate-Distortion Fine-Tuning
            qp_for_lam = curr_qp if hierarchical_qp else base_qp
            lam = compute_lambda_from_qp(
                qp_for_lam,
                lambda_min=lambda_min,
                lambda_max=lambda_max,
                max_qp=63,
                max_clamp=71 if hierarchical_qp else 63,
            )
            step_loss = bpp + (lam * mse_per_sample).mean()
            if (
                ctx_align_weight > 0.0
                and "ctx_t_light" in s_out
                and "ctx_t_cloud" in s_out
            ):
                step_loss = step_loss + float(ctx_align_weight) * F.mse_loss(
                    s_out["ctx_t_light"].float(),
                    s_out["ctx_t_cloud"].detach().float(),
                )
            if int16_range_reg > 0.0:
                reg = torch.zeros((), device=device, dtype=torch.float32)
                if "ctx_t_light" in s_out:
                    reg = reg + F.relu(s_out["ctx_t_light"].float().abs() - 48.0).pow(2).mean()
                if "light_feature" in s_out:
                    reg = reg + F.relu(s_out["light_feature"].float().abs() - 48.0).pow(2).mean()
                step_loss = step_loss + float(int16_range_reg) * reg

        total_loss = total_loss + frame_weights[t - 1] * step_loss
        metrics["mse_x"] += mse_x.item()
        metrics["bpp"] += bpp.item()
        psnr_val = 10.0 * math.log10(1.0 / max(mse_x.item(), 1e-10))
        metrics["psnr"] += psnr_val

        # Advance Cloud DPB via truncated BPTT
        bptt_k = max(1, int(bptt_steps))
        ref_frame = None
        if bptt_k > 2 and (t % bptt_k) != 0:
            ref_feature = s_out["feature"].float()
            prev_cloud_feat = s_out["refined_feature"].detach().float()
        else:
            ref_feature = s_out["feature"].detach().float()
            prev_cloud_feat = s_out["refined_feature"].detach().float()
        prev_x_hat = x_hat.detach().float()
        if "anchor_feature" in s_out:
            anchor_cloud_feat = s_out["anchor_feature"].detach().float()

        # Advance Edge Light DPB (multi-step unrolled grad for EdgeLightStateUpdater)
        if "light_feature" in s_out:
            light_ref_frame = None
            lf = s_out["light_feature"].float()
            if (t % bptt_k) == 0:
                lf = lf.detach()
            light_ref_feature = lf
        else:
            light_ref_frame = None
            light_ref_feature = ref_feature

    metrics["loss"] = total_loss.item()
    metrics["kd_y"] /= num_p_frames
    metrics["mse_x"] /= num_p_frames
    metrics["bpp"] /= num_p_frames
    metrics["psnr"] /= num_p_frames
    return total_loss, metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_models(
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[AsymmetricDCVC, Optional[DMC]]:
    """Build Student (`AsymmetricDCVC`) and frozen Teacher (`DMC`)."""
    # Force pure PyTorch ops so autograd, bfloat16, and batch_size > 1 work reliably
    set_customized_cuda_inference(False)

    unfreeze_now = bool(args.unfreeze_cloud and args.stage >= 2)
    student = AsymmetricDCVC(
        channel_scale=args.channel_scale,
        y_mid_channels=args.y_mid_channels if args.y_mid_channels > 0 else None,
        refine_channels=args.refine_channels,
        refine_blocks=args.refine_blocks,
        refine_mode=args.refine_mode,
        unfreeze_cloud=unfreeze_now,
        light_dpb=args.light_dpb,
        light_updater_blocks=args.light_updater_blocks,
        fe_part1_blocks=args.fe_part1_blocks,
        fe_part2_blocks=args.fe_part2_blocks,
        pretrained_edge_enc=args.pretrained_edge_enc,
        gated_light_dpb=args.gated_light_dpb,
        dilated_edge_fe=args.dilated_edge_fe,
        ctx_fusion=args.ctx_fusion,
        qat_int8=args.qat_int8,
        det_entropy_grid=args.det_entropy_grid,
        sem_single_scale=args.sem_single_scale,
        pretrained_edge_loop=args.pretrained_edge_loop,
    )

    state_dict = None
    if args.pretrained_ckpt and os.path.isfile(args.pretrained_ckpt):
        print(f"[Init] Loading official DCVC-RT checkpoint: {args.pretrained_ckpt}")
        state_dict = get_state_dict(args.pretrained_ckpt)
        student.load_pretrained_dmc(state_dict, warm_start_qp=True)
    else:
        print(
            f"[Warn] Pretrained checkpoint not found at '{args.pretrained_ckpt}'. "
            "Using random weights (acceptable only for --sanity_check)."
        )

    if args.resume:
        print(f"[Init] Loading student checkpoint from: {args.resume} (partial={args.warm_start_partial})")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "student" in ckpt:
            student.load_student_state_dict(ckpt["student"], allow_partial=args.warm_start_partial)
        else:
            student.load_student_state_dict(ckpt, allow_partial=args.warm_start_partial)

    student = student.to(device)
    student.cloud_decoder.set_cloud_unfreeze(unfreeze_now)

    teacher = None
    if args.stage == 1:
        teacher = DMC()
        if state_dict is not None:
            teacher.load_state_dict(state_dict, strict=True)
        teacher = teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    trainable_cnt = sum(p.numel() for p in student.trainable_parameters())
    frozen_cnt = sum(p.numel() for _, p in student.frozen_named_parameters())
    print(
        f"[Model] Arch: y_mid={student.edge_encoder.ch_y_mid}, refine={args.refine_mode}({args.refine_channels}ch x{args.refine_blocks}), "
        f"light_dpb={args.light_dpb}, unfreeze_cloud={unfreeze_now} | "
        f"Trainable: {trainable_cnt / 1e6:.3f} M | Frozen: {frozen_cnt / 1e6:.3f} M"
    )
    return student, teacher


def run_training_sanity_check(args: argparse.Namespace, device: torch.device) -> None:
    """1-batch 1920x1080 synthetic training verification for both Stage 1 & Stage 2."""
    print("=" * 72)
    print(f"[Sanity Check] Running 1-batch 1920x1080 training test on {device} (bf16={not args.no_bf16})")
    print("=" * 72)

    student, teacher = build_models(args, device)
    if teacher is None:
        teacher = DMC().to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        student.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Synthetic 3-frame 1080p clip (B=1, T=3, C=3, H=1080, W=1920)
    clip = torch.rand((1, 3, 3, 1080, 1920), device=device, dtype=torch.float32)

    for stg in (1, 2):
        student.cloud_decoder.set_cloud_unfreeze(bool(args.unfreeze_cloud and stg == 2))
        optimizer = torch.optim.AdamW(
            student.trainable_param_groups(args.lr, args.cloud_lr),
            weight_decay=args.weight_decay,
        )
        student.train()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = run_train_step(
            student=student,
            teacher=teacher,
            clip=clip,
            stage=stg,
            qp_min=args.qp_min,
            qp_max=args.qp_max,
            lambda_min=args.lambda_min,
            lambda_max=args.lambda_max,
            use_bf16=not args.no_bf16,
            yuv611_loss=(args.yuv611_loss and stg >= 2),
            temporal_tau=(args.temporal_tau if stg >= 2 else 1.0),
            dual_colorspace_loss=(args.dual_colorspace_loss and stg >= 2),
            rgb_loss_weight=args.rgb_loss_weight,
            kd_bpp_weight=(args.kd_bpp_weight if stg == 1 else 0.0),
            ctx_align_weight=(args.ctx_align_weight if stg >= 2 else 0.0),
            kd_state_weight=(args.kd_state_weight if stg == 1 else 0.0),
            int16_range_reg=(args.int16_range_reg if stg >= 2 else 0.0),
        )
        loss.backward()

        # Verify frozen CloudDecoder parameters have grad == None
        verify_freeze_integrity(student)

        # Verify trainable EdgeEncoder + RefinementNet parameters received valid finite grads
        missing_grads = []
        for name, p in list(student.edge_encoder.named_parameters()) + list(
            student.cloud_decoder.refinement_net.named_parameters()
        ):
            if p.grad is None:
                missing_grads.append(name)
            elif not torch.isfinite(p.grad).all():
                raise AssertionError(f"Non-finite gradient detected in {name} (stage {stg})")

        if missing_grads:
            raise AssertionError(
                f"Trainable parameters missing gradients in stage {stg}: {missing_grads}"
            )

        torch.nn.utils.clip_grad_norm_(student.trainable_parameters(), args.grad_clip)
        optimizer.step()
        print(
            f"  [PASS] Stage {stg} (unfreeze={student.cloud_decoder.unfreeze_cloud}) | "
            f"loss={metrics['loss']:.6f} | kd_y={metrics['kd_y']:.6f} | "
            f"bpp={metrics['bpp']:.4f} | psnr={metrics['psnr']:.2f} dB | "
            f"frozen_grads=ALL_NONE | trainable_grads=ALL_FINITE"
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("[Sanity Check] Training pipeline verified successfully!")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass

    assert args.crop_size % 64 == 0, "--crop_size must be a multiple of 64."
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.sanity_check:
        run_training_sanity_check(args, device)
        return

    if not args.dataset_dir:
        raise ValueError("--dataset_dir is required unless --sanity_check is enabled.")

    create_folder(args.save_dir, print_if_create=True)
    student, teacher = build_models(args, device)

    i_net = None
    if getattr(args, "use_dmci_iframe", False):
        if args.pretrained_i_ckpt and os.path.isfile(args.pretrained_i_ckpt):
            print(f"[Init] Loading frozen official DMCI I-frame model: {args.pretrained_i_ckpt}")
            i_net = DMCI()
            i_net.load_state_dict(get_state_dict(args.pretrained_i_ckpt), strict=True)
            i_net = i_net.to(device).eval()
            for p in i_net.parameters():
                p.requires_grad_(False)
        else:
            raise FileNotFoundError(f"DMCI checkpoint not found: {args.pretrained_i_ckpt}")

    dataset = VideoSequenceDataset(
        dataset_dir=args.dataset_dir,
        crop_size=args.crop_size,
        seq_len=args.seq_len,
        colorspace=args.colorspace,
        static_prob=args.static_prob,
    )
    if args.use_thread_loader:
        dataloader = ThreadedBatchLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=max(1, args.num_workers),
            drop_last=True,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
            drop_last=True,
        )
    print(f"[Data] Found {len(dataset)} video clips ({len(dataloader)} steps/epoch).")

    optimizer = torch.optim.AdamW(
        student.trainable_param_groups(args.lr, args.cloud_lr),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.min_lr,
    )

    file_prefix = args.version_name if args.version_name else "asymmetric"
    best_loss = float("inf")
    history = []

    grad_accum = max(1, int(args.grad_accum))

    for epoch in range(1, args.epochs + 1):
        student.train()
        epoch_start = time.time()
        running = {"loss": 0.0, "kd_y": 0.0, "mse_x": 0.0, "bpp": 0.0, "psnr": 0.0}
        optimizer.zero_grad(set_to_none=True)

        for step, clip in enumerate(dataloader, start=1):
            clip = clip.to(device, non_blocking=True)

            loss, step_metrics = run_train_step(
                student=student,
                teacher=teacher,
                clip=clip,
                stage=args.stage,
                qp_min=args.qp_min,
                qp_max=args.qp_max,
                lambda_min=args.lambda_min,
                lambda_max=args.lambda_max,
                use_bf16=not args.no_bf16,
                yuv611_loss=args.yuv611_loss,
                temporal_tau=args.temporal_tau,
                yuv_weights=tuple(args.yuv_weights) if args.yuv_weights is not None else None,
                dual_colorspace_loss=args.dual_colorspace_loss,
                rgb_loss_weight=args.rgb_loss_weight,
                kd_bpp_weight=(args.kd_bpp_weight if args.stage == 1 else 0.0),
                ctx_align_weight=(args.ctx_align_weight if args.stage >= 2 else 0.0),
                i_net=i_net,
                hierarchical_qp=args.hierarchical_qp,
                train_refresh_prob=(args.train_refresh_prob if args.stage >= 2 else 0.0),
                bptt_steps=args.bptt_steps,
                kd_state_weight=(args.kd_state_weight if args.stage == 1 else 0.0),
                int16_range_reg=(args.int16_range_reg if args.stage >= 2 else 0.0),
            )
            (loss / grad_accum).backward()

            if epoch == 1 and step == 1:
                verify_freeze_integrity(student)

            if (step % grad_accum == 0) or (step == len(dataloader)):
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(student.trainable_parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            for k in running:
                running[k] += step_metrics[k]

            if step % args.log_interval == 0 or step == len(dataloader):
                avg_loss = running["loss"] / step
                avg_kd = running["kd_y"] / step
                avg_bpp = running["bpp"] / step
                avg_psnr = running["psnr"] / step
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"[Stage {args.stage}][Epoch {epoch:03d}/{args.epochs:03d}] "
                    f"Step {step:05d}/{len(dataloader):05d} | "
                    f"loss={avg_loss:.5f} | kd_y={avg_kd:.5f} | "
                    f"bpp={avg_bpp:.4f} | psnr={avg_psnr:.2f} dB | lr={cur_lr:.2e}",
                    flush=True,
                )

        scheduler.step()
        elapsed = time.time() - epoch_start
        epoch_summary = {k: v / max(1, len(dataloader)) for k, v in running.items()}
        epoch_summary["epoch"] = epoch
        epoch_summary["stage"] = args.stage
        epoch_summary["elapsed_sec"] = elapsed
        history.append(epoch_summary)

        ckpt_payload = {
            "version_name": args.version_name or "Asymmetric_DCVC-RT_v.1",
            "stage": args.stage,
            "epoch": epoch,
            "student": student.get_student_state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metrics": epoch_summary,
            "config": {
                "channel_scale": args.channel_scale,
                "y_mid_channels": student.edge_encoder.ch_y_mid,
                "refine_mode": args.refine_mode,
                "refine_channels": args.refine_channels,
                "refine_blocks": args.refine_blocks,
                "light_dpb": student.light_dpb,
                "light_updater_blocks": student.light_updater_blocks,
                "fe_part1_blocks": student.fe_part1_blocks,
                "fe_part2_blocks": student.fe_part2_blocks,
                "pretrained_edge_enc": student.pretrained_edge_enc,
                "pretrained_edge_loop": student.pretrained_edge_loop,
                "ctx_fusion": student.ctx_fusion,
                "qat_int8": student.qat_int8,
                "det_entropy_grid": student.det_entropy_grid,
                "unfreeze_cloud": student.cloud_decoder.unfreeze_cloud,
                "yuv611_loss": args.yuv611_loss,
                "dual_colorspace_loss": args.dual_colorspace_loss,
                "rgb_loss_weight": args.rgb_loss_weight,
                "temporal_tau": args.temporal_tau,
                "seq_len": args.seq_len,
                "colorspace": args.colorspace,
            },
        }
        latest_path = os.path.join(args.save_dir, f"{file_prefix}_stage{args.stage}_latest.pth")
        torch.save(ckpt_payload, latest_path)

        if epoch_summary["loss"] < best_loss:
            best_loss = epoch_summary["loss"]
            best_path = os.path.join(args.save_dir, f"{file_prefix}_stage{args.stage}_best.pth")
            torch.save(ckpt_payload, best_path)
            print(f"  -> Saved new best checkpoint: {best_path} (loss={best_loss:.5f})")

        with open(
            os.path.join(args.save_dir, f"{file_prefix}_train_log_stage{args.stage}.json"),
            "w",
            encoding="utf-8",
        ) as fp:
            json.dump(history, fp, indent=2)


if __name__ == "__main__":
    main()
