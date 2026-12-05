
"""
Kruger 2020 longitudinal MS lesion segmentation - paper-faithful reconstruction.

Paper:
Julia Krüger et al. (2020)
"Fully automated longitudinal segmentation of new or enlarged multiple sclerosis
lesions using 3D convolutional neural networks"
NeuroImage: Clinical 28, 102445.

IMPORTANT REPRODUCIBILITY NOTE
------------------------------
The original source code, trained weights, Rou1/Rou2 training data, and several
implementation hyperparameters are not published in the paper. Therefore this file
separates details into:

[PAPER]  explicitly stated in the paper text.
[FIGURE] recoverable from Figure 2.
[OPEN]   not specified by the paper; exposed as configuration rather than hidden.

This code reproduces the published architecture and training/evaluation pipeline as
closely as the publication allows. It must not be described as bit-for-bit identical
to the authors' private implementation unless the missing details are obtained.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import random

import numpy as np
import nibabel as nib
from nibabel.processing import resample_to_output, resample_from_to
from scipy import ndimage

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# 1) CONFIGURATION
# =============================================================================

@dataclass
class KrugerConfig:
    # [PAPER §2.3] Longitudinal training uses 128 x 128 x 128 voxel patches.
    patch_size: Tuple[int, int, int] = (128, 128, 128)

    # [PAPER §2.3.1 + FIGURE 2] Encoder channels.
    encoder_channels: Tuple[int, int, int, int, int] = (16, 32, 64, 128, 256)

    # [PAPER §2.3.2] Batch size is 1.
    batch_size: int = 1

    # [PAPER §2.3.2] Adam initial learning rate.
    lr0: float = 1e-4

    # [PAPER §2.3.2 / §2.4.2] Longitudinal model: 200 epochs.
    longitudinal_epochs: int = 200

    # [PAPER §2.4.1] Single-time-point pre-training: 300 epochs.
    pretrain_epochs: int = 300

    # [PAPER §2.4.2] Freeze encoder during first 100 longitudinal epochs.
    freeze_encoder_epochs: int = 100

    # [PAPER §3] Final probability threshold.
    probability_threshold: float = 0.4

    # [PAPER §2.2 / §3.2] Minimum relevant component volume.
    min_lesion_ml: float = 0.01

    # [PAPER §2.3] All scans/masks are resampled to 1 mm isotropic.
    target_spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    # -------------------------------------------------------------------------
    # The following are OPEN implementation choices because the paper does not
    # publish their exact values. They are centralized here so they are visible.
    # -------------------------------------------------------------------------

    # [OPEN] Negative slope of LeakyReLU is not stated.
    leaky_relu_slope: float = 0.01

    # [OPEN] Exact affine setting of instance normalization is not stated.
    instance_norm_affine: bool = True

    # [OPEN] Exact Conv3D bias use is not stated.
    conv_bias: bool = False

    # [OPEN] Paper says random noise, but not distribution or magnitude.
    noise_std_max: float = 0.05

    # [OPEN] Paper says random bias field, but not functional form/magnitude.
    bias_field_strength: float = 0.20

    # [OPEN] Flip probability is not stated.
    flip_probability: float = 0.5

    # [OPEN] Number of random patches drawn per case per epoch is not stated.
    patches_per_case: int = 1

    # Colab/T4 runtime optimization. This does NOT change network topology,
    # but mixed precision can cause small numerical differences from FP32.
    use_amp: bool = True

    # Dataloader workers; 2 is usually safe on free Colab.
    num_workers: int = 2

    # Deterministic seed for our reconstruction. Paper does not state its seed.
    seed: int = 1337


def seed_everything(seed: int) -> None:
    """Set Python/NumPy/PyTorch seeds. [OPEN: paper does not report a seed.]"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# 2) NIFTI I/O + PREPROCESSING
# =============================================================================

def load_nifti(path: str | Path, dtype=np.float32) -> Tuple[nib.Nifti1Image, np.ndarray]:
    """Load a NIfTI image and return both the nibabel object and dense array."""
    img = nib.load(str(path))
    arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=dtype)
    return img, arr


def standardize_volume(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    [PAPER §2.3]
    "The signal values of each volume were standardized individually to have
    zero mean and unit variance."

    Literal implementation: mean/std are computed over the entire resampled volume.
    The paper does not state use of a brain mask for this operation.
    """
    v = volume.astype(np.float32, copy=False)
    mean = float(v.mean())
    std = float(v.std())
    if std < eps:
        raise ValueError("Volume standard deviation is ~0; cannot standardize.")
    return (v - mean) / std


def resample_registered_case_to_1mm(
    bl_registered_img: nib.Nifti1Image,
    fu_img: nib.Nifti1Image,
    gt_img: Optional[nib.Nifti1Image] = None,
    flair_interpolation_order: int = 1,
    mask_interpolation_order: int = 0,
) -> Tuple[nib.Nifti1Image, nib.Nifti1Image, Optional[nib.Nifti1Image]]:
    """
    [PAPER §2.2 + §2.3]
    Baseline is first rigidly co-registered to follow-up space using SPM12.
    Then all co-registered scans and masks are resampled to 1x1x1 mm.

    IMPORTANT:
    - This function assumes BL has ALREADY been rigidly registered to FU space.
    - The exact interpolation order used by Krüger et al. is NOT reported.
      Linear for FLAIR and nearest-neighbor for labels are transparent choices,
      not claimed as unpublished author settings.
    """
    # Make FU define the final 1 mm grid.
    fu_1mm = resample_to_output(
        fu_img,
        voxel_sizes=(1.0, 1.0, 1.0),
        order=flair_interpolation_order,
    )

    target = (fu_1mm.shape, fu_1mm.affine)

    # BL is already registered spatially; reslice it to the exact FU 1 mm grid.
    bl_1mm = resample_from_to(
        bl_registered_img,
        target,
        order=flair_interpolation_order,
    )

    gt_1mm = None
    if gt_img is not None:
        gt_1mm = resample_from_to(
            gt_img,
            target,
            order=mask_interpolation_order,
        )

    return bl_1mm, fu_1mm, gt_1mm


def preprocess_registered_case(
    baseline_registered_path: str | Path,
    followup_path: str | Path,
    ground_truth_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """
    Paper-faithful preprocessing AFTER the SPM12 rigid-registration step.

    Inputs:
      baseline_registered_path: BL FLAIR already rigidly registered to FU space.
      followup_path: FU FLAIR.
      ground_truth_path: 1/0 target mask (new/newly-enlarged tissue in Krüger).

    Returns standardized 1 mm arrays on a common grid.
    """
    bl_img = nib.load(str(baseline_registered_path))
    fu_img = nib.load(str(followup_path))
    gt_img = nib.load(str(ground_truth_path)) if ground_truth_path else None

    bl_1mm_img, fu_1mm_img, gt_1mm_img = resample_registered_case_to_1mm(
        bl_img, fu_img, gt_img
    )

    bl = np.asarray(bl_1mm_img.get_fdata(dtype=np.float32), dtype=np.float32)
    fu = np.asarray(fu_1mm_img.get_fdata(dtype=np.float32), dtype=np.float32)

    # [PAPER §2.3] Independent zero-mean / unit-variance standardization.
    bl = standardize_volume(bl)
    fu = standardize_volume(fu)

    gt = None
    if gt_1mm_img is not None:
        gt = np.asarray(gt_1mm_img.get_fdata(dtype=np.float32), dtype=np.float32)
        gt = (gt > 0.5).astype(np.uint8)

    if bl.shape != fu.shape or (gt is not None and gt.shape != fu.shape):
        raise RuntimeError("BL, FU and GT must share the same final voxel grid.")

    return {
        "bl": bl,
        "fu": fu,
        "gt": gt,
        "reference_img": fu_1mm_img,
    }


def save_nifti_like(
    array: np.ndarray,
    reference_img: nib.Nifti1Image,
    out_path: str | Path,
    dtype=np.float32,
) -> None:
    """Save array using the affine/header of the processed FU reference image."""
    header = reference_img.header.copy()
    header.set_data_dtype(dtype)
    out = nib.Nifti1Image(array.astype(dtype), reference_img.affine, header=header)
    nib.save(out, str(out_path))


# =============================================================================
# 3) PATCH EXTRACTION + PAPER DATA AUGMENTATION
# =============================================================================

def pad_to_minimum_shape(
    arr: np.ndarray,
    minimum_shape: Tuple[int, int, int],
    constant_value: float = 0.0,
) -> Tuple[np.ndarray, Tuple[Tuple[int, int], ...]]:
    """Symmetrically pad a 3D array so each dimension is >= minimum_shape."""
    pads = []
    for n, target in zip(arr.shape, minimum_shape):
        deficit = max(0, target - n)
        before = deficit // 2
        after = deficit - before
        pads.append((before, after))
    padded = np.pad(arr, pads, mode="constant", constant_values=constant_value)
    return padded, tuple(pads)


def random_crop_triplet(
    bl: np.ndarray,
    fu: np.ndarray,
    gt: np.ndarray,
    patch_size: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [PAPER §2.3.3]
    Randomly crop a 128^3 patch from the full BL/FU volumes and corresponding GT.
    """
    bl, pads = pad_to_minimum_shape(bl, patch_size, 0.0)
    fu = np.pad(fu, pads, mode="constant", constant_values=0.0)
    gt = np.pad(gt, pads, mode="constant", constant_values=0)

    starts = []
    for n, p in zip(bl.shape, patch_size):
        max_start = n - p
        starts.append(0 if max_start == 0 else np.random.randint(0, max_start + 1))

    x, y, z = starts
    px, py, pz = patch_size
    sl = np.s_[x:x+px, y:y+py, z:z+pz]
    return bl[sl], fu[sl], gt[sl]


def _integer_shift_3d(arr: np.ndarray, shift_xyz: Tuple[int, int, int]) -> np.ndarray:
    """
    Integer translation with zero fill, without wrap-around.

    [PAPER §2.3.3] One of BL/FU is randomly translated by 0,1,2 mm in each
    dimension to simulate imperfect rigid alignment.
    """
    out = np.zeros_like(arr)
    src_slices = []
    dst_slices = []
    for n, s in zip(arr.shape, shift_xyz):
        if s >= 0:
            src_slices.append(slice(0, n - s))
            dst_slices.append(slice(s, n))
        else:
            src_slices.append(slice(-s, n))
            dst_slices.append(slice(0, n + s))
    out[tuple(dst_slices)] = arr[tuple(src_slices)]
    return out


def _random_smooth_bias_field(
    shape: Tuple[int, int, int],
    strength: float,
) -> np.ndarray:
    """
    [OPEN IMPLEMENTATION]
    The paper states that a random "bias field" is added but does not specify
    its exact generator or magnitude. This smooth low-order multiplicative
    field is therefore a documented reconstruction choice.
    """
    x = np.linspace(-1.0, 1.0, shape[0], dtype=np.float32)[:, None, None]
    y = np.linspace(-1.0, 1.0, shape[1], dtype=np.float32)[None, :, None]
    z = np.linspace(-1.0, 1.0, shape[2], dtype=np.float32)[None, None, :]
    a, b, c, d = np.random.uniform(-strength, strength, size=4).astype(np.float32)
    log_field = a*x + b*y + c*z + d*(x*x + y*y + z*z)
    return np.exp(log_field).astype(np.float32)


def augment_longitudinal_patch(
    bl: np.ndarray,
    fu: np.ndarray,
    gt: np.ndarray,
    cfg: KrugerConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [PAPER §2.3.3] Reconstructs the stated augmentation:
      - random flips around both axes of the axial plane
      - random noise
      - random bias field
      - translate one scan by 0,1,2 mm in each dimension

    Exact probabilities/noise distribution/bias-field parameters are not published;
    those are [OPEN] values in KrugerConfig.
    """
    bl = bl.copy()
    fu = fu.copy()
    gt = gt.copy()

    # [PAPER] flips around both axes in the axial plane.
    # With arrays kept in NIfTI X,Y,Z order, X and Y form the axial plane.
    for axis in (0, 1):
        if np.random.rand() < cfg.flip_probability:
            bl = np.flip(bl, axis=axis).copy()
            fu = np.flip(fu, axis=axis).copy()
            gt = np.flip(gt, axis=axis).copy()

    # [PAPER concept; OPEN magnitude] random noise.
    if cfg.noise_std_max > 0:
        std_bl = np.random.uniform(0.0, cfg.noise_std_max)
        std_fu = np.random.uniform(0.0, cfg.noise_std_max)
        bl += np.random.normal(0.0, std_bl, size=bl.shape).astype(np.float32)
        fu += np.random.normal(0.0, std_fu, size=fu.shape).astype(np.float32)

    # [PAPER concept; OPEN implementation] random smooth bias fields.
    if cfg.bias_field_strength > 0:
        bl *= _random_smooth_bias_field(bl.shape, cfg.bias_field_strength)
        fu *= _random_smooth_bias_field(fu.shape, cfg.bias_field_strength)

    # [PAPER] randomly translate one scan by 0,1,2 mm in each dimension.
    # [OPEN] Sign/direction distribution is not specified. We draw magnitude 0/1/2
    # and independently draw +/- when magnitude > 0.
    magnitude = np.random.randint(0, 3, size=3)
    signs = np.random.choice([-1, 1], size=3)
    shift = tuple((magnitude * signs).tolist())
    if np.random.rand() < 0.5:
        bl = _integer_shift_3d(bl, shift)
    else:
        fu = _integer_shift_3d(fu, shift)

    return bl, fu, gt


# =============================================================================
# 4) KRÜGER FIGURE-2 NETWORK
# =============================================================================

class ConvNormAct(nn.Module):
    """
    One 3x3x3 convolution + instance normalization + LeakyReLU.

    [PAPER §2.3.1] kernels are 3x3x3.
    [PAPER §2.3.2] LeakyReLU; instance norm instead of batch norm.
    [FIGURE 2] stride 1 or stride 2 convolutions.
    """
    def __init__(self, in_ch: int, out_ch: int, stride: int, cfg: KrugerConfig):
        super().__init__()
        self.conv = nn.Conv3d(
            in_ch, out_ch,
            kernel_size=3,
            stride=stride,
            padding=1,  # required to preserve shown spatial sizes for stride=1
            bias=cfg.conv_bias,
        )
        self.norm = nn.InstanceNorm3d(out_ch, affine=cfg.instance_norm_affine)
        self.act = nn.LeakyReLU(cfg.leaky_relu_slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualTwoConv(nn.Module):
    """
    [PAPER §2.3.1 + FIGURE 2]
    Residual block in the encoder: two stride-1 conv layers followed by
    element-wise addition with the block input.
    """
    def __init__(self, channels: int, cfg: KrugerConfig):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, stride=1, cfg=cfg)
        self.conv2 = ConvNormAct(channels, channels, stride=1, cfg=cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


class KrugerSharedEncoder(nn.Module):
    """
    [PAPER §2.3.1 + FIGURE 2]
    One encoder whose weights are shared between BL and FU.

    Visible Figure-2 sequence per input:
      128^3: 16,16,16
       64^3: stride-2 ->32, then 32,32 residual
       32^3: stride-2 ->64, then 64,64 residual
       16^3: stride-2 ->128, then 128,128 residual
        8^3: stride-2 ->256, then 256,256 residual

    The first 16-channel conv is followed by a two-conv residual block,
    giving the three 16-labelled convolutions shown in the figure.
    """
    def __init__(self, cfg: KrugerConfig):
        super().__init__()
        c0, c1, c2, c3, c4 = cfg.encoder_channels

        self.stem = ConvNormAct(1, c0, stride=1, cfg=cfg)
        self.res0 = ResidualTwoConv(c0, cfg)

        self.down1 = ConvNormAct(c0, c1, stride=2, cfg=cfg)
        self.res1 = ResidualTwoConv(c1, cfg)

        self.down2 = ConvNormAct(c1, c2, stride=2, cfg=cfg)
        self.res2 = ResidualTwoConv(c2, cfg)

        self.down3 = ConvNormAct(c2, c3, stride=2, cfg=cfg)
        self.res3 = ResidualTwoConv(c3, cfg)

        self.down4 = ConvNormAct(c3, c4, stride=2, cfg=cfg)
        self.res4 = ResidualTwoConv(c4, cfg)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        e0 = self.res0(self.stem(x))       # 16 @ 128^3
        e1 = self.res1(self.down1(e0))     # 32 @ 64^3
        e2 = self.res2(self.down2(e1))     # 64 @ 32^3
        e3 = self.res3(self.down3(e2))     # 128 @ 16^3
        e4 = self.res4(self.down4(e3))     # 256 @ 8^3
        return [e0, e1, e2, e3, e4]


class UpConv(nn.Module):
    """
    [PAPER §2.3.1 + FIGURE 2]
    Nearest-neighbor upsample by factor 2, then 3x3x3 stride-1 conv + LeakyReLU.
    """
    def __init__(self, in_ch: int, out_ch: int, cfg: KrugerConfig):
        super().__init__()
        self.conv = ConvNormAct(in_ch, out_ch, stride=1, cfg=cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class SegmentationHead(nn.Module):
    """
    Deep-supervision segmentation layer.

    [PAPER] The exact kernel size of this green "segmentation layer" is not
    spelled out in text. A 1x1x1 convolution is the standard dense projection
    and is consistent with the authors' closely related 2020 architecture.
    This is therefore a [FIGURE/OPEN] reconstruction detail, not a hidden fact.
    """
    def __init__(self, in_ch: int):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class KrugerLongitudinalNet(nn.Module):
    """
    Krüger et al. 2020 longitudinal architecture reconstructed from Figure 2.

    Inputs:
      BL: [B,1,128,128,128]
      FU: [B,1,128,128,128]

    Shared encoder:
      the SAME encoder object is called for both inputs, so weights are shared.

    Skip connections:
      [PAPER §2.3.1] after each encoder scale, BL and FU features are
      concatenated before entering each long-range connection.

    Decoder:
      [PAPER] convolution layers + nearest-neighbor upsampling.
      [FIGURE 2] channels follow 256 -> 128 -> 64 -> 32 -> 16 up-convs,
      with concatenated two-time-point skip features.

    Deep supervision:
      [PAPER] three decoder segmentation layers.
      [FIGURE 2] their score maps are progressively upscaled and summed.
    """
    def __init__(self, cfg: KrugerConfig):
        super().__init__()
        self.cfg = cfg
        c0, c1, c2, c3, c4 = cfg.encoder_channels

        # Shared encoder; not two independent copies.
        self.encoder = KrugerSharedEncoder(cfg)

        # [FIGURE 2] Bottleneck after concatenating BL/FU 256-channel features:
        # 512 -> 256 -> 256.
        self.dec4a = ConvNormAct(2*c4, c4, stride=1, cfg=cfg)
        self.dec4b = ConvNormAct(c4, c4, stride=1, cfg=cfg)

        # 8^3 -> 16^3, output 128.
        self.up3 = UpConv(c4, c3, cfg)
        # concatenate up3(128) + BL e3(128) + FU e3(128) = 384
        self.dec3a = ConvNormAct(3*c3, c3, stride=1, cfg=cfg)
        self.dec3b = ConvNormAct(c3, c3, stride=1, cfg=cfg)

        # 16^3 -> 32^3, output 64.
        self.up2 = UpConv(c3, c2, cfg)
        # 64 + 64 + 64 = 192
        self.dec2a = ConvNormAct(3*c2, c2, stride=1, cfg=cfg)
        self.dec2b = ConvNormAct(c2, c2, stride=1, cfg=cfg)

        # 32^3 -> 64^3, output 32.
        self.up1 = UpConv(c2, c1, cfg)
        # 32 + 32 + 32 = 96
        self.dec1a = ConvNormAct(3*c1, c1, stride=1, cfg=cfg)
        self.dec1b = ConvNormAct(c1, c1, stride=1, cfg=cfg)

        # 64^3 -> 128^3, output 16.
        self.up0 = UpConv(c1, c0, cfg)
        # 16 + 16 + 16 = 48; Figure 2 shows a 32-output conv before final head.
        self.dec0 = ConvNormAct(3*c0, c1, stride=1, cfg=cfg)

        # [PAPER] deep supervision in three decoder layers.
        # [FIGURE] visible supervision branches at 32^3, 64^3, 128^3.
        self.seg32 = SegmentationHead(c2)  # coarse: 32^3
        self.seg64 = SegmentationHead(c1)  # middle: 64^3
        self.seg128 = SegmentationHead(c1) # fine: 128^3

    def forward(
        self,
        bl: torch.Tensor,
        fu: torch.Tensor,
        return_aux: bool = False,
    ):
        # [PAPER] BL and FU pass independently through the SAME encoder.
        bl_e = self.encoder(bl)
        fu_e = self.encoder(fu)

        # [PAPER] concatenate deepest BL/FU features before decoder.
        x = torch.cat([bl_e[4], fu_e[4]], dim=1)  # 512 @ 8^3
        x = self.dec4b(self.dec4a(x))             # 256 @ 8^3

        x = self.up3(x)                           # 128 @ 16^3
        x = torch.cat([x, bl_e[3], fu_e[3]], dim=1)
        x = self.dec3b(self.dec3a(x))             # 128 @ 16^3

        x = self.up2(x)                           # 64 @ 32^3
        x = torch.cat([x, bl_e[2], fu_e[2]], dim=1)
        x = self.dec2b(self.dec2a(x))             # 64 @ 32^3
        logit32 = self.seg32(x)                   # deep supervision 1

        x = self.up1(x)                           # 32 @ 64^3
        x = torch.cat([x, bl_e[1], fu_e[1]], dim=1)
        x = self.dec1b(self.dec1a(x))             # 32 @ 64^3
        logit64 = self.seg64(x)                   # deep supervision 2

        x = self.up0(x)                           # 16 @ 128^3
        x = torch.cat([x, bl_e[0], fu_e[0]], dim=1)
        x = self.dec0(x)                          # 32 @ 128^3
        logit128 = self.seg128(x)                 # deep supervision 3

        # [FIGURE 2] progressive upscale + element-wise sum of segmentation maps.
        fused64 = F.interpolate(logit32, scale_factor=2, mode="nearest") + logit64
        fused128 = F.interpolate(fused64, scale_factor=2, mode="nearest") + logit128

        if return_aux:
            return fused128, {
                "logit32": logit32,
                "logit64": logit64,
                "logit128": logit128,
            }
        return fused128


class KrugerSingleTimePretrainNet(nn.Module):
    """
    [PAPER §2.4.1]
    Pretraining network has the SAME encoder structure, one encoder path, and
    therefore no BL/FU concatenations at each scale.

    The paper does not publish a separate pretraining architecture figure.
    This decoder mirrors Figure 2 with one encoder skip per scale.
    """
    def __init__(self, cfg: KrugerConfig):
        super().__init__()
        self.cfg = cfg
        c0, c1, c2, c3, c4 = cfg.encoder_channels

        self.encoder = KrugerSharedEncoder(cfg)

        self.dec4a = ConvNormAct(c4, c4, 1, cfg)
        self.dec4b = ConvNormAct(c4, c4, 1, cfg)

        self.up3 = UpConv(c4, c3, cfg)
        self.dec3a = ConvNormAct(2*c3, c3, 1, cfg)
        self.dec3b = ConvNormAct(c3, c3, 1, cfg)

        self.up2 = UpConv(c3, c2, cfg)
        self.dec2a = ConvNormAct(2*c2, c2, 1, cfg)
        self.dec2b = ConvNormAct(c2, c2, 1, cfg)

        self.up1 = UpConv(c2, c1, cfg)
        self.dec1a = ConvNormAct(2*c1, c1, 1, cfg)
        self.dec1b = ConvNormAct(c1, c1, 1, cfg)

        self.up0 = UpConv(c1, c0, cfg)
        self.dec0 = ConvNormAct(2*c0, c1, 1, cfg)

        self.seg32 = SegmentationHead(c2)
        self.seg64 = SegmentationHead(c1)
        self.seg128 = SegmentationHead(c1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.encoder(x)

        x = self.dec4b(self.dec4a(e[4]))

        x = self.up3(x)
        x = self.dec3b(self.dec3a(torch.cat([x, e[3]], dim=1)))

        x = self.up2(x)
        x = self.dec2b(self.dec2a(torch.cat([x, e[2]], dim=1)))
        logit32 = self.seg32(x)

        x = self.up1(x)
        x = self.dec1b(self.dec1a(torch.cat([x, e[1]], dim=1)))
        logit64 = self.seg64(x)

        x = self.up0(x)
        x = self.dec0(torch.cat([x, e[0]], dim=1))
        logit128 = self.seg128(x)

        fused64 = F.interpolate(logit32, scale_factor=2, mode="nearest") + logit64
        fused128 = F.interpolate(fused64, scale_factor=2, mode="nearest") + logit128
        return fused128


def initialize_longitudinal_encoder_from_pretraining(
    longitudinal_model: KrugerLongitudinalNet,
    pretrain_model: KrugerSingleTimePretrainNet,
) -> None:
    """
    [PAPER §2.4.2]
    Initialize longitudinal shared encoder from the single-time-point pretrained
    encoder weights.
    """
    longitudinal_model.encoder.load_state_dict(pretrain_model.encoder.state_dict())


# =============================================================================
# 5) DATASET HELPERS
# =============================================================================

class InMemoryLongitudinalDataset(Dataset):
    """
    Reusable dataset for already-preprocessed 1 mm cases.

    Each case is a dict containing:
      {"bl": float32 3D, "fu": float32 3D, "gt": uint8/float 3D}

    This is intentionally simple for a VIP/Colab workflow. For a large cohort,
    replace storage with lazy NIfTI/Zarr/HDF5 while keeping this same interface.
    """
    def __init__(
        self,
        cases: Sequence[Dict[str, np.ndarray]],
        cfg: KrugerConfig,
        augment: bool = True,
    ):
        self.cases = list(cases)
        self.cfg = cfg
        self.augment = augment

    def __len__(self) -> int:
        return len(self.cases) * self.cfg.patches_per_case

    def __getitem__(self, idx: int):
        case = self.cases[idx % len(self.cases)]
        bl, fu, gt = case["bl"], case["fu"], case["gt"]
        if gt is None:
            raise ValueError("Training dataset requires a GT mask.")

        bl, fu, gt = random_crop_triplet(
            bl, fu, gt, self.cfg.patch_size
        )

        if self.augment:
            bl, fu, gt = augment_longitudinal_patch(bl, fu, gt, self.cfg)

        # PyTorch Conv3D shape: [C, D, H, W].
        bl_t = torch.from_numpy(np.ascontiguousarray(bl))[None].float()
        fu_t = torch.from_numpy(np.ascontiguousarray(fu))[None].float()
        gt_t = torch.from_numpy(np.ascontiguousarray(gt))[None].float()
        return bl_t, fu_t, gt_t


class InMemorySingleTimeDataset(Dataset):
    """
    Single-time-point pretraining dataset.
    Each case: {"flair": standardized float32 3D, "gt": full lesion mask}.
    """
    def __init__(
        self,
        cases: Sequence[Dict[str, np.ndarray]],
        cfg: KrugerConfig,
        augment: bool = True,
    ):
        self.cases = list(cases)
        self.cfg = cfg
        self.augment = augment

    def __len__(self) -> int:
        return len(self.cases) * self.cfg.patches_per_case

    def __getitem__(self, idx: int):
        case = self.cases[idx % len(self.cases)]
        flair = case["flair"]
        gt = case["gt"]

        # Use the same crop helper by duplicating the input.
        flair1, _, gt = random_crop_triplet(
            flair, flair, gt, self.cfg.patch_size
        )

        # Paper says pretraining network was trained "similarly"; exact augmentation
        # details for Rou1 are not separately published. We apply flips/noise/bias
        # but no longitudinal misregistration simulation.
        if self.augment:
            for axis in (0, 1):
                if np.random.rand() < self.cfg.flip_probability:
                    flair1 = np.flip(flair1, axis=axis).copy()
                    gt = np.flip(gt, axis=axis).copy()

            if self.cfg.noise_std_max > 0:
                std = np.random.uniform(0.0, self.cfg.noise_std_max)
                flair1 += np.random.normal(0.0, std, size=flair1.shape).astype(np.float32)

            if self.cfg.bias_field_strength > 0:
                flair1 *= _random_smooth_bias_field(
                    flair1.shape, self.cfg.bias_field_strength
                )

        x = torch.from_numpy(np.ascontiguousarray(flair1))[None].float()
        y = torch.from_numpy(np.ascontiguousarray(gt))[None].float()
        return x, y


def positive_longitudinal_cases(
    cases: Sequence[Dict[str, np.ndarray]]
) -> List[Dict[str, np.ndarray]]:
    """
    [PAPER §2.4.2]
    Build the subset containing at least one positive new/enlarged lesion voxel.
    Krüger alternated epochs between all cases and this positive-only subset.
    """
    return [c for c in cases if c["gt"] is not None and np.any(c["gt"] > 0)]


# =============================================================================
# 6) LOSS, LR SCHEDULE, TRAINING
# =============================================================================

def paper_learning_rate(epoch: int, total_epochs: int, lr0: float = 1e-4) -> float:
    """
    [PAPER §2.3.2]
    alpha = alpha0 * (1 - e / Ne)^0.9
    """
    frac = max(0.0, 1.0 - float(epoch) / float(total_epochs))
    return lr0 * (frac ** 0.9)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def set_encoder_trainable(model: KrugerLongitudinalNet, trainable: bool) -> None:
    """
    [PAPER §2.4.2]
    Epochs 0-99: encoder fixed.
    Epochs 100-199: encoder updated with rest of network.
    """
    for p in model.encoder.parameters():
        p.requires_grad = trainable


def make_loader(dataset: Dataset, cfg: KrugerConfig, shuffle: bool = True) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=1,                 # [PAPER] batch size = 1
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(cfg.num_workers > 0),
    )


def train_pretraining_model(
    model: KrugerSingleTimePretrainNet,
    train_cases: Sequence[Dict[str, np.ndarray]],
    cfg: KrugerConfig,
    device: torch.device,
    epochs: Optional[int] = None,
) -> List[float]:
    """
    [PAPER §2.4.1]
    Pretrain single-time-point model for 300 epochs on Rou1 in a true reproduction.

    Paper says this network was trained "similarly" but does not separately state
    every pretraining optimizer detail. We reuse Adam + BCE and the same published
    LR formula with Ne equal to the pretraining epoch count.
    """
    model.to(device)
    model.train()

    total_epochs = cfg.pretrain_epochs if epochs is None else int(epochs)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr0)
    criterion = nn.BCEWithLogitsLoss()

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    dataset = InMemorySingleTimeDataset(train_cases, cfg, augment=True)
    loader = make_loader(dataset, cfg, shuffle=True)

    history = []
    for epoch in range(total_epochs):
        lr = paper_learning_rate(epoch, total_epochs, cfg.lr0)
        set_optimizer_lr(optimizer, lr)

        running = 0.0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())

        mean_loss = running / max(1, len(loader))
        history.append(mean_loss)
        print(f"[pretrain] epoch {epoch+1:03d}/{total_epochs} "
              f"lr={lr:.3e} loss={mean_loss:.6f}")

    return history


def train_longitudinal_model(
    model: KrugerLongitudinalNet,
    all_cases: Sequence[Dict[str, np.ndarray]],
    cfg: KrugerConfig,
    device: torch.device,
    epochs: Optional[int] = None,
) -> List[float]:
    """
    [PAPER §2.4.2]
    - 200 epochs for the full Krüger schedule
    - first 100 epochs: decoder only (encoder fixed)
    - last 100 epochs: all parameters train
    - epochs alternate between:
        A) all longitudinal pairs
        B) pairs containing >=1 positive lesion
    - Adam, BCE, batch size 1, published LR schedule.
    """
    model.to(device)
    model.train()

    total_epochs = cfg.longitudinal_epochs if epochs is None else int(epochs)
    positive_cases = positive_longitudinal_cases(all_cases)
    if len(positive_cases) == 0:
        raise ValueError("Positive-only subset is empty.")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr0)
    criterion = nn.BCEWithLogitsLoss()

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = []
    for epoch in range(total_epochs):
        # Keep the paper's 100/100 freeze point when running the true 200 epochs.
        # For a short smoke test, scale the boundary proportionally so code works.
        if total_epochs == cfg.longitudinal_epochs:
            freeze_boundary = cfg.freeze_encoder_epochs
        else:
            freeze_boundary = max(1, round(
                total_epochs * cfg.freeze_encoder_epochs / cfg.longitudinal_epochs
            ))

        encoder_trainable = epoch >= freeze_boundary
        set_encoder_trainable(model, encoder_trainable)

        lr = paper_learning_rate(epoch, total_epochs, cfg.lr0)
        set_optimizer_lr(optimizer, lr)

        # [PAPER] alternate each epoch between all cases and positive-only cases.
        use_positive_only = (epoch % 2 == 1)
        epoch_cases = positive_cases if use_positive_only else all_cases
        dataset = InMemoryLongitudinalDataset(epoch_cases, cfg, augment=True)
        loader = make_loader(dataset, cfg, shuffle=True)

        running = 0.0
        for bl, fu, gt in loader:
            bl = bl.to(device, non_blocking=True)
            fu = fu.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(bl, fu)
                # [PAPER] binary cross-entropy.
                loss = criterion(logits, gt)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())

        mean_loss = running / max(1, len(loader))
        history.append(mean_loss)
        print(
            f"[longitudinal] epoch {epoch+1:03d}/{total_epochs} "
            f"dataset={'positive-only' if use_positive_only else 'all'} "
            f"encoder={'train' if encoder_trainable else 'frozen'} "
            f"lr={lr:.3e} loss={mean_loss:.6f}"
        )

    return history


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    cfg: KrugerConfig,
    extra: Optional[dict] = None,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "extra": extra or {},
        },
        str(path),
    )


def load_longitudinal_checkpoint(
    path: str | Path,
    device: torch.device,
    cfg: Optional[KrugerConfig] = None,
) -> KrugerLongitudinalNet:
    ckpt = torch.load(str(path), map_location=device)
    if cfg is None:
        cfg = KrugerConfig(**ckpt.get("config", {}))
    model = KrugerLongitudinalNet(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


# =============================================================================
# 7) PAPER EVALUATION / 27-CROP INFERENCE
# =============================================================================

def evenly_spaced_3_starts(length: int, patch: int) -> List[int]:
    """
    [PAPER §3] 3 evenly distributed positions per dimension.
    """
    if length <= patch:
        return [0, 0, 0]
    max_start = length - patch
    return np.rint(np.linspace(0, max_start, 3)).astype(int).tolist()


@torch.no_grad()
def predict_27_crops(
    model: KrugerLongitudinalNet,
    bl: np.ndarray,
    fu: np.ndarray,
    cfg: KrugerConfig,
    device: torch.device,
) -> np.ndarray:
    """
    [PAPER §3]
    - take 27 = 3x3x3 evenly distributed overlapping 128^3 crops
    - predict each crop
    - merge by the MEAN probability in overlapping regions
    """
    if bl.shape != fu.shape:
        raise ValueError("BL and FU shapes must match.")

    original_shape = bl.shape
    bl_pad, pads = pad_to_minimum_shape(bl, cfg.patch_size, 0.0)
    fu_pad = np.pad(fu, pads, mode="constant", constant_values=0.0)

    px, py, pz = cfg.patch_size
    xs = evenly_spaced_3_starts(bl_pad.shape[0], px)
    ys = evenly_spaced_3_starts(bl_pad.shape[1], py)
    zs = evenly_spaced_3_starts(bl_pad.shape[2], pz)

    prob_sum = np.zeros(bl_pad.shape, dtype=np.float32)
    prob_count = np.zeros(bl_pad.shape, dtype=np.float32)

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    model.eval()

    for x in xs:
        for y in ys:
            for z in zs:
                sl = np.s_[x:x+px, y:y+py, z:z+pz]
                bl_patch = torch.from_numpy(
                    np.ascontiguousarray(bl_pad[sl])
                )[None, None].float().to(device)

                fu_patch = torch.from_numpy(
                    np.ascontiguousarray(fu_pad[sl])
                )[None, None].float().to(device)

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    logits = model(bl_patch, fu_patch)
                    probs = torch.sigmoid(logits)

                p = probs[0, 0].float().cpu().numpy()
                prob_sum[sl] += p
                prob_count[sl] += 1.0

    if np.any(prob_count == 0):
        raise RuntimeError(
            "The 27-crop layout did not cover the entire volume. "
            "Check the volume dimensions and crop strategy."
        )

    merged = prob_sum / prob_count

    # Remove symmetric pad and restore the original shape.
    slices = []
    for (before, after), n in zip(pads, original_shape):
        slices.append(slice(before, before + n))
    return merged[tuple(slices)]


def filter_small_components(
    binary_mask: np.ndarray,
    voxel_spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_ml: float = 0.01,
) -> np.ndarray:
    """
    [PAPER §3.2]
    - lesions/components use 26-neighborhood connectivity
    - remove components smaller than 0.01 ml

    At 1 mm isotropic, 1 voxel = 1 mm^3 = 0.001 ml, so 0.01 ml = 10 voxels.
    """
    structure = np.ones((3, 3, 3), dtype=np.uint8)  # 26-connectivity
    labeled, n = ndimage.label(binary_mask.astype(bool), structure=structure)

    voxel_volume_ml = (
        float(voxel_spacing_mm[0]) *
        float(voxel_spacing_mm[1]) *
        float(voxel_spacing_mm[2]) / 1000.0
    )
    min_voxels = int(math.ceil(min_volume_ml / voxel_volume_ml - 1e-12))

    out = np.zeros_like(binary_mask, dtype=np.uint8)
    if n == 0:
        return out

    counts = np.bincount(labeled.ravel())
    for label_id in range(1, n + 1):
        if counts[label_id] >= min_voxels:
            out[labeled == label_id] = 1
    return out


def threshold_and_postprocess(
    probability_map: np.ndarray,
    cfg: KrugerConfig,
) -> np.ndarray:
    """
    [PAPER §3 + §3.2]
    Threshold probability at 0.4, then remove connected components <0.01 ml.
    """
    binary = (probability_map >= cfg.probability_threshold).astype(np.uint8)
    return filter_small_components(
        binary,
        voxel_spacing_mm=cfg.target_spacing_mm,
        min_volume_ml=cfg.min_lesion_ml,
    )


# =============================================================================
# 8) KRÜGER LESION-WISE METRICS
# =============================================================================

def _label_26(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    return ndimage.label(mask.astype(bool), structure=np.ones((3, 3, 3), dtype=np.uint8))


def lesionwise_metrics_kruger(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> Dict[str, float]:
    """
    [PAPER §3.2]
    A lesion is a 26-connected component.
    A predicted/GT lesion is a true-positive match if there is ANY overlap.

    Report:
      - lesion-wise sensitivity = TP ground-truth lesions / # GT lesions
      - FP count = predicted lesions with no GT overlap
      - FPR = FP count / # GT lesions  (literal definition in Krüger §3.2)
      - Dice of correctly identified/overlapping lesions only

    Sensitivity/FPR/Dice are undefined (NaN) if GT contains no lesion.
    FP count remains defined.
    """
    pred_l, n_pred = _label_26(prediction)
    gt_l, n_gt = _label_26(ground_truth)

    matched_gt = set()
    matched_pred = set()

    for p in range(1, n_pred + 1):
        gt_ids = np.unique(gt_l[pred_l == p])
        gt_ids = gt_ids[gt_ids != 0]
        if len(gt_ids) > 0:
            matched_pred.add(p)
            matched_gt.update(int(g) for g in gt_ids)

    tp_lesions = len(matched_gt)
    fp_count = n_pred - len(matched_pred)

    if n_gt == 0:
        sensitivity = float("nan")
        fpr = float("nan")
        dice = float("nan")
    else:
        sensitivity = tp_lesions / n_gt
        fpr = fp_count / n_gt

        # [PAPER] Dice only considers voxels of overlapping lesions.
        pred_keep = np.isin(pred_l, list(matched_pred)) if matched_pred else np.zeros_like(prediction, dtype=bool)
        gt_keep = np.isin(gt_l, list(matched_gt)) if matched_gt else np.zeros_like(ground_truth, dtype=bool)

        intersection = np.logical_and(pred_keep, gt_keep).sum()
        denom = pred_keep.sum() + gt_keep.sum()
        dice = (2.0 * intersection / denom) if denom > 0 else 0.0

    return {
        "gt_lesions": float(n_gt),
        "pred_lesions": float(n_pred),
        "tp_lesions": float(tp_lesions),
        "fp_count": float(fp_count),
        "lesion_sensitivity": float(sensitivity),
        "fpr": float(fpr),
        "dice_overlapping_lesions": float(dice),
    }


# =============================================================================
# 9) END-TO-END SINGLE CASE
# =============================================================================

@torch.no_grad()
def run_single_case(
    model: KrugerLongitudinalNet,
    baseline_registered_path: str | Path,
    followup_path: str | Path,
    ground_truth_path: Optional[str | Path],
    output_dir: str | Path,
    cfg: KrugerConfig,
    device: torch.device,
) -> Dict[str, object]:
    """
    End-to-end inference for the user's requested I/O:
      1) BL FLAIR
      2) FU FLAIR
      3) true output / GT mask (optional for inference; required for metrics)

    IMPORTANT: BL is expected to have already undergone the paper's SPM12 rigid
    registration to FU space.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case = preprocess_registered_case(
        baseline_registered_path,
        followup_path,
        ground_truth_path,
    )

    prob = predict_27_crops(
        model,
        case["bl"],
        case["fu"],
        cfg,
        device,
    )

    pred = threshold_and_postprocess(prob, cfg)

    save_nifti_like(
        prob,
        case["reference_img"],
        output_dir / "kruger_probability.nii.gz",
        dtype=np.float32,
    )
    save_nifti_like(
        pred,
        case["reference_img"],
        output_dir / "kruger_prediction.nii.gz",
        dtype=np.uint8,
    )

    result = {
        "probability_path": str(output_dir / "kruger_probability.nii.gz"),
        "prediction_path": str(output_dir / "kruger_prediction.nii.gz"),
    }

    if case["gt"] is not None:
        gt_filtered = filter_small_components(
            case["gt"],
            voxel_spacing_mm=cfg.target_spacing_mm,
            min_volume_ml=cfg.min_lesion_ml,
        )
        result["metrics"] = lesionwise_metrics_kruger(pred, gt_filtered)

    return result


# =============================================================================
# 10) DIAGNOSTIC / AUDIT HELPERS
# =============================================================================

def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_reproduction_status() -> None:
    print("""
KRÜGER 2020 REPRODUCTION STATUS
===============================
Paper-explicit / figure-recoverable:
- BL + FU FLAIR only
- shared-weight 3D encoder
- 3x3x3 convolutions
- residual encoder blocks
- four stride-2 reductions
- 16 -> 32 -> 64 -> 128 -> 256 encoder maps
- BL/FU feature concatenation at encoder scales / long-range connections
- nearest-neighbor decoder upsampling
- three deep-supervision segmentation layers
- LeakyReLU + instance normalization
- 128^3 patches, batch size 1
- Adam + BCE
- lr = 1e-4 * (1-e/Ne)^0.9
- 300-epoch single-time-point pretraining
- 200-epoch longitudinal training
- first 100 epochs encoder frozen, last 100 all train
- alternate all-cases and positive-only epochs
- 27 overlapping evaluation crops
- average overlapping probabilities
- threshold 0.4
- 26-connected components, remove <0.01 ml

NOT published by the paper:
- original source code / model checkpoint
- exact weight initialization / random seed
- exact LeakyReLU negative slope
- exact InstanceNorm affine/epsilon settings and operation ordering
- convolution bias setting
- exact random-noise distribution/magnitude
- exact random-bias-field implementation/magnitude
- exact augmentation probabilities / translation sign convention
- exact number of random patches per case per epoch
- exact resampling interpolation settings
- exact deep-supervision loss weighting (if auxiliary losses were used separately)
- exact pretraining decoder details beyond "similar" / same encoder
""".strip())
