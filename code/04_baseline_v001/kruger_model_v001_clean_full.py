# Krüger MS Model v001 — complete clean source (Colab)
# Copyright: user's research code, reorganized without model changes.
# Set MODE in the settings section. This file uses Google Colab Drive mounting.

# ====================== ONLY THE SETTINGS YOU NEED ======================
MODE = 'review'                   # 'review', 'val', 'test', or 'train'
EVAL_THRESHOLD = 0.20            # Chosen prediction threshold (change only here)
SAVE_NIFTI = True                # For a new VAL / TEST run
SAVE_MRI_SLICES = True           # Original five-column axial MRI images (new run only)
CONFIRM_REPEAT_TEST = False     # Must be True for MODE='test'
CONFIRM_NEW_TRAINING = False    # Must be True for MODE='train'

# ====================== KNOWN GOOGLE DRIVE LOCATIONS =====================
from pathlib import Path
VIP_ROOT = Path('/content/drive/MyDrive/Wassim_Shams_VIP_MS_New_Lesion_Detection')
ORIGINAL_RUN = Path('/content/drive/MyDrive/Kruger_MS_Project_Wassim/fixed_best_training_100_cases/full_train_20261027_163449_2e7a62')
MODEL_CHECKPOINT = ORIGINAL_RUN / 'final_model.pt'
MANIFEST_CSV = str(ORIGINAL_RUN / 'fixed_manifest.csv')

# All NEW results go inside the organized VIP workspace; existing runs are read-only.
OUTPUT_ROOT = str(VIP_ROOT / '04_Experiments' / 'model_v001_reproduction')
EVAL_ROOT = VIP_ROOT / '05_Evaluation_Results'
VISUAL_ROOT = VIP_ROOT / '06_Case_Review_and_Visuals'
EXISTING_TEST020 = ORIGINAL_RUN / 'research_evidence' / 'exploratory_test_threshold_0p20_full_inference'
NEW_VAL020 = EVAL_ROOT / 'val_0p20_clean_v001'
NEW_TEST020 = EVAL_ROOT / 'test_0p20_clean_v001'

# Original pretrained model / training settings (do not change for model v001).
TRAIN_EPOCHS = 200
BEST_HYPERPARAMETERS = {
    'lr0': 0.0003430795692230243,
    'open_augment_probability': 0.5791010031427063,
    'open_noise_std': 0.014141895664497833,
    'open_bias_field_strength': 0.049001162800239514,
    'open_bias_field_sigma_vox': 24.0,
    'open_deep_supervision_weights': (0.1, 0.3, 1.0),
    'threshold': 0.25,            # Original saved checkpoint config, NOT new evaluation threshold
    'min_lesion_ml': 0.02,
}

# Fixed technical settings copied from the completed training notebook.
USE_AMP = True
USE_FAST_BIAS_FIELD = True
NUM_WORKERS = 2
PREFETCH_FACTOR = 2
MAX_OPEN_CASES_PER_WORKER = 2
INFERENCE_BATCH_SIZE = 2
PROFILE_FIRST_N_STEPS = 24
LOG_EVERY_STEPS = 25
CHECKPOINT_EVERY_STEPS = 0
CHECKPOINT_EVERY_MINUTES = 10
VALIDATE_EVERY_EPOCHS = 10
MAX_UPDATES_THIS_INVOCATION = None
SAVE_FINAL_PREDICTIONS = True
RUN_TEST_EVALUATION = False
RESUME_RUN_DIRECTORY = None
REQUIRE_GPU = True
ALLOW_DEVELOPMENT_SUBSET = False
LOCAL_CACHE_ROOT = '/content/kruger_cache'
LOCAL_CHECKPOINT_ROOT = '/content/kruger_checkpoint_staging'
PERSIST_PREPROCESS_CACHE = True
PERSISTENT_CACHE_ROOT = '/content/drive/MyDrive/Kruger_MS_Project/preprocessed_cache_v1'
READ_ONLY_EXISTING_PERSISTENT_CACHE = True  # Reuse old cache but never alter it
MIN_FREE_LOCAL_GB = 2

if MODE not in ('review','val','test','train'):
    raise ValueError('MODE must be review, val, test or train')
if not 0 < EVAL_THRESHOLD < 1:
    raise ValueError('EVAL_THRESHOLD must be between 0 and 1')
if MODE == 'test' and not CONFIRM_REPEAT_TEST:
    raise RuntimeError('You already have a completed 0.20 TEST. Set CONFIRM_REPEAT_TEST=True only if you intentionally want a new full TEST.')
if MODE == 'train' and not CONFIRM_NEW_TRAINING:
    raise RuntimeError('The 200-epoch model is already trained. Set CONFIRM_NEW_TRAINING=True only to reproduce training.')

# One-time dependencies and Google Drive mount.
import importlib.util, subprocess, sys
packages = {'nibabel':'nibabel','scipy':'scipy','numpy':'numpy','pandas':'pandas','tqdm':'tqdm','matplotlib':'matplotlib'}
missing = [package for module,package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])

import os, math, random, json, time, uuid, shutil, hashlib, base64, warnings, contextlib, tempfile, zipfile
from collections import OrderedDict, Counter
from datetime import datetime, timezone
from dataclasses import dataclass, asdict, replace
from typing import Optional, Tuple, Dict, List
from zipfile import ZipFile, ZIP_STORED
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_to_output, resample_from_to
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from IPython.display import display

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive')
if not VIP_ROOT.is_dir():
    raise FileNotFoundError(f'VIP project folder missing: {VIP_ROOT}')
if not ORIGINAL_RUN.is_dir():
    raise FileNotFoundError(f'Original completed epoch-200 run missing: {ORIGINAL_RUN}')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE, '| PyTorch:', torch.__version__)
print('Mode:', MODE, '| Chosen prediction threshold:', EVAL_THRESHOLD)

@dataclass
class Config:
    # Same model/data/training settings as the saved epoch-200 checkpoint.
    patch_size: int = 128
    voxel_spacing_mm: float = 1.0
    base_channels: int = 16
    batch_size: int = 1
    lr0: float = 1e-4
    longitudinal_epochs: int = 200
    encoder_frozen_epochs: int = 100
    threshold: float = 0.4
    min_lesion_ml: float = 0.01
    deep_supervision_heads: int = 3
    open_leaky_relu_slope: float = 0.01
    open_instance_norm_affine: bool = False
    open_conv_bias: bool = False
    open_deep_supervision_weights: Tuple[float, float, float] = (1., 1., 1.)
    open_noise_std: float = 0.03
    open_bias_field_strength: float = 0.15
    open_bias_field_sigma_vox: float = 32.0
    open_augment_probability: float = 0.5
    open_patches_per_case_per_epoch: int = 1
    open_standardize_nonzero_only: bool = False
    open_alternate_start_with_all_cases: bool = True
    use_amp: bool = False
    num_workers: int = 0
    seed: int = 42

CFG = Config()
for name, value in BEST_HYPERPARAMETERS.items():
    setattr(CFG, name, value)
CFG.longitudinal_epochs = TRAIN_EPOCHS
CFG.encoder_frozen_epochs = 0
CFG.use_amp = USE_AMP
CFG.num_workers = NUM_WORKERS
_ACTIVE_INFERENCE_BATCH_SIZE = INFERENCE_BATCH_SIZE
EVAL_CFG = replace(CFG, threshold=EVAL_THRESHOLD)  # Only difference: prediction threshold
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True
print(f'Checkpoint config: {CFG.threshold} | Evaluation: {EVAL_CFG.threshold} | patch: {CFG.patch_size}³')

# The original training run already contains the exact, audited 50/10/40 split.
# Reusing it is safer and clearer than rediscovering MRI filenames.
def fixed_split_manifest():
    path = Path(MANIFEST_CSV)
    if not path.is_file():
        raise FileNotFoundError('Original 100-case manifest missing: ' + str(path))
    frame = pd.read_csv(path, dtype={'case_id': str, 'subject_id': str})
    required = {'case_id','subject_id','baseline_flair','followup_flair','lesion_mask','split'}
    if required - set(frame.columns):
        raise ValueError('Missing manifest columns: ' + str(required - set(frame.columns)))
    counts = frame.groupby('split').size().to_dict()
    if counts != {'train':50,'val':10,'test':40}:
        raise ValueError(f'Original split changed: {counts}')
    if frame.case_id.duplicated().any() or frame.groupby('subject_id')['split'].nunique().max()!=1:
        raise ValueError('Duplicate cases or patient leakage in manifest')
    return frame

def _standardize(x: np.ndarray, nonzero_only: bool = False) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    finite = np.isfinite(x)
    if nonzero_only:
        sel = finite & (x != 0)
    else:
        sel = finite
    if not np.any(sel):
        raise ValueError('No valid voxels available for standardization.')
    mu = float(x[sel].mean())
    sd = float(x[sel].std())
    if sd < 1e-8:
        sd = 1.0
    x = (x - mu) / sd
    x[~finite] = 0.0
    return x.astype(np.float32)

def preprocess_case(bl_path: str, fu_path: str, mask_path: Optional[str] = None,
                    spacing_mm: float = 1.0,
                    nonzero_only: bool = False) -> Dict:
    """Preprocess one already-rigidly-aligned BL/FU pair into the FU 1-mm grid."""
    bl_img = nib.as_closest_canonical(nib.load(bl_path))
    fu_img = nib.as_closest_canonical(nib.load(fu_path))

    fu_1mm = resample_to_output(fu_img, voxel_sizes=(spacing_mm,)*3, order=1)
    target = (fu_1mm.shape, fu_1mm.affine)
    bl_1mm = resample_from_to(bl_img, target, order=1)

    bl = _standardize(np.asarray(bl_1mm.dataobj), nonzero_only)
    fu = _standardize(np.asarray(fu_1mm.dataobj), nonzero_only)

    mask = None
    if mask_path and str(mask_path).strip() and Path(mask_path).exists():
        m_img = nib.as_closest_canonical(nib.load(mask_path))
        m_1mm = resample_from_to(m_img, target, order=0)
        mask = (np.asarray(m_1mm.dataobj) > 0.5).astype(np.float32)

    return {
        'baseline': bl,
        'followup': fu,
        'mask': mask,
        'affine': fu_1mm.affine.copy(),
        'header': fu_1mm.header.copy(),
    }

def shift_no_wrap(x: np.ndarray, shift_xyz: Tuple[int, int, int]):
    out = np.zeros_like(x)
    src = []
    dst = []
    for n, sh in zip(x.shape, shift_xyz):
        if sh >= 0:
            src.append(slice(0, n-sh if sh else n))
            dst.append(slice(sh, n))
        else:
            src.append(slice(-sh, n))
            dst.append(slice(0, n+sh))
    out[tuple(dst)] = x[tuple(src)]
    return out

def random_bias_field(shape, strength=0.15, sigma=32.0):
    noise = np.random.randn(*shape).astype(np.float32)
    field = _smooth_bias_noise(noise, sigma)
    field = field / (field.std() + 1e-6)
    return np.exp(strength * field).astype(np.float32)

def augment_pair(bl, fu, mask, cfg: Config):
    for axis in (0, 1):
        if random.random() < 0.5:
            bl = np.flip(bl, axis=axis).copy()
            fu = np.flip(fu, axis=axis).copy()
            if mask is not None:
                mask = np.flip(mask, axis=axis).copy()

    if random.random() < cfg.open_augment_probability:
        bl = bl + np.random.normal(0, cfg.open_noise_std, size=bl.shape).astype(np.float32)
        fu = fu + np.random.normal(0, cfg.open_noise_std, size=fu.shape).astype(np.float32)

    if random.random() < cfg.open_augment_probability:
        bl = bl * random_bias_field(bl.shape, cfg.open_bias_field_strength, cfg.open_bias_field_sigma_vox)
    if random.random() < cfg.open_augment_probability:
        fu = fu * random_bias_field(fu.shape, cfg.open_bias_field_strength, cfg.open_bias_field_sigma_vox)

    mags = [random.choice((0, 1, 2)) for _ in range(3)]
    shifts = tuple(m if random.random() < 0.5 else -m for m in mags)
    if random.random() < 0.5:
        bl = shift_no_wrap(bl, shifts)
    else:
        fu = shift_no_wrap(fu, shifts)

    return bl.astype(np.float32), fu.astype(np.float32), (mask.astype(np.float32) if mask is not None else None)

from functools import lru_cache
from scipy import fft as scipy_fft

@lru_cache(maxsize=32)
def _reflect_gaussian_eigenvalues(length, sigma):
    sigma = float(sigma)
    radius = int(4.0 * sigma + 0.5)  # SciPy gaussian_filter1d's default truncate=4.
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * offsets * offsets / (sigma * sigma))
    weights /= weights.sum()
    angles = (np.pi / length) * np.arange(length, dtype=np.float64)[:, None] * offsets[None, :]
    result = np.sum(np.cos(angles) * weights[None, :], axis=1).astype(np.float32)
    result.setflags(write=False)
    return result

def _gaussian_reflect_dct(noise, sigma):
    sigma = float(sigma)
    if noise.ndim != 3 or sigma <= 1e-15 or min(noise.shape) < 4.0 * sigma:
        return ndimage.gaussian_filter(noise, sigma=sigma)
    spectrum = scipy_fft.dctn(noise, type=2, norm='ortho', workers=1)
    for axis, length in enumerate(noise.shape):
        shape = [1] * noise.ndim
        shape[axis] = length
        spectrum *= _reflect_gaussian_eigenvalues(length, sigma).reshape(shape)
    return scipy_fft.idctn(spectrum, type=2, norm='ortho', workers=1).astype(np.float32, copy=False)

def _smooth_bias_noise(noise, sigma):
    if ACTIVE_BIAS_BACKEND == 'dct-reflect-finite-v1':
        return _gaussian_reflect_dct(noise, sigma)
    return ndimage.gaussian_filter(noise, sigma=sigma)

def check_bias_backend():
    if not USE_FAST_BIAS_FIELD:
        print('Bias-field backend: original SciPy filter.')
        return 'scipy-original', {'enabled': False}
    shape = (CFG.patch_size,) * 3
    sigma = CFG.open_bias_field_sigma_vox
    noise = np.random.default_rng(28471).normal(size=shape).astype(np.float32)
    started = time.perf_counter()
    reference = ndimage.gaussian_filter(noise, sigma=sigma)
    reference_seconds = time.perf_counter() - started
    candidate = _gaussian_reflect_dct(noise, sigma)
    started = time.perf_counter()
    candidate = _gaussian_reflect_dct(noise, sigma)
    fast_seconds = time.perf_counter() - started
    strength = CFG.open_bias_field_strength
    reference_bias = np.exp(strength * reference / (reference.std() + 1e-6)).astype(np.float32)
    candidate_bias = np.exp(strength * candidate / (candidate.std() + 1e-6)).astype(np.float32)
    matched = (np.isfinite(reference_bias).all() and np.isfinite(candidate_bias).all()
               and np.allclose(candidate_bias, reference_bias, atol=2e-6, rtol=2e-6))
    statistics = {'enabled': bool(matched), 'shape': list(shape), 'sigma': float(sigma),
                  'reference_filter_seconds': reference_seconds, 'fast_filter_seconds': fast_seconds,
                  'max_absolute_bias_difference': float(np.max(np.abs(reference_bias-candidate_bias))),
                  'filter_speedup': reference_seconds / max(fast_seconds, 1e-12)}
    if matched:
        print(f'Bias-field equivalence check passed. Original filter: {reference_seconds:.3f}s; '
              f'fast filter: {fast_seconds:.3f}s; {statistics["filter_speedup"]:.1f}x for filtering only.')
        print(f'Maximum bias-field difference: {statistics["max_absolute_bias_difference"]:.3g}. '
              'Training speed must be measured separately.')
        return 'dct-reflect-finite-v1', statistics
    warnings.warn('Bias-field equivalence check failed: using the original SciPy implementation.')
    return 'scipy-original', statistics

ACTIVE_BIAS_BACKEND, BIAS_BACKEND_CHECK = 'scipy-original', {'enabled': False}
if MODE == 'train':
    ACTIVE_BIAS_BACKEND, BIAS_BACKEND_CHECK = check_bias_backend()

class ConvINLeaky(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, cfg: Config = CFG):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=cfg.open_conv_bias)
        self.norm = nn.InstanceNorm3d(out_ch, affine=cfg.open_instance_norm_affine)
        self.act = nn.LeakyReLU(cfg.open_leaky_relu_slope, inplace=True)
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class ResidualBlock3D(nn.Module):
    """[OPEN] post-activation residual reconstruction using 2 x 3³ convs."""
    def __init__(self, ch, cfg: Config = CFG):
        super().__init__()
        self.c1 = ConvINLeaky(ch, ch, cfg=cfg)
        self.c2_conv = nn.Conv3d(ch, ch, 3, padding=1, bias=cfg.open_conv_bias)
        self.c2_norm = nn.InstanceNorm3d(ch, affine=cfg.open_instance_norm_affine)
        self.act = nn.LeakyReLU(cfg.open_leaky_relu_slope, inplace=True)
    def forward(self, x):
        y = self.c1(x)
        y = self.c2_norm(self.c2_conv(y))
        return self.act(x + y)

class SharedEncoder(nn.Module):
    def __init__(self, cfg: Config = CFG):
        super().__init__()
        c = cfg.base_channels
        self.stem = ConvINLeaky(1, c, cfg=cfg)              # 128³, 16
        self.r0 = ResidualBlock3D(c, cfg)
        self.d1 = ConvINLeaky(c, c*2, stride=2, cfg=cfg)    # 64³, 32
        self.r1 = ResidualBlock3D(c*2, cfg)
        self.d2 = ConvINLeaky(c*2, c*4, stride=2, cfg=cfg)  # 32³, 64
        self.r2 = ResidualBlock3D(c*4, cfg)
        self.d3 = ConvINLeaky(c*4, c*8, stride=2, cfg=cfg)  # 16³, 128
        self.r3 = ResidualBlock3D(c*8, cfg)
        self.d4 = ConvINLeaky(c*8, c*16, stride=2, cfg=cfg) # 8³, 256
        self.r4 = ResidualBlock3D(c*16, cfg)
    def forward(self, x):
        e0 = self.r0(self.stem(x))
        e1 = self.r1(self.d1(e0))
        e2 = self.r2(self.d2(e1))
        e3 = self.r3(self.d3(e2))
        e4 = self.r4(self.d4(e3))
        return [e0, e1, e2, e3, e4]

class DecoderConv(nn.Module):
    """[OPEN] two-convolution decoder block."""
    def __init__(self, in_ch, out_ch, cfg: Config = CFG):
        super().__init__()
        self.block = nn.Sequential(
            ConvINLeaky(in_ch, out_ch, cfg=cfg),
            ConvINLeaky(out_ch, out_ch, cfg=cfg),
        )
    def forward(self, x):
        return self.block(x)

class KrugerLongitudinalNet(nn.Module):
    def __init__(self, cfg: Config = CFG):
        super().__init__()
        self.cfg = cfg
        c = cfg.base_channels
        self.encoder = SharedEncoder(cfg)  # SAME module used for both BL and FU = shared weights [PAPER]

        self.bottleneck = DecoderConv(c*32, c*16, cfg)          # 256+256 -> 256
        self.dec3 = DecoderConv(c*16 + c*16, c*8, cfg)         # up 256 + (128+128) -> 128
        self.dec2 = DecoderConv(c*8 + c*8, c*4, cfg)           # up 128 + (64+64) -> 64
        self.dec1 = DecoderConv(c*4 + c*4, c*2, cfg)           # up 64 + (32+32) -> 32
        self.dec0 = DecoderConv(c*2 + c*2, c, cfg)             # up 32 + (16+16) -> 16

        self.head32 = nn.Conv3d(c*4, 1, 1)
        self.head64 = nn.Conv3d(c*2, 1, 1)
        self.head128 = nn.Conv3d(c, 1, 1)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode='nearest')

    def forward(self, baseline, followup):
        b = self.encoder(baseline)
        f = self.encoder(followup)

        x = self.bottleneck(torch.cat([b[4], f[4]], dim=1))
        x = self.up(x)
        x = self.dec3(torch.cat([x, b[3], f[3]], dim=1))
        x = self.up(x)
        x = self.dec2(torch.cat([x, b[2], f[2]], dim=1))
        aux32 = self.head32(x)
        x = self.up(x)
        x = self.dec1(torch.cat([x, b[1], f[1]], dim=1))
        aux64 = self.head64(x)
        x = self.up(x)
        x = self.dec0(torch.cat([x, b[0], f[0]], dim=1))
        main128 = self.head128(x)
        return {'logits': main128, 'deep_supervision': [aux32, aux64, main128]}

def paper_lr(epoch_zero_based: int, total_epochs: int, lr0: float = 1e-4):
    frac = max(0.0, 1.0 - epoch_zero_based / float(total_epochs))
    return lr0 * (frac ** 0.9)

def deep_supervision_bce(outputs: Dict, target: torch.Tensor, cfg: Config = CFG):
    heads = outputs['deep_supervision']
    weights = cfg.open_deep_supervision_weights
    if len(weights) != len(heads):
        raise ValueError('Number of deep-supervision weights must equal number of heads.')
    losses = []
    for logit, w in zip(heads, weights):
        t = target if target.shape[-3:] == logit.shape[-3:] else F.interpolate(target, size=logit.shape[-3:], mode='nearest')
        losses.append(float(w) * F.binary_cross_entropy_with_logits(logit, t))
    return sum(losses) / max(1e-8, float(sum(weights)))

ORIGINAL_PREPROCESS_SHA256 = '6df6b16a749e02423077765e344ee11d46d18ae331af821f0a40e99a5436d09e'
SCIENTIFIC_SOURCE_SHA256 = 'd56a1e602b2e0abfac3f023254d2cd12d0bb556a6fe9c0d951bd01e90a79c67e'
PIPELINE_VERSION = 'kruger-fast-training-2'

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp_' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, indent=2, allow_nan=True))
    os.replace(temporary, path)

def read_training_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Manifest not found: {path}. Set MANIFEST_CSV in the first cell to your FULL dataset CSV. '
            'Use the existing columns: case_id, subject_id, baseline_flair, followup_flair, lesion_mask, split.')
    frame = pd.read_csv(path, dtype={'case_id': str, 'subject_id': str})
    required = {'case_id', 'subject_id', 'baseline_flair', 'followup_flair', 'lesion_mask', 'split'}
    if required - set(frame):
        raise ValueError(f'Missing manifest columns: {sorted(required - set(frame))}')
    for key in ('case_id', 'subject_id', 'split'):
        if frame[key].isna().any():
            raise ValueError(f'Missing {key}.')
        frame[key] = frame[key].str.strip()
        if frame[key].eq('').any():
            raise ValueError(f'Empty {key}.')
    frame['split'] = frame['split'].str.lower()
    if frame.empty or frame.case_id.duplicated().any():
        raise ValueError('Manifest is empty or contains duplicate case IDs.')
    if not set(frame.split).issubset({'train', 'val', 'test'}):
        raise ValueError('Only train / val / test splits are accepted.')
    groups = {s: set(frame.loc[frame.split.eq(s), 'subject_id']) for s in ('train', 'val', 'test')}
    if not groups['train'] or not groups['val']:
        raise ValueError('The full dataset needs both TRAIN and VAL patients.')
    if any(groups[a] & groups[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('PATIENT LEAKAGE: a patient appears in more than one split.')
    if not ALLOW_DEVELOPMENT_SUBSET and int(frame.split.eq('train').sum()) <= 8:
        raise ValueError('This manifest has eight or fewer training cases. Point MANIFEST_CSV to the larger dataset. '
                         'For a deliberate subset speed check, set ALLOW_DEVELOPMENT_SUBSET=True.')
    for _, row in frame.loc[frame.split.isin(['train', 'val'])].iterrows():
        for key in ('baseline_flair', 'followup_flair', 'lesion_mask'):
            if pd.isna(row[key]) or not Path(str(row[key])).is_file():
                raise FileNotFoundError(f'{row.case_id}: missing {key}: {row[key]}')
    print('NO PATIENT LEAKAGE. Existing manifest split preserved.')
    display(frame.groupby('split').agg(cases=('case_id', 'count'), patients=('subject_id', 'nunique')))
    return frame

def case_fingerprint(row, cfg):
    sources = []
    for key in ('baseline_flair', 'followup_flair', 'lesion_mask'):
        path = Path(str(row[key]))
        stat = path.stat()
        sources.append({'path': str(path.resolve()), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    signature = {'sources': sources, 'spacing_mm': cfg.voxel_spacing_mm,
                 'nonzero_only': cfg.open_standardize_nonzero_only,
                 'preprocessing_sha256': ORIGINAL_PREPROCESS_SHA256, 'cache_format': 2}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return key, signature

def valid_cache_folder(folder, key):
    folder = Path(folder)
    try:
        metadata = json.loads((folder / 'metadata.json').read_text())
        if metadata['key'] != key:
            return False
        for name, description in metadata['arrays'].items():
            array = np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)
            if list(array.shape) != description['shape'] or str(array.dtype) != description['dtype']:
                return False
            del array
        return set(metadata['arrays']) == {'baseline', 'followup', 'mask'}
    except (OSError, ValueError, KeyError):
        return False

def write_cache_folder(folder, key, signature, item):
    folder = Path(folder)
    temporary = folder.with_name(folder.name + '.building_' + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    try:
        metadata = {'key': key, 'signature': signature, 'affine': item['affine'].tolist(),
                    'header_type': type(item['header']).__name__,
                    'header_binary': base64.b64encode(item['header'].binaryblock).decode(),
                    'positive': bool(item['_raw_positive']), 'arrays': {}}
        for name in ('baseline', 'followup', 'mask'):
            array = item[name].astype(np.uint8 if name == 'mask' else np.float32, copy=False)
            np.save(temporary / (name + '.npy'), array, allow_pickle=False)
            metadata['arrays'][name] = {'shape': list(array.shape), 'dtype': str(array.dtype)}
        atomic_json(temporary / 'metadata.json', metadata)
        if folder.exists():
            shutil.rmtree(folder)
        os.replace(temporary, folder)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

def build_preprocessing_cache(frame, cfg):
    started = time.perf_counter()
    local_root = Path(LOCAL_CACHE_ROOT)
    local_root.mkdir(parents=True, exist_ok=True)
    persistent_root = Path(PERSISTENT_CACHE_ROOT) if PERSIST_PREPROCESS_CACHE else None
    if persistent_root is not None and READ_ONLY_EXISTING_PERSISTENT_CACHE and not persistent_root.is_dir():
        persistent_root = None  # No changes to original Drive cache.
    elif persistent_root is not None:
        persistent_root.mkdir(parents=True, exist_ok=True)
    records, counts = [], {'local_hits': 0, 'drive_cache_hits': 0, 'preprocessed': 0}
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc='Prepare MRI cache once'):
        key, signature = case_fingerprint(row, cfg)
        local = local_root / key
        persistent = persistent_root / key if persistent_root is not None else None
        if valid_cache_folder(local, key):
            counts['local_hits'] += 1
        elif persistent is not None and valid_cache_folder(persistent, key):
            needed = sum(p.stat().st_size for p in persistent.iterdir() if p.is_file())
            if shutil.disk_usage(local_root).free < needed + MIN_FREE_LOCAL_GB * 1024**3:
                raise RuntimeError('Local disk is too full for the preprocessing cache. Free local space or reduce '
                                   'the dataset per runtime; cached files on Drive remain available.')
            temporary = local.with_name(key + '.copy_' + uuid.uuid4().hex)
            try:
                shutil.copytree(persistent, temporary)
                if not valid_cache_folder(temporary, key):
                    raise RuntimeError(f'Copied cache is incomplete for {row.case_id}.')
                if local.exists():
                    shutil.rmtree(local)
                os.replace(temporary, local)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            counts['drive_cache_hits'] += 1
        else:
            item = preprocess_case(str(row.baseline_flair), str(row.followup_flair), str(row.lesion_mask),
                                   cfg.voxel_spacing_mm, cfg.open_standardize_nonzero_only)
            if item['mask'] is None:
                raise ValueError(f'Missing target after preprocessing: {row.case_id}')
            item['_raw_positive'] = bool(np.any(np.asarray(nib.load(str(row.lesion_mask)).dataobj) > 0.5))
            needed = item['baseline'].nbytes + item['followup'].nbytes + item['mask'].size
            if shutil.disk_usage(local_root).free < needed + MIN_FREE_LOCAL_GB * 1024**3:
                raise RuntimeError('Insufficient local disk for preprocessed arrays. No training has started.')
            write_cache_folder(local, key, signature, item)
            del item
            counts['preprocessed'] += 1
        if persistent is not None and not READ_ONLY_EXISTING_PERSISTENT_CACHE and not valid_cache_folder(persistent, key):
            temporary = persistent.with_name(key + '.copy_' + uuid.uuid4().hex)
            try:
                shutil.copytree(local, temporary)
                if persistent.exists():
                    shutil.rmtree(persistent)
                os.replace(temporary, persistent)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        metadata = json.loads((local / 'metadata.json').read_text())
        records.append({'case_id': str(row.case_id), 'subject_id': str(row.subject_id), 'split': str(row.split),
                        'key': key, 'folder': str(local), 'positive': metadata['positive']})
    elapsed = time.perf_counter() - started
    print('Preprocessing cache:', counts, '| seconds:', round(elapsed, 1))
    return records, {'seconds': elapsed, **counts}

def open_cached_case(record):
    folder = Path(record['folder'])
    metadata = json.loads((folder / 'metadata.json').read_text())
    item = {name: np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)
            for name in ('baseline', 'followup', 'mask')}
    item['affine'] = np.array(metadata['affine'], dtype=np.float64)
    header_type = getattr(nib, metadata['header_type'])
    item['header'] = header_type(binaryblock=base64.b64decode(metadata['header_binary']))
    return item

def fast_random_crop_triplet(bl, fu, mask, size=128):
    if any(d < size for d in bl.shape):
        pads = [(max(0, size-d)//2, max(0, size-d)-max(0, size-d)//2) for d in bl.shape]
        bl = np.pad(bl, pads, mode='constant')
        fu = np.pad(fu, pads, mode='constant')
        mask = np.pad(mask, pads, mode='constant')
    starts = [random.randint(0, d-size) if d > size else 0 for d in bl.shape]
    slices = tuple(slice(s, s+size) for s in starts)
    return tuple(np.array(a[slices], dtype=np.float32, copy=True) for a in (bl, fu, mask))

class CachedLongitudinalDataset(Dataset):
    def __init__(self, records, cfg):
        self.records = records
        self.cfg = cfg
        self.maps = OrderedDict()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, request):
        index, epoch, repeat = request
        record = self.records[index]
        started = time.perf_counter()
        if index not in self.maps:
            self.maps[index] = {name: np.load(Path(record['folder']) / (name + '.npy'),
                                            mmap_mode='r', allow_pickle=False)
                                for name in ('baseline', 'followup', 'mask')}
        self.maps.move_to_end(index)
        while len(self.maps) > MAX_OPEN_CASES_PER_WORKER:
            self.maps.popitem(last=False)
        item = self.maps[index]
        token = f'{self.cfg.seed}|{epoch}|{record["case_id"]}|{repeat}'.encode()
        sample_seed = int.from_bytes(hashlib.sha256(token).digest()[:4], 'little')
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        bl, fu, target = fast_random_crop_triplet(item['baseline'], item['followup'], item['mask'], self.cfg.patch_size)
        crop_seconds = time.perf_counter() - started
        started = time.perf_counter()
        bl, fu, target = augment_pair(bl, fu, target, self.cfg)
        return {'baseline': torch.from_numpy(np.ascontiguousarray(bl[None])),
                'followup': torch.from_numpy(np.ascontiguousarray(fu[None])),
                'target': torch.from_numpy(np.ascontiguousarray(target[None])),
                'crop_seconds': crop_seconds, 'augment_seconds': time.perf_counter() - started}

class EpochSampleSampler(Sampler):
    def __init__(self, records, cfg):
        self.records = records
        self.cfg = cfg
        self.epoch = 0
        self.skip_samples = 0

    def requests(self):
        use_all = (self.epoch % 2 == 0) if self.cfg.open_alternate_start_with_all_cases else (self.epoch % 2 == 1)
        indices = [i for i, r in enumerate(self.records) if use_all or r['positive']]
        requests = [(i, self.epoch, rep) for rep in range(self.cfg.open_patches_per_case_per_epoch) for i in indices]
        generator = torch.Generator().manual_seed(self.cfg.seed + 1000003 * self.epoch)
        order = torch.randperm(len(requests), generator=generator).tolist()
        return [requests[i] for i in order]

    def __iter__(self):
        return iter(self.requests()[self.skip_samples:])

    def __len__(self):
        return max(0, len(self.requests()) - self.skip_samples)

def seed_data_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

def make_training_loader(records, cfg):
    dataset = CachedLongitudinalDataset(records, cfg)
    sampler = EpochSampleSampler(records, cfg)
    options = {'batch_size': cfg.batch_size, 'sampler': sampler, 'num_workers': cfg.num_workers,
               'pin_memory': DEVICE.type == 'cuda', 'worker_init_fn': seed_data_worker,
               'generator': torch.Generator().manual_seed(cfg.seed + 23)}
    if cfg.num_workers:
        options.update(persistent_workers=True, prefetch_factor=PREFETCH_FACTOR, multiprocessing_context='fork')
    return DataLoader(dataset, **options), sampler

def filter_small_components(mask, min_lesion_ml=0.01, voxel_volume_mm3=1.0):
    labels, number = ndimage.label(np.asarray(mask, dtype=bool), structure=np.ones((3,3,3), dtype=np.uint8))
    if number == 0:
        return np.zeros(labels.shape, dtype=np.uint8)
    sizes = np.bincount(labels.ravel())
    retain = sizes >= int(math.ceil(min_lesion_ml * 1000.0 / voxel_volume_mm3))
    retain[0] = False
    return retain[labels].astype(np.uint8)

def probability_to_mask(prob, cfg=CFG):
    return filter_small_components(prob >= cfg.threshold, cfg.min_lesion_ml, cfg.voxel_spacing_mm**3)

def lesion_metrics_fast(pred, target, cfg=CFG):
    gt = filter_small_components(target, 0.01, cfg.voxel_spacing_mm**3)
    plab, pn = ndimage.label(np.asarray(pred, dtype=bool), structure=np.ones((3,3,3), dtype=np.uint8))
    glab, gn = ndimage.label(gt.astype(bool), structure=np.ones((3,3,3), dtype=np.uint8))
    matched_pred = set(int(p) for p in np.unique(plab[gt.astype(bool)]) if p)
    detected_gt = set(int(g) for g in np.unique(glab[np.asarray(pred, dtype=bool)]) if g)
    fp = pn - len(matched_pred)
    precision = len(matched_pred)/pn if pn else 0.0
    recall = len(detected_gt)/gn if gn else float('nan')
    f1 = (2*precision*recall/(precision+recall) if precision+recall > 0 else 0.0) if gn else (1.0 if pn == 0 else 0.0)
    denominator = int(np.asarray(pred, dtype=bool).sum()) + int(gt.astype(bool).sum())
    dice = 2*int(np.logical_and(pred, gt).sum())/denominator if denominator else 1.0
    if gn:
        gt_overlap = np.isin(glab, list(detected_gt)) if detected_gt else np.zeros_like(gt, bool)
        pred_overlap = np.isin(plab, list(matched_pred)) if matched_pred else np.zeros_like(pred, bool)
        denominator_overlap = int(gt_overlap.sum()) + int(pred_overlap.sum())
        overlap_dice = 2*int(np.logical_and(gt_overlap, pred_overlap).sum())/denominator_overlap if denominator_overlap else 0.0
    else:
        overlap_dice = float('nan')
    return {'lesion_f1': float(f1), 'full_dice': float(dice), 'lesion_sensitivity': float(recall),
            'lesion_precision': float(precision), 'fp_count': int(fp), 'fpr': float(fp/gn) if gn else float('nan'),
            'dice_overlapping_lesions': float(overlap_dice), 'gt_lesions': int(gn), 'pred_lesions': int(pn),
            'detected_gt_lesions': len(detected_gt)}

def three_even_starts(dim, patch):
    if dim <= patch:
        return [0, 0, 0]
    last = dim-patch
    return [0, int(round(last/2.0)), last]

@torch.inference_mode()
def infer_cached_volume(model, baseline, followup, cfg=CFG):
    global _ACTIVE_INFERENCE_BATCH_SIZE
    model.eval()
    patch = cfg.patch_size
    pads = [(0, max(0, patch-d)) for d in baseline.shape]
    bl = np.pad(baseline, pads) if any(p[1] for p in pads) else baseline
    fu = np.pad(followup, pads) if any(p[1] for p in pads) else followup
    axes = [Counter(three_even_starts(d, patch)) for d in bl.shape]
    positions = [(x,y,z,wx*wy*wz) for x,wx in axes[0].items()
                 for y,wy in axes[1].items() for z,wz in axes[2].items()]
    prob_sum = np.zeros(bl.shape, dtype=np.float32)
    count = np.zeros(bl.shape, dtype=np.float32)
    offset = 0
    while offset < len(positions):
        group = positions[offset:offset+_ACTIVE_INFERENCE_BATCH_SIZE]
        slices = [(slice(x,x+patch), slice(y,y+patch), slice(z,z+patch)) for x,y,z,_ in group]
        b = f = logits = probabilities = None
        try:
            b = torch.from_numpy(np.stack([bl[s] for s in slices])[:,None]).to(DEVICE)
            f = torch.from_numpy(np.stack([fu[s] for s in slices])[:,None]).to(DEVICE)
            with amp_context(cfg):
                logits = model(b, f)['logits']
            probabilities = torch.sigmoid(logits.float()).cpu().numpy()[:,0]
        except torch.cuda.OutOfMemoryError:
            if _ACTIVE_INFERENCE_BATCH_SIZE == 1:
                raise
            b = f = logits = probabilities = None
            torch.cuda.empty_cache()
            _ACTIVE_INFERENCE_BATCH_SIZE = 1
            print('Inference memory limit reached; using one crop per batch for subsequent cases.')
            continue
        for sl, probability, position in zip(slices, probabilities, group):
            weight = position[3]
            prob_sum[sl] += probability*weight
            count[sl] += weight
        offset += len(group)
        del b, f, logits, probabilities
    original_shape = baseline.shape
    sl = tuple(slice(0,d) for d in original_shape)
    uncovered = int(np.count_nonzero(count[sl] == 0))
    if uncovered:
        warnings.warn(f'Original 27-crop inference leaves {uncovered} voxels uncovered for shape {original_shape}. '
                      'The original positions are preserved; review coverage before interpreting these predictions.')
    return (prob_sum/np.maximum(count, 1.0))[sl]

def export_prediction(record, item, probability, prediction, out):
    folder = Path(out)/record['case_id']
    folder.mkdir(parents=True, exist_ok=True)
    for name, array, dtype in [('probability', probability, np.float32), ('prediction', prediction, np.uint8)]:
        header = item['header'].copy()
        header.set_data_dtype(dtype)
        image = nib.Nifti1Image(array.astype(dtype, copy=False), item['affine'], header=header)
        nib.save(image, folder / (name+'_1mm.nii.gz'))

def strict_metrics_as_search_v3(prediction, target, cfg):
    """Exact one-to-one F1 definition from the completed Bayesian v3 search."""
    legacy = lesion_metrics_fast(prediction, target, cfg)
    gt = filter_small_components(target, 0.01, cfg.voxel_spacing_mm ** 3)
    pred = np.asarray(prediction, dtype=bool)
    plab, pn = ndimage.label(pred, structure=np.ones((3, 3, 3), dtype=np.uint8))
    glab, gn = ndimage.label(gt.astype(bool), structure=np.ones((3, 3, 3), dtype=np.uint8))
    pred_sizes = np.bincount(plab.ravel(), minlength=pn + 1)
    gt_sizes = np.bincount(glab.ravel(), minlength=gn + 1)
    matched = 0
    if gn and pn:
        vox = glab > 0
        gi = glab[vox]
        pi = plab[vox]
        hits = pi > 0
        pair_indices, intersections = np.unique(
            (gi[hits].astype(np.int64) - 1) * pn + (pi[hits].astype(np.int64) - 1),
            return_counts=True
        )
        gi_idx = pair_indices // pn
        pi_idx = pair_indices % pn
        pair_dice = 2 * intersections / (gt_sizes[gi_idx + 1] + pred_sizes[pi_idx + 1])
        good = pair_dice >= 0.10
        if np.any(good):
            graph = csr_matrix((np.ones(int(good.sum()), dtype=np.uint8),
                               (gi_idx[good], pi_idx[good])), shape=(gn, pn))
            matched = int(np.count_nonzero(
                maximum_bipartite_matching(graph, perm_type='column') >= 0
            ))
    fp = pn - matched
    precision = matched / pn if pn else 0.0
    recall = matched / gn if gn else float('nan')
    f1 = ((2 * matched / (pn + gn)) if (pn + gn) else 0.0) if gn else (1.0 if pn == 0 else 0.0)
    return {**legacy, 'lesion_f1': float(f1), 'lesion_precision': float(precision),
            'lesion_sensitivity': float(recall), 'fp_count': int(fp),
            'fpr': float(fp / gn) if gn else float('nan'),
            'detected_gt_lesions': int(matched),
            'legacy_lesion_f1': float(legacy['lesion_f1']),
            'legacy_fp_count': int(legacy['fp_count']),
            'prediction_fraction': float(pred.mean()),
            'largest_component_fraction': float(pred_sizes[1:].max() / pred.size) if pn else 0.0,
            'matched_pairs': int(matched)}

def save_one_five_column_slice(base, follow, gt, pred, case_id, z, destination, split):
    import matplotlib.pyplot as plt
    raw_gt = np.asarray(gt[:, :, z], dtype=bool).T
    predicted = np.asarray(pred[:, :, z], dtype=bool).T
    base2d = np.asarray(base[:, :, z]).T
    follow2d = np.asarray(follow[:, :, z]).T
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.8), dpi=115)
    for c in range(5):
        axes[c].imshow(base2d if c == 0 else follow2d, cmap='gray', origin='lower')
        axes[c].axis('off')
    gt_rgba = np.zeros((*raw_gt.shape, 4), dtype=np.float32)
    gt_rgba[raw_gt] = (0, 1, 0, 0.85)
    axes[2].imshow(gt_rgba, origin='lower')
    pred_rgba = np.zeros((*raw_gt.shape, 4), dtype=np.float32)
    pred_rgba[predicted] = (1, 0, 0, 0.85)
    axes[3].imshow(pred_rgba, origin='lower')
    difference = np.zeros((*raw_gt.shape, 4), dtype=np.float32)
    difference[predicted & raw_gt] = (1, 1, 0, 0.9)   # yellow: overlap
    difference[predicted & ~raw_gt] = (1, 0, 0, 0.85) # red: predicted only
    difference[raw_gt & ~predicted] = (0, 1, 1, 0.9) # cyan: annotation only
    axes[4].imshow(difference, origin='lower')
    for ax, name in zip(axes, ('Baseline FLAIR', 'Follow-up FLAIR',
                               'GT (green)', 'Prediction (red)', 'Overlap / FP / Missed')):
        ax.set_title(name, fontsize=9)
    fig.suptitle(f'{split.upper()} | Case {case_id} | Axial slice z={z} | '
                 f'GT voxels={int(raw_gt.sum())} | Prediction voxels={int(predicted.sum())}', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(destination, dpi=115, bbox_inches='tight')
    plt.close(fig)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

def amp_context(cfg):
    return torch.autocast('cuda', dtype=torch.float16) if cfg.use_amp and DEVICE.type == 'cuda' else contextlib.nullcontext()

def capture_random_states():
    numpy_state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': (numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                      int(numpy_state[3]), float(numpy_state[4])),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_random_states(states):
    random.setstate(states['python'])
    s = states['numpy']
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(states['torch'].cpu())
    if torch.cuda.is_available() and states['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in states['cuda']])

def atomic_torch_save(payload, destination, rotate=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Path(LOCAL_CHECKPOINT_ROOT).mkdir(parents=True, exist_ok=True)
    staging = Path(LOCAL_CHECKPOINT_ROOT) / ('checkpoint_' + uuid.uuid4().hex + '.pt')
    temporary = destination.with_name(destination.name + '.tmp_' + uuid.uuid4().hex)
    try:
        torch.save(payload, staging)
        shutil.copyfile(staging, temporary)
        if rotate and destination.exists():
            os.replace(destination, destination.with_name('previous.pt'))
        os.replace(temporary, destination)
    finally:
        staging.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)

def latest_valid_checkpoint(out, contract):
    checkpoints = Path(out) / 'checkpoints'
    errors = []
    for name in ('latest.pt', 'previous.pt'):
        path = checkpoints / name
        if not path.exists():
            continue
        try:
            saved = torch.load(path, map_location='cpu', weights_only=True)
        except Exception as exc:
            errors.append(f'{name}: {type(exc).__name__}')
            continue
        if saved.get('contract') != contract:
            raise ValueError('Checkpoint belongs to different data/settings/code. Use its original settings or a new run folder.')
        if not {'model', 'optimizer', 'scaler', 'progress', 'rng'}.issubset(saved):
            errors.append(f'{name}: missing resume state')
            continue
        print('Restoring:', path)
        return saved
    if errors:
        raise RuntimeError('No readable resume checkpoint: ' + '; '.join(errors))
    return None

def save_training_state(out, model, optimizer, scaler, progress, contract):
    payload = {'format_version': 1, 'contract': contract, 'config': asdict(CFG),
               'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'scaler': scaler.state_dict(), 'progress': progress, 'rng': capture_random_states()}
    atomic_torch_save(payload, Path(out) / 'checkpoints' / 'latest.pt', rotate=True)

def validate_cached(model, records, cfg, prediction_directory=None):
    started = time.perf_counter()
    rows = []
    for record in tqdm(records, desc='Full-volume validation'):
        item = open_cached_case(record)
        prob = infer_cached_volume(model, item['baseline'], item['followup'], cfg)
        if not np.isfinite(prob).all():
            raise FloatingPointError('Nonfinite inference probabilities; check AMP/loss.')
        pred = probability_to_mask(prob, cfg)
        if prediction_directory is not None:
            export_prediction(record, item, prob, pred, prediction_directory)
        rows.append({'case_id': record['case_id'], 'subject_id': record['subject_id'],
                     **lesion_metrics_fast(pred, item['mask'], cfg)})
    per_case = pd.DataFrame(rows)
    fields = ['lesion_f1', 'full_dice', 'lesion_sensitivity', 'lesion_precision', 'fp_count',
              'fpr', 'dice_overlapping_lesions']
    means = per_case.groupby('subject_id')[fields].mean().mean()
    summary = {name: float(means[name]) for name in fields}
    summary.update(seconds=time.perf_counter()-started, patients=int(per_case.subject_id.nunique()),
                   cases=len(per_case), total_gt_lesions=int(per_case.gt_lesions.sum()),
                   total_detected_gt_lesions=int(per_case.detected_gt_lesions.sum()),
                   total_fp_count=int(per_case.fp_count.sum()))
    return per_case, summary

def initial_progress():
    return {'epoch': 0, 'samples_done': 0, 'batches_done': 0, 'loss_sum': 0.0,
            'epoch_wall_seconds': 0.0, 'epoch_loader_wait_seconds': 0.0,
            'epoch_crop_seconds': 0.0, 'epoch_augmentation_seconds': 0.0,
            'global_step': 0, 'history': [], 'best_validation_f1': -1.0,
            'best_validation_dice': -1.0, 'best_validation_fp': float('inf')}

def train_fast(model, records, val_records, cfg, out, contract):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr0)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.use_amp and DEVICE.type == 'cuda')
    loader, sampler = make_training_loader(records, cfg)
    saved = latest_valid_checkpoint(out, contract)
    progress = initial_progress()
    if saved is not None:
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(DEVICE) if key != 'step' else value.cpu()
        scaler.load_state_dict(saved['scaler'])
        progress = saved['progress']
        history_path = Path(out) / 'training_history.csv'
        if history_path.is_file():
            recorded = pd.read_csv(history_path)
            if 'epoch_end_checkpoint_seconds' in recorded:
                timing_by_step = recorded.set_index('global_step')['epoch_end_checkpoint_seconds'].to_dict()
                for row in progress['history']:
                    if row['global_step'] in timing_by_step:
                        row['epoch_end_checkpoint_seconds'] = float(timing_by_step[row['global_step']])
        restore_random_states(saved['rng'])
        print(f'Resume epoch {progress["epoch"]+1}; completed samples in that epoch: {progress["samples_done"]}.')
        del saved
    else:
        save_training_state(out, model, optimizer, scaler, progress, contract)
    invocation_updates = 0
    last_saved_step = progress['global_step']
    last_saved_time = time.perf_counter()
    try:
        while progress['epoch'] < cfg.longitudinal_epochs:
            epoch = progress['epoch']
            lr = paper_lr(epoch, cfg.longitudinal_epochs, cfg.lr0)
            for group in optimizer.param_groups:
                group['lr'] = lr
            for parameter in model.encoder.parameters():
                parameter.requires_grad = epoch >= cfg.encoder_frozen_epochs
            sampler.epoch, sampler.skip_samples = epoch, progress['samples_done']
            total_samples = len(sampler.requests())
            if total_samples == 0:
                raise ValueError('The selected alternating training subset is empty.')
            if progress['samples_done'] > total_samples:
                raise ValueError('Checkpoint sample cursor exceeds this epoch length.')
            model.train()
            loss_sum = torch.tensor(progress['loss_sum'], device=DEVICE, dtype=torch.float32)
            base_elapsed = progress['epoch_wall_seconds']
            epoch_started = time.perf_counter()
            gpu_events = []
            iterator = iter(loader)
            remaining_batches = math.ceil((total_samples-progress['samples_done']) / cfg.batch_size)
            for _ in range(remaining_batches):
                wait_started = time.perf_counter()
                batch = next(iterator)
                progress['epoch_crop_seconds'] += float(batch['crop_seconds'].sum().item())
                progress['epoch_augmentation_seconds'] += float(batch['augment_seconds'].sum().item())
                progress['epoch_loader_wait_seconds'] += time.perf_counter()-wait_started
                measure = DEVICE.type == 'cuda' and invocation_updates < PROFILE_FIRST_N_STEPS
                if measure:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                bl = batch['baseline'].to(DEVICE, non_blocking=True)
                fu = batch['followup'].to(DEVICE, non_blocking=True)
                target = batch['target'].to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with amp_context(cfg):
                    output = model(bl, fu)
                    loss = deep_supervision_bce(output, target, cfg)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if measure:
                    end.record()
                    gpu_events.append((begin, end))
                loss_sum += loss.detach().float()
                progress['samples_done'] += int(bl.shape[0])
                progress['batches_done'] += 1
                progress['global_step'] += 1
                invocation_updates += 1
                del bl, fu, target, output, loss, batch
                elapsed = time.perf_counter()-last_saved_time
                pause = MAX_UPDATES_THIS_INVOCATION is not None and invocation_updates >= MAX_UPDATES_THIS_INVOCATION
                save_due = ((CHECKPOINT_EVERY_STEPS > 0 and progress['global_step']-last_saved_step >= CHECKPOINT_EVERY_STEPS)
                            or (CHECKPOINT_EVERY_MINUTES > 0 and elapsed >= CHECKPOINT_EVERY_MINUTES*60))
                log_due = LOG_EVERY_STEPS > 0 and progress['global_step'] % LOG_EVERY_STEPS == 0
                if pause or save_due or log_due:
                    progress['loss_sum'] = float(loss_sum.item())
                    if not math.isfinite(progress['loss_sum']):
                        raise FloatingPointError('Nonfinite training loss. Latest earlier checkpoint remains available.')
                    if log_due:
                        print(f'Epoch {epoch+1}/{cfg.longitudinal_epochs} | '
                              f'samples {progress["samples_done"]}/{total_samples} | '
                              f'mean loss={progress["loss_sum"]/progress["batches_done"]:.6f}')
                if pause or save_due:
                    progress['epoch_wall_seconds'] = base_elapsed+time.perf_counter()-epoch_started
                    save_training_state(out, model, optimizer, scaler, progress, contract)
                    last_saved_step, last_saved_time = progress['global_step'], time.perf_counter()
                if pause:
                    if gpu_events:
                        torch.cuda.synchronize()
                        milliseconds = float(np.mean([a.elapsed_time(b) for a,b in gpu_events]))
                        print(f'GPU step sample: {milliseconds:.1f} ms; includes warmup.')
                        print(f'Peak allocated GPU memory: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB.')
                    print(f'Current epoch recorded wall time: {progress["epoch_wall_seconds"]:.1f}s; '
                          f'blocking loader wait: {progress["epoch_loader_wait_seconds"]:.1f}s.')
                    print('Paused at a completed batch. Resume folder:', out)
                    return model, progress, True
            progress['loss_sum'] = float(loss_sum.item())
            if not math.isfinite(progress['loss_sum']):
                raise FloatingPointError('Nonfinite epoch loss.')
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize()
            gpu_mean_ms = float(np.mean([a.elapsed_time(b) for a, b in gpu_events])) if gpu_events else None
            epoch_seconds = base_elapsed+time.perf_counter()-epoch_started
            row = {'epoch': epoch+1, 'loss': progress['loss_sum']/progress['batches_done'], 'lr': lr,
                   'samples': total_samples, 'training_seconds': epoch_seconds,
                   'loader_wait_seconds': progress['epoch_loader_wait_seconds'],
                   'gpu_profile_mean_ms': gpu_mean_ms, 'global_step': progress['global_step'],
                   'crop_cpu_seconds_per_patch': progress['epoch_crop_seconds']/total_samples,
                   'augmentation_cpu_seconds_per_patch': progress['epoch_augmentation_seconds']/total_samples}
            progress['history'].append(row)
            print(f'Epoch {epoch+1:03d}/{cfg.longitudinal_epochs} | loss={row["loss"]:.6f} | '
                  f'lr={lr:.3e} | train={epoch_seconds:.1f}s | loader wait={row["loader_wait_seconds"]:.1f}s')
            if gpu_mean_ms is not None:
                print(f'GPU step sample: {gpu_mean_ms:.1f} ms (includes warmup; {len(gpu_events)} measured batches).')
            print(f'CPU preparation per patch: crop/open={row["crop_cpu_seconds_per_patch"]:.3f}s; '
                  f'augmentation={row["augmentation_cpu_seconds_per_patch"]:.3f}s. Worker times can overlap GPU work.')
            progress.update(epoch=epoch+1, samples_done=0, batches_done=0, loss_sum=0.0,
                            epoch_wall_seconds=0.0, epoch_loader_wait_seconds=0.0,
                            epoch_crop_seconds=0.0, epoch_augmentation_seconds=0.0)
            checkpoint_started = time.perf_counter()
            save_training_state(out, model, optimizer, scaler, progress, contract)
            row['epoch_end_checkpoint_seconds'] = time.perf_counter()-checkpoint_started
            pd.DataFrame(progress['history']).to_csv(Path(out) / 'training_history.csv', index=False)
            print(f'Epoch-end checkpoint: {row["epoch_end_checkpoint_seconds"]:.2f}s (additional to train time).')
            last_saved_step, last_saved_time = progress['global_step'], time.perf_counter()
            if VALIDATE_EVERY_EPOCHS > 0 and progress['epoch'] % VALIDATE_EVERY_EPOCHS == 0:
                cases, summary = validate_cached(model, val_records, cfg)
                cases.to_csv(Path(out) / f'validation_epoch_{progress["epoch"]:03d}.csv', index=False)
                score = (summary['lesion_f1'], summary['full_dice'], -summary['fp_count'])
                previous = (progress['best_validation_f1'], progress['best_validation_dice'], -progress['best_validation_fp'])
                if score > previous:
                    progress.update(best_validation_f1=score[0], best_validation_dice=score[1], best_validation_fp=-score[2])
                    atomic_torch_save({'model': model.state_dict(), 'config': asdict(cfg),
                                       'epoch': progress['epoch'], 'validation': summary}, Path(out) / 'best_validation_model.pt')
                atomic_json(Path(out) / 'latest_validation.json', summary)
                save_training_state(out, model, optimizer, scaler, progress, contract)
        return model, progress, False
    except KeyboardInterrupt:
        print('Interrupted. Resume from the last complete published checkpoint in:', out)
        print('Any batches after that checkpoint will be repeated; the whole model will not restart.')
        raise
    finally:
        iterator = getattr(loader, '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()
        del loader

def run_full_training():
    if REQUIRE_GPU and DEVICE.type != 'cuda':
        raise RuntimeError('Select Runtime > Change runtime type > T4 GPU in Colab.')
    if TRAIN_EPOCHS < 1 or CFG.batch_size != 1 or CFG.patch_size != 128:
        raise ValueError('Require positive epochs; this notebook preserves patch_size=128 and batch_size=1.')
    if CFG.encoder_frozen_epochs != 0:
        raise ValueError('No pretrained encoder is loaded. Keep encoder_frozen_epochs=0.')
    if MAX_UPDATES_THIS_INVOCATION is not None and MAX_UPDATES_THIS_INVOCATION < 1:
        raise ValueError('MAX_UPDATES_THIS_INVOCATION must be None or positive.')
    frame = read_training_manifest(MANIFEST_CSV)
    selected = frame.loc[frame.split.isin(['train', 'val'])].copy()
    records, cache_stats = build_preprocessing_cache(selected, CFG)
    train_records = [r for r in records if r['split'] == 'train']
    val_records = [r for r in records if r['split'] == 'val']
    if not any(r['positive'] for r in train_records):
        raise ValueError('No positive training masks for alternating training.')
    training_cfg = asdict(CFG)
    training_cfg.pop('num_workers')  # Stateless samples allow a worker-count change on resume.
    contract = {'pipeline_version': PIPELINE_VERSION, 'scientific_source_sha256': SCIENTIFIC_SOURCE_SHA256,
                'config': training_cfg, 'manifest_sha256': hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
                'case_fingerprints': [(r['case_id'], r['key']) for r in records],
                'sample_seed_policy': 'sha256(seed,epoch,case_id,repeat)',
                'bias_filter_backend': ACTIVE_BIAS_BACKEND,
                'validate_every_epochs': VALIDATE_EVERY_EPOCHS}
    if RESUME_RUN_DIRECTORY is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        out = Path(OUTPUT_ROOT) / ('full_train_' + stamp)
        out.mkdir(parents=True)
        atomic_json(out / 'run_contract.json', contract)
        frame.to_csv(out / 'fixed_manifest.csv', index=False)
        atomic_json(out / 'settings.json', {'model': asdict(CFG), 'inference_batch_size': INFERENCE_BATCH_SIZE,
                                          'AMP': CFG.use_amp, 'workers': CFG.num_workers})
    else:
        out = Path(RESUME_RUN_DIRECTORY)
        if not (out / 'run_contract.json').is_file():
            raise FileNotFoundError('Resume directory must be an optimized full-training folder from this notebook.')
        if json.loads((out / 'run_contract.json').read_text()) != json.loads(json.dumps(contract)):
            raise ValueError('Resume settings/data differ from the saved run. Restore settings or start a new folder.')
        if not any((out / 'checkpoints' / f).is_file() for f in ('latest.pt', 'previous.pt')):
            raise FileNotFoundError('No completed training checkpoint in the requested resume folder.')
    atomic_json(out / 'cache_preparation.json', cache_stats)
    atomic_json(out / 'bias_backend_check.json', BIAS_BACKEND_CHECK)
    print('\nOutputs:', out)
    print('Copy this path into RESUME_RUN_DIRECTORY after any runtime interruption.')
    print(f'TRAIN cases={len(train_records)}, VAL cases={len(val_records)}; '
          f'epochs={CFG.longitudinal_epochs}; encoder trains from epoch 1; AMP={CFG.use_amp}; workers={CFG.num_workers}.')
    print('Fresh full-training model; the completed grid is not rerun. TEST is held out.')
    seed_everything(CFG.seed)
    model = KrugerLongitudinalNet(CFG).to(DEVICE)
    model, progress, paused = train_fast(model, train_records, val_records, CFG, out, contract)
    if paused:
        return {'directory': str(out), 'paused': True, 'progress': progress}
    if not (out / 'final_model.pt').is_file():
        atomic_torch_save({'model': model.state_dict(), 'config': asdict(CFG), 'epoch': progress['epoch'],
                           'contract': contract}, out / 'final_model.pt')
    missing_val_exports = SAVE_FINAL_PREDICTIONS and any(
        not (out / 'validation_predictions' / r['case_id'] / (name+'_1mm.nii.gz')).is_file()
        for r in val_records for name in ('probability', 'prediction'))
    if missing_val_exports or not (out / 'final_validation.json').is_file() or not (out / 'validation_per_case.csv').is_file():
        cases, summary = validate_cached(model, val_records, CFG,
                                         out / 'validation_predictions' if SAVE_FINAL_PREDICTIONS else None)
        cases.to_csv(out / 'validation_per_case.csv', index=False)
        atomic_json(out / 'final_validation.json', summary)
    else:
        cases = pd.read_csv(out / 'validation_per_case.csv', dtype={'case_id': str, 'subject_id': str})
        summary = json.loads((out / 'final_validation.json').read_text())
        print('Reusing saved final validation; no inference repeated.')
    print('FULL TRAINING COMPLETE. Final validation:', summary)
    display(cases)
    test_summary = None
    if RUN_TEST_EVALUATION:
        test_frame = frame.loc[frame.split.eq('test')]
        if test_frame.empty:
            print('No TEST cases in this manifest.')
        elif (not (out / 'test_results.json').is_file() or (SAVE_FINAL_PREDICTIONS and any(
                not (out / 'test_predictions' / str(r.case_id) / (name+'_1mm.nii.gz')).is_file()
                for _, r in test_frame.iterrows() for name in ('probability', 'prediction')))):
            test_records, _ = build_preprocessing_cache(test_frame, CFG)
            test_cases, test_summary = validate_cached(model, test_records, CFG,
                                                       out / 'test_predictions' if SAVE_FINAL_PREDICTIONS else None)
            test_cases.to_csv(out / 'test_per_case.csv', index=False)
            atomic_json(out / 'test_results.json', test_summary)
        else:
            test_summary = json.loads((out / 'test_results.json').read_text())
    return {'directory': str(out), 'paused': False, 'validation': summary, 'test': test_summary}

# Load the exact original model weights. Training uses CFG (threshold=0.25),
# while the evaluation below uses EVAL_CFG (threshold=0.20).
def sha256(path, chunk=4*1024*1024):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def frozen_model_and_records(run_dir, split):
    run_dir = Path(run_dir)
    history = pd.read_csv(run_dir / 'training_history.csv')
    if pd.to_numeric(history.epoch).astype(int).tolist() != list(range(1, 201)):
        raise ValueError('Training history does not show all 200 epochs')
    ckpt = run_dir / 'final_model.pt'
    saved = torch.load(ckpt, map_location='cpu', weights_only=True)
    if saved.get('epoch') != 200:
        raise ValueError('Not an epoch-200 checkpoint')
    if json.loads(json.dumps(saved.get('config'),sort_keys=True)) != json.loads(json.dumps(asdict(CFG),sort_keys=True)):
        raise ValueError('Original checkpoint configuration mismatch. Do NOT edit BEST_HYPERPARAMETERS threshold.')
    contract = json.loads((run_dir/'run_contract.json').read_text())
    if json.loads(json.dumps(saved.get('contract'),sort_keys=True)) != contract:
        raise ValueError('Saved model and training contract disagree')
    frame = fixed_split_manifest()
    selected = frame.loc[frame.split.eq(split)].copy()
    model = KrugerLongitudinalNet(CFG).to(DEVICE)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    return model, selected, ckpt

def review_saved_version1():
    if not MODEL_CHECKPOINT.is_file():
        raise FileNotFoundError(f'Frozen model checkpoint not found: {MODEL_CHECKPOINT}')
    if not EXISTING_TEST020.is_dir():
        print('Saved original 0.20 TEST folder not at expected path:', EXISTING_TEST020)
        return
    summary_file = EXISTING_TEST020 / 'strict_summary.json'
    csv_file = EXISTING_TEST020 / 'per_case_strict_metrics.csv'
    lock_file = EXISTING_TEST020 / 'completed_and_locked.json'
    if not all(p.is_file() for p in (summary_file,csv_file,lock_file)):
        raise RuntimeError('Incomplete saved 0.20 TEST evidence: check original run.')
    summary = json.loads(summary_file.read_text())
    cases = pd.read_csv(csv_file,dtype={'case_id':str,'subject_id':str})
    if len(cases)!=40 or cases.case_id.nunique()!=40 or abs(float(summary['selected_prediction_threshold'])-0.20)>1e-10:
        raise ValueError('Saved 0.20 results do not confirm 40 cases and threshold 0.20')
    print('\nMODEL v001 | FROZEN EPOCH 200 | TEST 0.20 (saved exploratory results)')
    print('40 cases:', len(cases), '| Checkpoint:', MODEL_CHECKPOINT)
    print('Patient-average strict F1:', round(float(summary['means_by_patient']['lesion_f1']),6))
    print('Patient-average full Dice:', round(float(summary['means_by_patient']['full_dice']),6))
    print('TP:',summary['total_matched_lesions'],'FP:',summary['total_false_positive_lesions'],
          'FN:',summary['total_gt_lesions']-summary['total_matched_lesions'])
    print('Original 0.20 saved NIfTI / image ZIPs:', EXISTING_TEST020)
    print('No original files changed.')

# Full-volume inference, strict scoring and original five-column MRI exports.
# Runs ONLY when MODE='val' or MODE='test'. Never overwrites old evidence.
def atomic_copy(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError('Refusing to overwrite: '+str(destination))
    temp = destination.with_name(destination.name+'.partial_'+uuid.uuid4().hex)
    try:
        shutil.copyfile(source,temp)
        os.replace(temp,destination)
    finally:
        temp.unlink(missing_ok=True)

def evaluate_one_case(model, record, target, image_target, ckpt_hash, split):
    case_id = record['case_id']
    result_json = target / 'cases' / case_id / 'case_result.json'
    nifti_dir = target / 'prediction_volumes' / case_id
    zip_dest = image_target / 'mri_slice_archives' / (case_id + '.zip')
    has_nifti = (not SAVE_NIFTI or all((nifti_dir / (name+'_1mm.nii.gz')).is_file()
                                     for name in ('probability','prediction')))
    has_images = (not SAVE_MRI_SLICES or (zip_dest.is_file() and zipfile.is_zipfile(zip_dest)))
    if result_json.is_file() and has_nifti and has_images:
        saved = json.loads(result_json.read_text())
        if saved.get('checkpoint_sha256') != ckpt_hash or saved.get('threshold') != EVAL_THRESHOLD:
            raise ValueError('Existing case result has incompatible settings: '+case_id)
        return saved['metrics']
    if result_json.is_file():
        raise RuntimeError('Partial case output found; inspect before rerunning: '+str(result_json))
    item = open_cached_case(record)
    prob = infer_cached_volume(model, item['baseline'], item['followup'], CFG)
    if not np.isfinite(prob).all():
        raise ValueError('Nonfinite model probabilities for '+case_id)
    pred = probability_to_mask(prob, EVAL_CFG)
    metrics = strict_metrics_as_search_v3(pred, item['mask'], EVAL_CFG)
    row = {'split':split, 'case_id':case_id, 'subject_id':record['subject_id'], **metrics}
    with tempfile.TemporaryDirectory(dir='/content',prefix='kruger_v001_') as tmp:
        local=Path(tmp)
        if SAVE_NIFTI:
            export_prediction(record,item,prob,pred,local/'prediction_volumes')
            for stem in ('probability','prediction'):
                src=local/'prediction_volumes'/case_id/(stem+'_1mm.nii.gz')
                atomic_copy(src,nifti_dir/src.name)
        if SAVE_MRI_SLICES:
            mask = np.asarray(item['mask']) > 0
            relevant = np.flatnonzero(np.any(mask | (pred>0),axis=(0,1)))
            index=[]
            png_dir=local/'slices'
            png_dir.mkdir()
            for z in relevant:
                z=int(z)
                filename=png_dir/f'axial_z{z:03d}.png'
                save_one_five_column_slice(item['baseline'],item['followup'],mask,pred,case_id,z,
                                           filename,f'{split}_0p20')
                index.append({'case_id':case_id,'axial_z':z,'gt_voxels':int(mask[:,:,z].sum()),
                              'pred_voxels':int((pred[:,:,z]>0).sum()),'file':filename.name})
            pd.DataFrame(index,columns=['case_id','axial_z','gt_voxels','pred_voxels','file']).to_csv(
                local/'mri_slice_index.csv',index=False)
            archive=local/(case_id+'.zip')
            with ZipFile(archive,'w',ZIP_STORED) as z:
                for p in sorted(png_dir.glob('*.png')):
                    z.write(p,p.name)
                z.write(local/'mri_slice_index.csv','mri_slice_index.csv')
            atomic_copy(archive,zip_dest)
            row['png_slices_saved']=len(relevant)
    atomic_json(result_json,{
        'case_id':case_id,'threshold':EVAL_THRESHOLD,'checkpoint_sha256':ckpt_hash,
        'metrics':row,'nifti_directory':str(nifti_dir) if SAVE_NIFTI else None,
        'png_archive':str(zip_dest) if SAVE_MRI_SLICES else None,
        'completed_utc':datetime.now(timezone.utc).isoformat()})
    return row

def evaluate_full_split(split):
    if split not in ('val','test'):
        raise ValueError(split)
    if REQUIRE_GPU and DEVICE.type!='cuda':
        raise RuntimeError('Choose a GPU runtime in Google Colab')
    target = NEW_VAL020 if split=='val' else NEW_TEST020
    image_target = VISUAL_ROOT / target.name
    if (target / 'completed_and_locked.json').is_file():
        print('Already completed; original outputs are not repeated:',target)
        return pd.read_csv(target/'per_case_strict_metrics.csv')
    model,frame,ckpt = frozen_model_and_records(ORIGINAL_RUN,split)
    checkpoint_hash=sha256(ckpt)
    if split=='test':
        prior=json.loads((ORIGINAL_RUN/'research_evidence'/'test'/'strict_summary.json').read_text())
        if checkpoint_hash != prior.get('checkpoint_sha256'):
            raise ValueError('Checkpoint SHA differs from original TEST')
    contract={
        'model_version':'v001','experiment':'exploratory_'+split+'_0p20_clean',
        'checkpoint':str(ckpt),'checkpoint_sha256':checkpoint_hash,
        'split':split,'cases':len(frame),'threshold':EVAL_THRESHOLD,
        'training_config_threshold':CFG.threshold,'min_prediction_ml':EVAL_CFG.min_lesion_ml,
        'ground_truth_min_ml':0.01,'strict_lesion_pair_dice':0.10,
        'save_nifti':SAVE_NIFTI,'save_mri_slices':SAVE_MRI_SLICES,
    }
    contract_file=target/'evidence_contract.json'
    if contract_file.is_file():
        if json.loads(contract_file.read_text())!=contract:
            raise ValueError('Existing results have different configuration; refusing to mix runs')
    else:
        atomic_json(contract_file,contract)
    records,_=build_preprocessing_cache(frame,CFG)
    rows=[]
    try:
        with torch.inference_mode():
            for i,r in enumerate(records,1):
                row=evaluate_one_case(model,r,target,image_target,checkpoint_hash,split)
                rows.append(row)
                print(f'[{split.upper()} {i}/{len(records)}] {r["case_id"]}: F1={row["lesion_f1"]:.4f}, Dice={row["full_dice"]:.4f}')
    finally:
        del model
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
    per_case=pd.DataFrame(rows).sort_values('case_id')
    expected=10 if split=='val' else 40
    if len(per_case)!=expected or per_case.case_id.nunique()!=expected:
        raise RuntimeError(f'Incomplete {split} evidence, got {len(per_case)} / {expected}')
    per_case.to_csv(target/'per_case_strict_metrics.csv',index=False)
    avg=per_case.groupby('subject_id')[['lesion_f1','full_dice']].mean().mean()
    gt=int(per_case.gt_lesions.sum()); tp=int(per_case.detected_gt_lesions.sum()); fp=int(per_case.fp_count.sum())
    summary={
        'analysis_type':'EXPLORATORY model v001 full MRI inference',
        'split':split,'cases':expected,'subjects':per_case.subject_id.nunique(),
        'selected_prediction_threshold':EVAL_THRESHOLD,'epoch':200,
        'checkpoint':str(ckpt),'checkpoint_sha256':checkpoint_hash,
        'means_by_patient':{'lesion_f1':float(avg.lesion_f1),'full_dice':float(avg.full_dice)},
        'total_gt_lesions':gt,'total_matched_lesions':tp,'total_false_positive_lesions':fp,
        'total_missed_lesions':gt-tp,'post_test_exploratory':True,
        'historical_exposure_note':'TEST case PRIVATE_CASE_014 appeared in an earlier tuning validation set',
        'completed_utc':datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(target/'strict_summary.json',summary)
    atomic_json(target/'completed_and_locked.json',{
        'cases':expected,'checkpoint_sha256':checkpoint_hash,'threshold':EVAL_THRESHOLD,
        'completed_utc':summary['completed_utc']})
    print(f'\n{split.upper()} finished | mean F1={avg.lesion_f1:.4f} | Dice={avg.full_dice:.4f} | TP={tp}, FP={fp}, FN={gt-tp}')
    print('Metrics and NIfTI:',target)
    if SAVE_MRI_SLICES:print('MRI slice ZIPs:',image_target/'mri_slice_archives')
    return per_case

# Single entry point — no hidden execution stages.
if MODE == 'review':
    review_saved_version1()
elif MODE == 'val':
    RESULTS = evaluate_full_split('val')
elif MODE == 'test':
    RESULTS = evaluate_full_split('test')
elif MODE == 'train':
    # Independent reproduction; existing epoch-200 model and evidence stay untouched.
    RESULTS = run_full_training()
    print('Training run:',RESULTS.get('directory') if isinstance(RESULTS,dict) else RESULTS)
