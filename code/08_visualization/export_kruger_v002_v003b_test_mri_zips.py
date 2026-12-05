# =======================================================================
# Kruger v002 + v003b — read-only TEST MRI patient archive exporter
# Each case.zip contains ALL GT-or-prediction axial slice PNGs and index CSV.
# NO training. NO inference. NO thresholding or evaluation changes.
# Paste entire file into a NEW Colab cell AFTER a completed TEST run,
# or run in a fresh Colab session. Colab CPU runtime is sufficient.
# =======================================================================

from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
from io import StringIO
import csv
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

try:
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', '-q', 'install', 'nibabel'])
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # For non-Colab environments with an already-mounted Drive.

# ===================== USER CONTROLS =====================
VIP_ROOT = Path('/content/drive/MyDrive/Wassim_Shams_VIP_MS_New_Lesion_Detection')
ORIGINAL_RUN = Path('/content/drive/MyDrive/Kruger_MS_Project_Wassim/fixed_best_training_100_cases/full_train_20261027_163449_2e7a62')
MANIFEST_CSV = ORIGINAL_RUN / 'fixed_manifest.csv'
EVAL_BASE = VIP_ROOT / '05_Evaluation_Results'
TRAIN_BASE = VIP_ROOT / '04_Experiments'
PERSISTENT_CACHE = Path('/content/drive/MyDrive/Kruger_MS_Project/preprocessed_cache_v1')
LOCAL_CACHE = Path('/content/kruger_cache')

# v002 main 25% model; v003b actual 70% model (folder retained its old 25pct label).
TARGET_RUNS = {
    'v002_25pct': (
        'model_v002_lesion_aware_25pct',
        'full_train_20261111_105059_302084',
    ),
    'v003b_70pct': (
        'model_v003_multiscale_residual_decoder_25pct',
        'full_train_20261126_200242_74977a',
    ),
}

# To also export v002's grid-search 70% run, add its EXACT run folder here:
# TARGET_RUNS['v002_70pct'] = ('model_v002_lesion_aware_70pct', 'full_train_...')

WRITE_PATIENT_ZIPS = True
OVERWRITE_VALID_ZIPS = False
WRITE_COMBINED_ZIP = False  # Optional; may duplicate substantial Drive storage.

# Exact original v002/v003 MRI preprocessing fingerprint shared by their caches.
ORIGINAL_PREPROCESS_SHA256 = '6df6b16a749e02423077765e344ee11d46d18ae331af821f0a40e99a5436d09e'


def file_sha256(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(chunk), b''):
            h.update(data)
    return h.hexdigest()


def load_test_manifest():
    if not MANIFEST_CSV.is_file():
        raise FileNotFoundError(f'Original fixed manifest missing: {MANIFEST_CSV}')
    df = pd.read_csv(MANIFEST_CSV, dtype={'case_id': str, 'subject_id': str})
    expected = {'case_id', 'subject_id', 'split', 'baseline_flair', 'followup_flair', 'lesion_mask'}
    if expected - set(df.columns):
        raise ValueError('Manifest missing columns: ' + str(sorted(expected - set(df.columns))))
    if df['case_id'].duplicated().any() or (df.groupby('subject_id')['split'].nunique() > 1).any():
        raise RuntimeError('Fixed patient split has leakage or duplicate cases.')
    counts = df['split'].value_counts().to_dict()
    if counts != {'train': 50, 'val': 10, 'test': 40}:
        raise RuntimeError(f'Original split unexpectedly changed: {counts}')
    test_df = df.loc[df['split'] == 'test'].copy()
    if test_df['subject_id'].nunique() != 40:
        raise RuntimeError('TEST split is not 40 distinct patients.')
    return test_df.sort_values('case_id').reset_index(drop=True)


def discover_completed_test_folders(model_folder, run_id):
    root = EVAL_BASE / model_folder / run_id
    if not root.exists():
        return []
    return sorted(p for p in root.glob('test_*_epoch200') if p.is_dir())


def validate_test_evidence(test_dir, model_folder, run_id, case_ids):
    summary_path = test_dir / 'strict_summary.json'
    lock_path = test_dir / 'completed_and_locked.json'
    metrics_path = test_dir / 'per_case_strict_metrics.csv'
    if not (summary_path.is_file() and lock_path.is_file() and metrics_path.is_file()):
        raise RuntimeError('TEST result lacks strict summary, lock, or per-case metrics.')
    summary = json.loads(summary_path.read_text())
    lock = json.loads(lock_path.read_text())
    if summary.get('split') != 'test' or int(summary.get('cases', -1)) != 40:
        raise RuntimeError('Not a completed 40-case TEST evaluation.')
    threshold = float(summary['threshold'])
    shash = str(summary['checkpoint_sha256'])
    if lock.get('checkpoint_sha256') != shash or abs(float(lock.get('threshold', -1)) - threshold) > 1e-12:
        raise RuntimeError('Completed TEST lock does not match its summary.')
    metrics = pd.read_csv(metrics_path, dtype={'case_id': str, 'subject_id': str})
    if len(metrics) != 40 or set(metrics['case_id']) != set(case_ids):
        raise RuntimeError('TEST metrics do not contain the original exact 40 patients.')
    checkpoint = TRAIN_BASE / model_folder / run_id / 'final_model.pt'
    if not checkpoint.is_file():
        raise RuntimeError(f'Completed model checkpoint missing: {checkpoint}')
    if file_sha256(checkpoint) != shash:
        raise RuntimeError('TEST result does NOT match the current final_model.pt checkpoint.')
    missing = []
    for cid in case_ids:
        d = test_dir / 'prediction_volumes' / cid
        for fname in ('probability_1mm.nii.gz', 'prediction_1mm.nii.gz'):
            if not (d / fname).is_file():
                missing.append(str(d / fname))
        casefile = test_dir / 'cases' / cid / 'case_result.json'
        if casefile.is_file():
            record = json.loads(casefile.read_text())
            if (record.get('checkpoint_sha256') != shash or
                    abs(float(record.get('threshold', -1)) - threshold) > 1e-12):
                raise RuntimeError(f'Case record checkpoint/threshold mismatch: {cid}')
    if missing:
        raise RuntimeError(f'Missing {len(missing)} saved TEST NIfTIs. First missing: {missing[0]}')
    return summary


def try_original_cache(row):
    """Use the existing verified MRI arrays if original input file timestamps still match."""
    sources = []
    for field in ('baseline_flair', 'followup_flair', 'lesion_mask'):
        path = Path(str(row[field]))
        stat = path.stat()
        sources.append({'path': str(path.resolve()), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    sig = {
        'sources': sources,
        'spacing_mm': 1.0,
        'nonzero_only': False,
        'preprocessing_sha256': ORIGINAL_PREPROCESS_SHA256,
        'cache_format': 2,
    }
    key = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
    for root in (LOCAL_CACHE, PERSISTENT_CACHE):
        folder = root / key
        try:
            meta = json.loads((folder / 'metadata.json').read_text())
            if meta['key'] != key or set(meta['arrays']) != {'baseline', 'followup', 'mask'}:
                continue
            item = {}
            for name in ('baseline', 'followup', 'mask'):
                arr = np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                if list(arr.shape) != meta['arrays'][name]['shape'] or str(arr.dtype) != meta['arrays'][name]['dtype']:
                    raise ValueError('Stale/incomplete MRI array')
                item[name] = arr
            item['affine'] = np.asarray(meta['affine'], dtype=np.float64)
            return item, 'existing cache'
        except (OSError, FileNotFoundError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return None, None


def standardize_original(x):
    x = x.astype(np.float32, copy=False)
    finite = np.isfinite(x)
    if not finite.any():
        raise ValueError('No finite voxels in source MRI')
    mu = float(x[finite].mean())
    sd = float(x[finite].std())
    x = (x - mu) / (sd if sd >= 1e-8 else 1.0)
    x[~finite] = 0.0
    return x.astype(np.float32)


def get_original_preprocessed_case(row):
    item, source = try_original_cache(row)
    if item is not None:
        return item, source
    # EXACT equivalent of the v003b notebook's original v002 preprocessing.
    bl_img = nib.as_closest_canonical(nib.load(str(row['baseline_flair'])))
    fu_img = nib.as_closest_canonical(nib.load(str(row['followup_flair'])))
    m_img = nib.as_closest_canonical(nib.load(str(row['lesion_mask'])))
    fu_1mm = resample_to_output(fu_img, voxel_sizes=(1., 1., 1.), order=1)
    target = (fu_1mm.shape, fu_1mm.affine)
    bl_1mm = resample_from_to(bl_img, target, order=1)
    m_1mm = resample_from_to(m_img, target, order=0)
    item = {
        'baseline': standardize_original(np.asarray(bl_1mm.dataobj)),
        'followup': standardize_original(np.asarray(fu_1mm.dataobj)),
        'mask': (np.asarray(m_1mm.dataobj) > 0.5).astype(np.uint8),
        'affine': fu_1mm.affine.copy(),
    }
    return item, 'reprocessed source MRI (read-only)'


def save_one_five_column_slice(base, follow, gt, pred, case_id, z, destination, split='test'):
    """Same figure design, orientation, colors and meaning as v003b notebook."""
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
    difference[predicted & raw_gt] = (1, 1, 0, 0.9)
    difference[predicted & ~raw_gt] = (1, 0, 0, 0.85)
    difference[raw_gt & ~predicted] = (0, 1, 1, 0.9)
    axes[4].imshow(difference, origin='lower')
    for ax, name in zip(axes, ('Baseline FLAIR', 'Follow-up FLAIR',
                               'GT (green)', 'Prediction (red)', 'Overlap / FP / Missed')):
        ax.set_title(name, fontsize=9)
    fig.suptitle(f'{split.upper()} | Case {case_id} | Axial slice z={z} | '
                 f'GT voxels={int(raw_gt.sum())} | Prediction voxels={int(predicted.sum())}', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(destination, dpi=115, bbox_inches='tight')
    plt.close(fig)


INDEX_FIELDS = ('split', 'case_id', 'subject_id', 'axial_z', 'gt_voxels', 'pred_voxels', 'file')


def zip_is_complete(path, cid):
    if not path.is_file():
        return False
    try:
        with ZipFile(path) as bundle:
            if bundle.testzip() is not None:
                return False
            names = bundle.namelist()
            if 'mri_slice_index.csv' not in names or len(names) != len(set(names)):
                return False
            rows = list(csv.DictReader(StringIO(bundle.read('mri_slice_index.csv').decode('utf-8'))))
            if any(str(r['case_id']) != cid for r in rows):
                return False
            pngs = [n for n in names if n.lower().endswith('.png')]
            return sorted(pngs) == sorted(r['file'] for r in rows)
    except (OSError, ValueError, KeyError):
        return False


def export_one_case(row, test_dir, zip_dir):
    cid = str(row['case_id'])
    dest = zip_dir / f'{cid}.zip'
    if not OVERWRITE_VALID_ZIPS and zip_is_complete(dest, cid):
        return 'reused', None
    prediction_path = test_dir / 'prediction_volumes' / cid / 'prediction_1mm.nii.gz'
    item, source = get_original_preprocessed_case(row)
    nii = nib.load(str(prediction_path))
    gt = np.asarray(item['mask']) > 0.5
    if nii.shape != gt.shape or not np.allclose(nii.affine, item['affine'], atol=1e-3):
        raise RuntimeError(f'Prediction/FLAIR grid mismatch for {cid} — no images exported.')
    pred = np.asarray(nii.dataobj) > 0.5  # saved final binary mask; no threshold change
    all_z = np.flatnonzero(np.any(gt | pred, axis=(0, 1)))
    # Create locally, then atomically publish a complete archive to Drive.
    with tempfile.TemporaryDirectory(prefix=f'kruger_{cid}_', dir='/content' if Path('/content').exists() else None) as td:
        scratch = Path(td)
        local_zip = scratch / f'{cid}.zip'
        rows = []
        with ZipFile(local_zip, 'w', compression=ZIP_STORED) as bundle:
            for z in all_z:
                z = int(z)
                png_name = f'axial_z{z:03d}.png'
                png_path = scratch / png_name
                save_one_five_column_slice(item['baseline'], item['followup'], gt, pred,
                                           cid, z, png_path, 'test')
                bundle.write(png_path, png_name)
                png_path.unlink()
                rows.append({
                    'split': 'test', 'case_id': cid, 'subject_id': str(row['subject_id']),
                    'axial_z': z, 'gt_voxels': int(gt[:, :, z].sum()),
                    'pred_voxels': int(pred[:, :, z].sum()), 'file': png_name,
                })
            csv_path = scratch / 'mri_slice_index.csv'
            with csv_path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            bundle.write(csv_path, csv_path.name)
        zip_dir.mkdir(parents=True, exist_ok=True)
        temp_dest = zip_dir / f'.{cid}.{uuid.uuid4().hex}.partial'
        try:
            shutil.copyfile(local_zip, temp_dest)
            os.replace(temp_dest, dest)
        finally:
            temp_dest.unlink(missing_ok=True)
    if not zip_is_complete(dest, cid):
        raise RuntimeError(f'Archive failed verification: {dest}')
    n = len(all_z)
    del nii, gt, pred, item
    gc.collect()
    return source, n


def make_master_zip(archive_dir, expected_case_ids):
    name = archive_dir / 'all_40_patients.zip'
    temp_dest = archive_dir / ('.all_40_patients.' + uuid.uuid4().hex + '.partial')
    try:
        with ZipFile(temp_dest, 'w', compression=ZIP_STORED) as bundle:
            for cid in expected_case_ids:
                bundle.write(archive_dir / f'{cid}.zip', f'{cid}.zip')
        os.replace(temp_dest, name)
    finally:
        temp_dest.unlink(missing_ok=True)
    return name


def main():
    test_df = load_test_manifest()
    ids = [str(c) for c in test_df['case_id']]
    print('Fixed manifest: exactly 40 TEST patients. Original MRI/preprocessing unchanged.')
    print('Read-only archive export: NO training, NO inference, NO metric re-evaluation.\n')
    reports = {}
    for label, (model, run) in TARGET_RUNS.items():
        print('\n' + '=' * 66 + '\n' + label)
        candidates = discover_completed_test_folders(model, run)
        if not candidates:
            print('NO saved TEST evaluation folder found for this run.')
            print('Only training/validation may have been completed. The exporter cannot invent predictions.')
            reports[label] = 'NO_TEST_FOLDER'
            continue
        for test_dir in candidates:
            print('Found:', test_dir)
            try:
                summary = validate_test_evidence(test_dir, model, run, ids)
            except Exception as exc:
                print('NOT EXPORTABLE:', type(exc).__name__, str(exc))
                reports[f'{label}/{test_dir.name}'] = str(exc)
                continue
            zip_dir = test_dir / 'mri_slice_archives'
            completed_before = sum(zip_is_complete(zip_dir / f'{cid}.zip', cid) for cid in ids)
            representative = len(list((test_dir / 'review_images').glob('*.png')))
            print(f"Threshold {summary['threshold']} | 3D prediction volumes: 40/40 | "
                  f'representative PNGs: {representative}/40 | all-slice ZIPs: {completed_before}/40')
            if not WRITE_PATIENT_ZIPS:
                reports[f'{label}/{test_dir.name}'] = f'AUDIT {completed_before}/40 ZIPs'
                continue
            for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc=f'{label} {test_dir.name}'):
                status, n = export_one_case(row, test_dir, zip_dir)
                if n is not None:
                    print(f'  {row["case_id"]}: {n} important axial slices -> patient ZIP ({status})')
            completed_after = sum(zip_is_complete(zip_dir / f'{cid}.zip', cid) for cid in ids)
            print(f'FINAL: {completed_after}/40 verified patient ZIPs at {zip_dir}')
            if completed_after != 40:
                raise RuntimeError('Patient ZIP export is incomplete; rerun to resume.')
            if WRITE_COMBINED_ZIP:
                master = make_master_zip(zip_dir, ids)
                print('Combined ZIP of 40 patient ZIPs:', master)
            reports[f'{label}/{test_dir.name}'] = f'{completed_after}/40 ZIPs: {zip_dir}'
    print('\n\n=== FINAL SUMMARY ===')
    for k, value in reports.items():
        print(k, '=>', value)
    return reports


if __name__ == '__main__':
    EXPORT_REPORT = main()
