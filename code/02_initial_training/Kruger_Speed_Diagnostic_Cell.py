# Paste this entire file into ONE new cell at the bottom of the optimized notebook.
# Run after the completed test, in the SAME Colab runtime.
# No training, optimizer updates, checkpoint writes, preprocessing, or TEST-image reads.

def diagnose_cached_patch_speed():
    import json
    import os
    import random
    import time
    from pathlib import Path
    import numpy as np
    import pandas as pd

    if not isinstance(globals().get("RESULT"), dict) or "directory" not in RESULT:
        raise RuntimeError("Run this in the same runtime as your completed optimized-notebook test.")

    run = Path(RESULT["directory"])
    manifest = pd.read_csv(run / "fixed_manifest.csv", dtype={"case_id": str, "subject_id": str})
    contract = json.loads((run / "run_contract.json").read_text())
    keys = dict(contract["case_fingerprints"])
    records = []
    for _, row in manifest.loc[manifest.split.eq("train")].head(8).iterrows():
        key = keys[str(row.case_id)]
        folder = Path(LOCAL_CACHE_ROOT) / key
        if not valid_cache_folder(folder, key):
            raise RuntimeError("Local cache is unavailable. This diagnostic requires the same runtime; it will not rebuild MRI data.")
        records.append({"case_id": str(row.case_id), "folder": str(folder)})
    if not records:
        raise RuntimeError("No TRAIN cases found in the saved manifest.")

    python_state, numpy_state = random.getstate(), np.random.get_state()
    dataset = CachedLongitudinalDataset(records, CFG)
    rows = []
    try:
        for index, record in enumerate(records):
            started = time.perf_counter()
            sample = dataset[(index, 1, 0)]  # Reproduce the sample seed from training epoch 2.
            rows.append({"case_id": record["case_id"],
                         "crop_and_open_seconds": float(sample["crop_seconds"]),
                         "augmentation_seconds": float(sample["augment_seconds"]),
                         "total_cpu_seconds": time.perf_counter() - started})
            del sample
        started = time.perf_counter()
        field = random_bias_field((CFG.patch_size,) * 3,
                                  CFG.open_bias_field_strength, CFG.open_bias_field_sigma_vox)
        bias_seconds = time.perf_counter() - started
        del field
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        del dataset

    table = pd.DataFrame(rows)
    print("CPU preparation diagnostic only: no model was trained or changed.")
    print("Configured workers:", CFG.num_workers, "| logical CPUs:", os.cpu_count())
    quota_file = Path("/sys/fs/cgroup/cpu.max")
    if quota_file.is_file():
        quota, period = quota_file.read_text().split()[:2]
        if quota != "max":
            print("CPU quota (equivalent cores):", round(int(quota) / int(period), 2))
    display(table.round(3))
    print("Mean seconds per patch:", table.select_dtypes(include="number").mean().round(3).to_dict())
    print("One isolated original bias field:", round(bias_seconds, 3), "seconds")
    print("These are serial CPU measurements; they exclude worker communication, GPU work, and checkpoints.")
    return table


SPEED_DIAGNOSTIC = diagnose_cached_patch_speed()
