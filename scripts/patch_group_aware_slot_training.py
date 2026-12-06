#!/usr/bin/env python3
"""Patch ParkSense slot-classifier training to respect the dataset's group-based split."""
from pathlib import Path
from datetime import datetime
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "backend/parksense/training/service.py"

REPLACEMENT = r'''def train_slot_classifier_from_dataset(db, dataset_id:int, output_dir:Path|None=None, seed=7):
    """Train from uploaded occupancy crops without leaking camera/day groups across splits.

    The ParkSense dataset split endpoint assigns whole directory groups to train/val/test.
    This function respects those assignments. If no split exists, it makes a deterministic
    GroupShuffleSplit using DatasetImage.group_key. It never randomly splits individual
    crops from the same source group across train and test.
    """
    from collections import Counter
    from ..db.models import DatasetImage, Annotation
    from sqlalchemy import select
    from sklearn.model_selection import GroupShuffleSplit

    rows = list(db.scalars(select(DatasetImage).where(DatasetImage.dataset_id == dataset_id)))
    if len(rows) < 8:
        raise RuntimeError(f'Dataset training needs at least 8 imported parking-space crops; found {len(rows)}.')

    has_preassigned = any(r.split in {'train', 'val', 'test'} for r in rows)
    if has_preassigned:
        train_rows = [r for r in rows if r.split == 'train']
        test_rows = [r for r in rows if r.split == 'test']
        if not test_rows:
            test_rows = [r for r in rows if r.split == 'val']
        split_method = 'ParkSense grouped train/test split' if any(r.split == 'test' for r in rows) else 'ParkSense grouped train/validation split'
    else:
        groups = [r.group_key or r.public_id for r in rows]
        unique_groups = set(groups)
        if len(unique_groups) < 2:
            raise RuntimeError('At least two independent camera/day groups are required for leakage-safe evaluation.')
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        train_idx, test_idx = next(splitter.split(rows, groups=groups))
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]
        split_method = 'GroupShuffleSplit by camera/weather/day path'

    if not train_rows or not test_rows:
        raise RuntimeError('Dataset split is missing train or test groups. Run the dataset Split action first.')
    train_groups = {r.group_key or r.public_id for r in train_rows}
    test_groups = {r.group_key or r.public_id for r in test_rows}
    overlap = train_groups & test_groups
    if overlap:
        raise RuntimeError(f'Data leakage detected: {len(overlap)} group(s) exist in both train and test.')

    def collect(selected_rows):
        features, labels = [], []
        for row in selected_rows:
            path = data_root() / 'datasets' / row.storage_name
            image = cv2.imread(str(path))
            if image is None:
                continue
            anns = list(db.scalars(select(Annotation).where(Annotation.image_row_id == row.id)))
            for ann in anns:
                if ann.class_name not in {'occupied_space', 'vacant_space', 'occupied', 'free'}:
                    continue
                x0, y0, w, h = json.loads(ann.bbox_json)
                x1 = max(0, int(x0)); y1 = max(0, int(y0))
                x2 = min(image.shape[1], int(x0 + w)); y2 = min(image.shape[0], int(y0 + h))
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                features.append(_features(crop))
                labels.append('occupied' if ann.class_name in {'occupied_space', 'occupied'} else 'free')
        return features, labels

    Xtr_list, ytr = collect(train_rows)
    Xte_list, yte = collect(test_rows)
    if len(Xtr_list) < 8 or len(set(ytr)) < 2:
        raise RuntimeError('Training groups must contain at least 8 crops and both vacant_space and occupied_space classes.')
    if len(Xte_list) < 2 or len(set(yte)) < 2:
        raise RuntimeError('Held-out groups must contain both occupancy classes; add more camera/day groups or adjust the grouped split.')

    Xtr = np.vstack(Xtr_list)
    Xte = np.vstack(Xte_list)
    ytr = np.asarray(ytr)
    yte = np.asarray(yte)

    clf = RandomForestClassifier(
        n_estimators=180, max_depth=14, class_weight='balanced',
        random_state=seed, n_jobs=1
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(
        yte, pred, average='binary', pos_label='occupied', zero_division=0
    )
    outdir = output_dir or (data_root() / 'models')
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f'slot_classifier_dataset_{dataset_id}.joblib'
    joblib.dump({
        'model': clf,
        'classes': list(clf.classes_),
        'feature_version': 'hsv-hog-v1',
        'data_origin': 'uploaded_dataset',
        'dataset_id': dataset_id,
        'split_method': split_method,
    }, out)
    return {
        'model_path': str(out),
        'metrics': {
            'accuracy': float(accuracy_score(yte, pred)),
            'precision_occupied': float(p),
            'recall_occupied': float(r),
            'f1_occupied': float(f),
            'confusion_matrix': confusion_matrix(yte, pred, labels=['free', 'occupied']).tolist(),
            'train_samples': int(len(ytr)),
            'test_samples': int(len(yte)),
            'train_groups': int(len(train_groups)),
            'test_groups': int(len(test_groups)),
            'split_method': split_method,
            'train_class_counts': dict(Counter(ytr.tolist())),
            'test_class_counts': dict(Counter(yte.tolist())),
        },
        'data_origin': 'uploaded_dataset',
        'disclaimer': 'Slot crop classifier evaluated on held-out camera/day groups. This is parking-space occupancy classification, not a vehicle detector; generalization to a new facility must be validated with local footage.',
    }
'''


def main():
    if not TARGET.is_file():
        raise SystemExit(f'Cannot find expected ParkSense training service: {TARGET}')
    source = TARGET.read_text(encoding='utf-8')
    start = source.find('def train_slot_classifier_from_dataset(')
    end = source.find('\ndef train_yolo_detector(', start)
    if start < 0 or end < 0:
        raise SystemExit('Expected function markers were not found; no file was changed.')
    old = source[start:end].rstrip() + '\n'
    if 'GroupShuffleSplit by camera/weather/day path' in source:
        print('Group-aware slot training is already installed; no change needed.')
        return
    backup = TARGET.with_name(f'service.py.backup-{datetime.now().strftime("%Y%m%d-%H%M%S")}')
    shutil.copy2(TARGET, backup)
    updated = source[:start] + REPLACEMENT.rstrip() + '\n\n' + source[end+1:]
    TARGET.write_text(updated, encoding='utf-8')
    compile(updated, str(TARGET), 'exec')
    print(f'Patched group-aware slot training: {TARGET}')
    print(f'Backup: {backup}')

if __name__ == '__main__':
    main()
