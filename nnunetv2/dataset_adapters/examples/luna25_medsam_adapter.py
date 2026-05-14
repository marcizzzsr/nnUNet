"""
Luna25MedSAMAdapter — Custom adapter for the LUNA25 / MedSAMv2 dataset layout.

Expected layout::

    nnUNet_raw/Dataset025_LUNA25/
    ├── dataset.json
    ├── training-cases.csv      # one column: case_id (filename stem, no extension)
    ├── luna25_images/          # images in .mha
    │   ├── case_001.mha
    │   ├── case_002.mha
    │   └── ...
    └── MedSAMv2_masks/         # labels in .nii.gz
        ├── case_001.nii.gz
        ├── case_002.nii.gz
        └── ...

Images and labels are coupled through identical filename stems.
``training-cases.csv`` lists the valid training cases (one ``case_id`` per row,
header row expected). Cases not listed in the CSV are silently discarded.
``numTraining`` is derived automatically from the number of data rows in the CSV.

``dataset.json`` contains standard nnUNet fields plus the adapter trigger::

    {
        "dataset_adapter": "Luna25MedSAMAdapter",
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "nodule": 1},
        "file_ending": ".mha"
    }

Adapter-specific conventions (hardcoded in this class):

- Images live in ``luna25_images/`` with extension ``.mha``.
- Labels live in ``MedSAMv2_masks/`` with extension ``.nii.gz``.
- Cases are matched by identical filename stems.
- Training case list is read from ``training-cases.csv`` in the dataset root.
"""

import csv
from pathlib import Path
from typing import Any, Dict, List, Set

from nnunetv2.dataset_adapters.base_adapter import DatasetAdapter

# Hardcoded adapter-specific settings
_IMAGES_FOLDER = "luna25_images"
_LABELS_FOLDER = "MedSAMv2_masks_binary"
_IMAGE_FILE_ENDING = ".mha"
_LABEL_FILE_ENDING = ".nii.gz"
_TRAINING_CSV = "training-cases.csv"


class Luna25MedSAMAdapter(DatasetAdapter):
    """
    Adapter for datasets where images (``*.mha``) and labels (``*.nii.gz``)
    live in separate flat folders and are coupled by identical filename stems.
    Only cases listed in ``training-cases.csv`` are returned by :meth:`get_cases`.
    """

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _images_dir(self) -> Path:
        return Path(self.dataset_folder) / _IMAGES_FOLDER

    def _labels_dir(self) -> Path:
        return Path(self.dataset_folder) / _LABELS_FOLDER

    def _csv_path(self) -> Path:
        return Path(self.dataset_folder) / _TRAINING_CSV

    def _load_training_case_ids(self) -> Set[str]:
        """
        Parse ``training-cases.csv`` and return the set of valid case IDs.

        The CSV is expected to have a single column (any header name is
        accepted — the first column is always used).  One case ID per row.
        Empty lines and the header row are skipped automatically.
        """
        csv_path = self._csv_path()
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Training case list not found: {csv_path}\nExpected a CSV with one column listing valid case IDs."
            )

        case_ids: Set[str] = set()
        with csv_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # skip header row
            for row in reader:
                if row and row[0].strip():
                    case_ids.add(row[0].strip())
        return case_ids

    # ------------------------------------------------------------------
    # DatasetAdapter interface
    # ------------------------------------------------------------------

    def get_dataset_json(self) -> dict:
        metadata = dict(self.overrides)
        # Always recompute numTraining from the CSV so it stays in sync.
        metadata["numTraining"] = len(self._load_training_case_ids())
        return metadata

    def get_cases(self) -> Dict[str, Dict[str, Any]]:
        training_ids = self._load_training_case_ids()
        labels_dir = self._labels_dir()

        cases: Dict[str, Dict[str, Any]] = {}
        for img_path in sorted(self._images_dir().glob(f"*{_IMAGE_FILE_ENDING}")):
            # Strip the image extension to obtain the shared filename stem.
            stem = img_path.name
            if stem.endswith(_IMAGE_FILE_ENDING):
                stem = stem[: -len(_IMAGE_FILE_ENDING)]

            # Discard cases not present in the training CSV
            if stem not in training_ids:
                continue

            label_path = labels_dir / f"{stem}{_LABEL_FILE_ENDING}"
            cases[stem] = {
                "images": [str(img_path)],
                "label": str(label_path),
            }
        return cases

    def verify_integrity(self) -> List[str]:
        warnings: List[str] = []

        images_dir = self._images_dir()
        labels_dir = self._labels_dir()
        csv_path = self._csv_path()

        if not csv_path.is_file():
            warnings.append(f"Training CSV not found: {csv_path}")
        if not images_dir.is_dir():
            warnings.append(f"Images folder not found: {images_dir}")
        if not labels_dir.is_dir():
            warnings.append(f"Labels folder not found: {labels_dir}")

        if warnings:
            return warnings

        training_ids = self._load_training_case_ids()

        # Warn about CSV entries that have no corresponding image on disk
        found_stems = {p.name[: -len(_IMAGE_FILE_ENDING)] for p in images_dir.glob(f"*{_IMAGE_FILE_ENDING}")}
        for case_id in sorted(training_ids - found_stems):
            warnings.append(f"[{case_id}] Listed in CSV but image not found on disk")

        # Check that every accepted case has both image and label
        for case_id, paths in self.get_cases().items():
            img = Path(paths["images"][0])
            seg = Path(paths["label"])
            if not img.exists():
                warnings.append(f"[{case_id}] Missing image: {img}")
            if not seg.exists():
                warnings.append(f"[{case_id}] Missing label: {seg}")

        return warnings
