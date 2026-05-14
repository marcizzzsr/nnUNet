"""
FlatFolderAdapter — Example custom adapter for datasets stored as one
subfolder per patient, each containing ``image.nii.gz`` and ``label.nii.gz``.

Expected layout::

    nnUNet_raw/Dataset099_MyData/
    ├── dataset.json
    ├── patient_001/
    │   ├── image.nii.gz
    │   └── label.nii.gz
    ├── patient_002/
    │   ├── image.nii.gz
    │   └── label.nii.gz
    └── ...

``dataset.json`` contains standard nnUNet fields plus the adapter trigger::

    {
        "dataset_adapter": "FlatFolderAdapter",
        "channel_names": {"0": "image"},
        "labels": {"background": 0, "foreground": 1},
        "numTraining": 100,
        "file_ending": ".nii.gz"
    }

Adapter-specific conventions (hardcoded in this class):

- Each patient subfolder contains ``image<file_ending>`` and ``label<file_ending>``.
- Case identifiers are derived from subfolder names.
"""

from pathlib import Path
from typing import Any, Dict, List

from nnunetv2.dataset_adapters.base_adapter import DatasetAdapter

# Hardcoded adapter-specific settings
_IMAGE_STEM = "image"
_LABEL_STEM = "label"


class FlatFolderAdapter(DatasetAdapter):
    """
    Discovers cases from patient subfolders without ``_0000`` channel suffixes.
    """

    def get_dataset_json(self) -> dict:
        return dict(self.overrides)

    def get_cases(self) -> Dict[str, Dict[str, Any]]:
        file_ending = self.overrides["file_ending"]

        cases = {}
        for case_dir in self._discover_case_dirs():
            case_id = case_dir.name
            img = str(case_dir / f"{_IMAGE_STEM}{file_ending}")
            seg = str(case_dir / f"{_LABEL_STEM}{file_ending}")
            cases[case_id] = {"images": [img], "label": seg}
        return cases

    def verify_integrity(self) -> List[str]:
        warnings = []
        file_ending = self.overrides["file_ending"]

        for case_dir in self._discover_case_dirs():
            img = case_dir / f"{_IMAGE_STEM}{file_ending}"
            seg = case_dir / f"{_LABEL_STEM}{file_ending}"
            if not img.exists():
                warnings.append(f"Missing image: {img}")
            if not seg.exists():
                warnings.append(f"Missing label: {seg}")
        return warnings

    def _discover_case_dirs(self) -> List[Path]:
        root = Path(self.dataset_folder)
        return sorted(
            d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "__pycache__"
        )
