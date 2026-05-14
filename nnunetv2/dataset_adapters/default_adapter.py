import os
import re
from multiprocessing import Pool
from typing import Any, Dict, List

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import load_json, join, subfiles

from nnunetv2.dataset_adapters.base_adapter import DatasetAdapter


class DefaultDatasetAdapter(DatasetAdapter):
    """
    Adapter that reproduces the original nnUNet dataset discovery logic.

    Supports two modes (same as the legacy code):

    1. **``"dataset"`` key in dataset.json** — explicit per-case paths.
    2. **Folder convention** — ``imagesTr/`` + ``labelsTr/`` with ``_XXXX``
       channel suffixes.

    This adapter is used automatically when ``"dataset_adapter"`` is **not**
    specified in ``dataset.json``.
    """

    def __init__(self, dataset_folder: str, overrides: dict):
        super().__init__(dataset_folder, overrides)
        # In default mode, overrides IS the full dataset.json content
        self._dataset_json = dict(overrides)

    # ------------------------------------------------------------------
    # DatasetAdapter interface
    # ------------------------------------------------------------------

    def get_dataset_json(self) -> dict:
        return self._dataset_json

    def get_cases(self) -> Dict[str, Dict[str, Any]]:
        dataset_json = self._dataset_json

        if "dataset" in dataset_json:
            dataset = dict(dataset_json["dataset"])
            for k in dataset:
                expanded_label = os.path.expandvars(dataset[k]["label"])
                dataset[k]["label"] = (
                    os.path.abspath(join(self.dataset_folder, expanded_label))
                    if not os.path.isabs(expanded_label)
                    else expanded_label
                )
                dataset[k]["images"] = [
                    os.path.abspath(join(self.dataset_folder, os.path.expandvars(i)))
                    if not os.path.isabs(os.path.expandvars(i))
                    else os.path.expandvars(i)
                    for i in dataset[k]["images"]
                ]
        else:
            identifiers = _get_identifiers_from_splitted_dataset_folder(
                join(self.dataset_folder, "imagesTr"), dataset_json["file_ending"]
            )
            images = _create_lists_from_splitted_dataset_folder(
                join(self.dataset_folder, "imagesTr"), dataset_json["file_ending"], identifiers
            )
            segs = [join(self.dataset_folder, "labelsTr", i + dataset_json["file_ending"]) for i in identifiers]
            dataset = {i: {"images": im, "label": se} for i, im, se in zip(identifiers, images, segs)}
        return dataset


# ------------------------------------------------------------------
# Internal helpers (moved from nnunetv2/utilities/utils.py)
# ------------------------------------------------------------------


def _get_identifiers_from_splitted_dataset_folder(folder: str, file_ending: str):
    files = subfiles(folder, suffix=file_ending, join=False)
    crop = len(file_ending) + 5  # 5 = len("_XXXX")
    files = [i[:-crop] for i in files]
    return np.unique(files)


def _create_paths_fn(folder, files, file_ending, f):
    p = re.compile(re.escape(f) + r"_\d\d\d\d" + re.escape(file_ending))
    return [join(folder, i) for i in files if p.fullmatch(i)]


def _create_lists_from_splitted_dataset_folder(
    folder: str,
    file_ending: str,
    identifiers: List[str] = None,
    num_processes: int = 12,
) -> List[List[str]]:
    if identifiers is None:
        identifiers = _get_identifiers_from_splitted_dataset_folder(folder, file_ending)
    files = subfiles(folder, suffix=file_ending, join=False, sort=True)
    params_list = [(folder, files, file_ending, f) for f in identifiers]
    with Pool(processes=num_processes) as pool:
        list_of_lists = pool.starmap(_create_paths_fn, params_list)
    return list_of_lists
