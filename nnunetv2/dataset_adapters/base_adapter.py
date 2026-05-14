from abc import ABC, abstractmethod
from typing import Any, Dict, List


class DatasetAdapter(ABC):
    """
    Abstract base class for dataset adapters.

    A DatasetAdapter decouples nnUNet's preprocessing pipeline from the rigid
    default folder conventions (imagesTr/, labelsTr/, _0000 channel suffixes).
    Subclass this to teach nnUNet how to discover cases and read metadata from
    any custom directory layout.

    The adapter is triggered by setting ``"dataset_adapter": "ClassName"`` in
    ``dataset.json``.  The remaining keys in ``dataset.json`` must be the
    standard nnUNet fields (``channel_names``, ``labels``, ``numTraining``,
    ``file_ending``).  These are passed to the adapter via *overrides*.
    Any dataset-specific configuration (folder names, non-standard file
    endings, etc.) should be hardcoded in the adapter subclass.
    """

    def __init__(self, dataset_folder: str, overrides: dict):
        """
        Parameters
        ----------
        dataset_folder : str
            Absolute path to the DatasetXXX_Name folder in nnUNet_raw.
        overrides : dict
            Standard nnUNet fields from the on-disk dataset.json (everything
            except ``"dataset_adapter"`` itself).  Must contain
            ``channel_names``, ``labels``, ``numTraining``, ``file_ending``.
        """
        self.dataset_folder = dataset_folder
        self.overrides = overrides

    @abstractmethod
    def get_dataset_json(self) -> dict:
        """
        Return the full dataset metadata dict that nnUNet normally reads from
        ``dataset.json``.

        Must contain at least:
        - ``"channel_names"``: ``dict[str, str]``  e.g. ``{"0": "T1"}``
        - ``"labels"``: ``dict[str, int | tuple]``  e.g. ``{"background": 0, "tumor": 1}``
        - ``"numTraining"``: ``int``
        - ``"file_ending"``: ``str``  e.g. ``".nii.gz"``
        """
        ...

    @abstractmethod
    def get_cases(self) -> Dict[str, Dict[str, Any]]:
        """
        Return a mapping of case identifiers to their image and label paths.

        Returns
        -------
        dict
            ``{case_id: {"images": [abs_path, ...], "label": abs_path}}``
        """
        ...

    def verify_integrity(self) -> List[str]:
        """
        Optional custom integrity checks.

        Returns
        -------
        list of str
            Warning messages (empty list means all OK).
        """
        return []
