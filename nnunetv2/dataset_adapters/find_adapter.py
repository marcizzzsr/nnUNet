import os
from os.path import join

import nnunetv2
from batchgenerators.utilities.file_and_folder_operations import load_json

from nnunetv2.dataset_adapters.base_adapter import DatasetAdapter
from nnunetv2.dataset_adapters.default_adapter import DefaultDatasetAdapter
from nnunetv2.paths import nnUNet_extDatasetAdapter
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class


def recursive_find_adapter_class_by_name(adapter_name: str):
    """
    Resolve a DatasetAdapter subclass by name.

    Two-stage lookup (same pattern as trainer discovery):
    1. Scan the built-in ``nnunetv2/dataset_adapters/`` package.
    2. Scan external directories listed in the ``nnUNet_extDatasetAdapter``
       environment variable (colon-separated).
    """
    # Stage 1 — built-in adapters
    adapter_cls = recursive_find_python_class(
        join(nnunetv2.__path__[0], "dataset_adapters"),
        adapter_name,
        "nnunetv2.dataset_adapters",
        nnunetv2.__path__[0],
    )

    # Stage 2 — external adapter directories
    if adapter_cls is None and nnUNet_extDatasetAdapter.is_set():
        ext_paths = nnUNet_extDatasetAdapter.get().split(os.pathsep)
        print(
            f"Adapter '{adapter_name}' not found in nnunetv2.dataset_adapters.\n"
            f"Searching in external adapter paths from environment variable 'nnUNet_extDatasetAdapter'..."
        )
        for path in ext_paths:
            if path.strip() and os.path.exists(path):
                print(f"Searching in: {path}")
                adapter_cls = recursive_find_python_class(
                    path,
                    adapter_name,
                    None,
                    base_folder=path,
                    verbose=True,
                    cleanup_imports_from_base_folder=True,
                )
                if adapter_cls is not None:
                    print(f"Using adapter '{adapter_name}' from: {path}")
                    break

    if adapter_cls is None:
        raise RuntimeError(
            f"Could not find requested dataset adapter '{adapter_name}' in "
            f"nnunetv2.dataset_adapters ({join(nnunetv2.__path__[0], 'dataset_adapters')}). "
            f"If the adapter is located elsewhere, please specify the external path via the "
            f"`nnUNet_extDatasetAdapter` environment variable. "
            f"nnUNet_extDatasetAdapter={os.environ.get('nnUNet_extDatasetAdapter', '')}"
        )

    assert issubclass(adapter_cls, DatasetAdapter), (
        f"The requested dataset adapter class '{adapter_name}' must inherit from "
        f"'DatasetAdapter' (nnunetv2.dataset_adapters.base_adapter.DatasetAdapter)."
    )
    return adapter_cls


def resolve_adapter(dataset_folder: str, dataset_json: dict = None) -> DatasetAdapter:
    """
    Instantiate the appropriate DatasetAdapter for a dataset.

    Parameters
    ----------
    dataset_folder : str
        Absolute path to the DatasetXXX_Name folder in nnUNet_raw.
    dataset_json : dict or None
        Already-loaded dataset.json contents.  If *None*, the file is loaded
        from ``dataset_folder/dataset.json``.

    Returns
    -------
    DatasetAdapter
        A ``DefaultDatasetAdapter`` when no ``"dataset_adapter"`` key is
        present, otherwise the requested custom adapter.
    """
    if dataset_json is None:
        dataset_json = load_json(join(dataset_folder, "dataset.json"))

    adapter_name = dataset_json.get("dataset_adapter")

    if adapter_name is None:
        # No custom adapter requested — fall back to default behaviour.
        return DefaultDatasetAdapter(dataset_folder, overrides=dataset_json)

    # Build overrides: everything except the adapter key itself.
    overrides = {k: v for k, v in dataset_json.items() if k != "dataset_adapter"}

    adapter_cls = recursive_find_adapter_class_by_name(adapter_name)
    return adapter_cls(dataset_folder, overrides=overrides)
