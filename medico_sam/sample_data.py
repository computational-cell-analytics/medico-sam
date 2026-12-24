r"""Sample medical imaging data.

You can change the download location for the sample data and model weights
by setting the environment variable: MEDICOSAM_CACHEDIR

By default sample data is downloaded to a folder named 'medico_sam/sample_data'.
inside your default cache directory, eg:
    * Mac: ~/Library/Caches/<AppName>
    * Unix: ~/.cache/<AppName> or the value of the XDG_CACHE_HOME environment variable, if defined.
    * Windows: C:\Users\<user>\AppData\Local\<AppAuthor>\<AppName>\Cache
"""

import os
from typing import Union
from pathlib import Path

import pooch

from torch_em.data.datasets.util import unzip


# The README of this repository lists the source and the license of each file.
MICRO_SAMPLES_URL = "https://huggingface.co/datasets/computational-cell-analytics/micro-samples/resolve/2026.12"


def fetch_dermoscopy_example_data(save_directory: Union[str, os.PathLike]) -> str:
    """Download the sample image for the 2d annotator.

    This downloads a clinical image of a skin lesion from the ISIC Archive.
    See https://www.isic-archive.com for details on the data.

    Args:
        save_directory: Root folder to save the downloaded data.

    Returns:
        The folder that contains the downloaded data.
    """
    # micro-sam currently supports only microscopy images under sample dataset.
    save_directory = Path(save_directory)
    os.makedirs(save_directory, exist_ok=True)
    print("Example data directory is:", save_directory.resolve())
    fname = "isic_skin_sample_image.jpg"
    pooch.retrieve(
        url=f"{MICRO_SAMPLES_URL}/medical_imaging/{fname}",
        known_hash="5387f6e60f7d5c4998a805213dd4d467e00c058617c6ba99524231a7b99da9e4",
        fname=fname,
        path=save_directory,
        progressbar=True,
    )
    return os.path.join(save_directory, fname)


def fetch_ct_example_data(save_directory: Union[str, os.PathLike]) -> str:
    """Download the sample volume for the 3d annotator.

    This downloads 35 slices of a chest CT scan from the LIDC-IDRI dataset.
    See https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX for details on the data.

    Args:
        save_directory: Root folder to save the downloaded data.

    Returns:
        The folder that contains the downloaded data.
    """
    # micro-sam currently supports only microscopy images under sample dataset.
    save_directory = Path(save_directory)
    os.makedirs(save_directory, exist_ok=True)
    print("Example data directory is:", save_directory.resolve())
    fname = "lidc_idri_sample_image.nii"
    pooch.retrieve(
        url=f"{MICRO_SAMPLES_URL}/medical_imaging/{fname}",
        known_hash="56b074c5afec2e535e97f107df88570cbf78c99b2e5116ef145ef18debf1cf28",
        fname=fname,
        path=save_directory,
        progressbar=True,
    )
    return os.path.join(save_directory, fname)


def fetch_fundus_example_data(save_directory: Union[str, os.PathLike]) -> str:
    """Download the sample images for the image series annotator.

    Args:
        save_directory: Root folder to save the downloaded data.

    Returns:
        The folder that contains the downloaded data.
    """
    # micro-sam currently supports only microscopy images under sample dataset.
    save_directory = Path(save_directory)
    os.makedirs(save_directory, exist_ok=True)
    print("Example data directory is:", save_directory.resolve())
    fname = "papila.zip"
    pooch.retrieve(
        url=f"{MICRO_SAMPLES_URL}/medical_imaging/{fname}",
        known_hash="b1c1093669451c160eddcbadc25c8c184b9e96952cd5c7c9e8ea3310eb24fbc7",
        fname=fname,
        path=save_directory,
        progressbar=True,
    )
    unzip(
        zip_path=os.path.join(save_directory, fname),
        dst=os.path.join(save_directory, f"{fname}.unzip"),
        remove=False
    )
    data_folder = os.path.join(save_directory, f"{fname}.unzip")
    assert os.path.exists(data_folder), data_folder
    return data_folder
