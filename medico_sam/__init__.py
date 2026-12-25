import micro_sam

from .__version__ import __version__


# The MedicoSAM models need the SAM1 functionality of micro_sam 1.x.
if int(micro_sam.__version__.split(".")[0]) >= 2:
    raise ImportError(
        f"medico_sam does not support micro_sam {micro_sam.__version__}. "
        "Install a compatible version: 'conda install -c conda-forge \"micro_sam>=1.9.2,<2\"'."
    )
