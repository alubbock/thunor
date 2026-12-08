"""
Convert HDF5 files written by earlier versions of Thunor to the current format

Run as ``python -m thunor.converters.legacy_hdf old.h5 new.h5``. This needs
PyTables (``pip install tables``), which executes any code contained in the file
being read, so only convert files which you trust.
"""

import argparse

import pandas as pd

from ..io import HtsPandas, write_hdf


def convert_legacy_hdf(input_file, output_file):
    """
    Convert an HDF5 file from an earlier version of Thunor

    .. warning::

        This **can execute arbitrary code** contained in the input file, so only
        convert files which you trust.

    Parameters
    ----------
    input_file: str
        HDF5 file from an earlier version, in "fixed" or "table" format
    output_file: str
        Output filename
    """
    with pd.HDFStore(input_file, 'r') as hdf:
        if 'doses' in hdf and not hasattr(
            hdf.get_node('doses')._v_attrs, 'pandas_type'
        ):
            raise ValueError(f'{input_file} does not need converting')
        doses = hdf['doses']
        assays = hdf['assays']
        # HDFStore.get takes no default
        controls = hdf['controls'] if 'controls' in hdf else None  # noqa: SIM401

    doses = doses.rename(columns={'plate_id': 'plate'})
    if 'plate_id' in doses.index.names:
        doses.index = doses.index.rename('plate', level='plate_id')

    write_hdf(HtsPandas(doses, assays, controls), output_file)


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Convert an HDF5 file from an earlier version of Thunor. Only '
        'use this on files you trust, since reading them can execute code.'
    )
    parser.add_argument('input_file')
    parser.add_argument('output_file')
    options = parser.parse_args(args)
    convert_legacy_hdf(options.input_file, options.output_file)


if __name__ == '__main__':
    main()
