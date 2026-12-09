import io
import pathlib
import shutil
from importlib.resources import as_file, files

import h5py
import numpy as np
import pandas as pd
import pytest

from thunor._hdf import read_frame, write_frame
from thunor.converters.legacy_hdf import main as convert_legacy_hdf
from thunor.io import HDFReadError, PlateFileParseException, read_hdf, write_hdf


@pytest.fixture
def new_file(tmp_path):
    """A writable copy of the bundled dataset"""
    with as_file(files('thunor') / 'testdata/hts007.h5') as source:
        return shutil.copy(source, tmp_path / 'data.h5')


def assert_datasets_equal(actual, expected):
    for name in ('doses', 'assays', 'controls'):
        pd.testing.assert_frame_equal(actual[name], expected[name])


@pytest.fixture
def written_file(tmp_path, new_file):
    path = tmp_path / 'written.h5'
    write_hdf(read_hdf(new_file), path)
    return path


def test_round_trip(new_file, written_file):
    assert_datasets_equal(read_hdf(written_file), read_hdf(new_file))


def test_round_trip_of_combinations_with_dataset_level(new_file):
    data = read_hdf(new_file)
    doses = data.doses_unstacked().reset_index()
    doses['drug2'] = np.where(doses.index % 2, 'other', None)
    doses['dose2'] = np.where(doses.index % 2, 1e-6, np.nan)
    doses['dataset'] = 7
    data.doses = doses.set_index(
        ['dataset', 'drug1', 'drug2', 'cell_line', 'dose1', 'dose2']
    )
    buffer = io.BytesIO()

    write_hdf(data, buffer)
    actual = read_hdf(buffer.getvalue())

    assert actual.doses.index.names == ['dataset', 'drug', 'cell_line', 'dose']
    drug_tuples = actual.doses.index.get_level_values('drug')
    assert {len(drugs) for drugs in drug_tuples} == {1, 2}


def test_written_files_contain_only_numbers_and_fixed_attributes(written_file):
    def check(name, node):
        if isinstance(node, h5py.Dataset):
            assert node.dtype.kind in 'iufb', name
        for attribute in node.attrs:
            datatype = node.attrs.get_id(attribute).get_type()
            if isinstance(datatype, h5py.h5t.TypeStringID):
                assert not datatype.is_variable_str(), (name, attribute)

    with h5py.File(written_file) as hdf:
        check('/', hdf)
        hdf.visititems(check)


@pytest.mark.parametrize(
    'df',
    [
        pd.DataFrame({'text': ['a', None, 'a'], 'flag': [True, False, True]}),
        pd.DataFrame({'text': pd.Series(['αβ', np.nan, ''], dtype=object)}),
        pd.DataFrame({'text': ['trailing\0', 'x' * 100_000]}),
        pd.DataFrame({'text': pd.Series([], dtype='str'), 'n': pd.Series([])}),
        pd.DataFrame(
            {'value': [1.0, np.nan]},
            index=pd.MultiIndex.from_arrays(
                [['a', None], pd.to_timedelta([1, 2], unit='h')], names=[None, 't']
            ),
        ),
    ],
)
def test_frame_round_trip(df):
    with h5py.File(io.BytesIO(), 'w') as hdf:
        write_frame(hdf, 'df', df)
        pd.testing.assert_frame_equal(read_frame(hdf, 'df'), df)


def test_long_string_does_not_inflate_the_others():
    df = pd.DataFrame({'text': [f's{i}' for i in range(10_000)] + ['x' * 100_000]})
    buffer = io.BytesIO()

    with h5py.File(buffer, 'w') as hdf:
        write_frame(hdf, 'df', df)
        assert hdf['df/column0/utf8'].size < 200_000


def test_unsupported_dtype_names_the_column():
    df = pd.DataFrame({'mixed': pd.Series(['a', 1], dtype=object)})

    with (
        h5py.File(io.BytesIO(), 'w') as hdf,
        pytest.raises(TypeError, match="df column 'mixed'"),
    ):
        write_frame(hdf, 'df', df)


@pytest.mark.parametrize(
    'df',
    [
        pd.DataFrame([[1, 2]], columns=['a', 'a']),
        pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([('a', 'b')])),
    ],
)
def test_frame_which_cannot_round_trip_is_rejected(df):
    with h5py.File(io.BytesIO(), 'w') as hdf, pytest.raises(ValueError):
        write_frame(hdf, 'df', df)


def test_failed_encoding_keeps_existing_file(new_file):
    data = read_hdf(new_file)
    data.assays = data.assays.assign(mixed=['a'] + [1] * (len(data.assays) - 1))
    original = new_file.read_bytes()

    with pytest.raises(TypeError):
        write_hdf(data, new_file)

    assert new_file.read_bytes() == original


def test_failed_disk_write_keeps_existing_file(new_file, monkeypatch):
    data = read_hdf(new_file)
    original = new_file.read_bytes()

    def disk_full(path, content):
        with open(path, 'wb') as f:
            f.write(content[:100])
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(pathlib.Path, 'write_bytes', disk_full)
    with pytest.raises(OSError, match='No space'):
        write_hdf(data, new_file)

    assert new_file.read_bytes() == original
    assert list(new_file.parent.iterdir()) == [new_file]


def replace_with_soft_link(hdf, tmp_path):
    hdf.move('assays', 'copy')
    hdf['assays'] = h5py.SoftLink('/copy')


def replace_with_external_link(hdf, tmp_path):
    with h5py.File(tmp_path / 'other.h5', 'w') as other:
        hdf.copy('assays', other)
    del hdf['assays']
    hdf['assays'] = h5py.ExternalLink(str(tmp_path / 'other.h5'), '/assays')


def replace_with_external_storage(hdf, tmp_path):
    values = hdf['assays/column0'][()]
    (tmp_path / 'raw').write_bytes(values.tobytes())
    del hdf['assays/column0']
    hdf['assays'].create_dataset(
        'column0',
        values.shape,
        values.dtype,
        external=[(tmp_path / 'raw', 0, values.nbytes)],
    )


def replace_with_virtual_dataset(hdf, tmp_path):
    values = hdf['assays/column0'][()]
    with h5py.File(tmp_path / 'source.h5', 'w') as source:
        source['data'] = values
    layout = h5py.VirtualLayout(shape=values.shape, dtype=values.dtype)
    layout[:] = h5py.VirtualSource(
        str(tmp_path / 'source.h5'), 'data', shape=values.shape
    )
    del hdf['assays/column0']
    hdf['assays'].create_virtual_dataset('column0', layout)


@pytest.mark.parametrize(
    'redirect,message',
    [
        (replace_with_soft_link, 'linked node'),
        (replace_with_external_link, 'linked node'),
        (replace_with_external_storage, 'External data'),
        (replace_with_virtual_dataset, 'External data'),
    ],
)
def test_data_held_elsewhere_is_refused(tmp_path, new_file, redirect, message):
    with h5py.File(new_file, 'a') as hdf:
        redirect(hdf, tmp_path)

    with pytest.raises(HDFReadError, match=message):
        read_hdf(new_file)


def delete_node(hdf):
    del hdf['assays']


def corrupt_string_codes(hdf):
    hdf['doses/level0/codes'][0] = 100


def corrupt_string_lengths(hdf):
    hdf['doses/level0/lengths'][0] += 1


def unexpected_string_dtype(hdf):
    hdf['doses/level0'].attrs['dtype'] = np.bytes_(b'category')


def variable_length_attribute(hdf):
    hdf['doses'].attrs['columns'] = '["plate", "well_id", "well_num"]'


def variable_length_data(hdf):
    del hdf['doses/column1']
    hdf['doses'].create_dataset('column1', data=['a'], dtype=h5py.string_dtype())


def scalar_data(hdf):
    del hdf['doses/column1']
    hdf['doses'].create_dataset('column1', data=1)


def corrupt_metadata(hdf):
    hdf['doses'].attrs['columns'] = np.bytes_(b'not json')


@pytest.mark.parametrize(
    'damage',
    [
        delete_node,
        corrupt_string_codes,
        corrupt_string_lengths,
        unexpected_string_dtype,
        variable_length_attribute,
        variable_length_data,
        scalar_data,
        corrupt_metadata,
    ],
)
def test_invalid_file_raises_hdf_read_error(new_file, damage):
    with h5py.File(new_file, 'a') as hdf:
        damage(hdf)

    with pytest.raises(HDFReadError):
        read_hdf(new_file)


@pytest.mark.parametrize('version', [0, 1, 3, -1, 2.5, [2]])
def test_other_schema_versions_are_refused(new_file, version):
    with h5py.File(new_file, 'a') as hdf:
        hdf.attrs['schema_version'] = version

    with pytest.raises(HDFReadError):
        read_hdf(new_file)


@pytest.mark.parametrize('content', [b'', b'not HDF5', b'\x89HDF\r\n\x1a\n'])
def test_non_hdf_content_raises_hdf_read_error(content):
    with pytest.raises(HDFReadError):
        read_hdf(content)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_hdf(tmp_path / 'missing.h5')


def test_read_error_is_a_plate_file_error():
    assert issubclass(HDFReadError, PlateFileParseException)
    assert issubclass(HDFReadError, ValueError)


@pytest.mark.parametrize('schema_version', [None, 1])
def test_earlier_file_gives_conversion_instructions(tmp_path, schema_version):
    path = tmp_path / 'old.h5'
    with h5py.File(path, 'w') as hdf:
        if schema_version is not None:
            hdf.attrs['schema_version'] = schema_version
        hdf.create_group('doses').attrs['pandas_type'] = np.bytes_(b'frame')

    for source in (path, path.read_bytes()):
        with pytest.raises(HDFReadError, match='earlier version.*legacy_hdf old.h5'):
            read_hdf(source)


def test_unrelated_hdf_file(tmp_path):
    path = tmp_path / 'other.h5'
    with h5py.File(path, 'w') as hdf:
        hdf.create_dataset('data', data=[1, 2, 3])

    with pytest.raises(HDFReadError, match='not a Thunor HDF5 file'):
        read_hdf(path)


@pytest.mark.parametrize('dataset_format', ['fixed', 'table'])
@pytest.mark.parametrize('plate_in_index', [True, False])
def test_convert_earlier_file(tmp_path, new_file, dataset_format, plate_in_index):
    pytest.importorskip('tables')
    expected = read_hdf(new_file)
    old, converted = tmp_path / 'old.h5', tmp_path / 'converted.h5'
    doses = expected.doses_unstacked().rename(columns={'plate': 'plate_id'})
    if plate_in_index:
        doses = doses.set_index('plate_id', append=True)
    with pd.HDFStore(old, 'w') as hdf:
        hdf.put('doses', doses, format=dataset_format)
        hdf.put('assays', expected.assays, format=dataset_format)
        if not plate_in_index:
            hdf.put('controls', expected.controls, format=dataset_format)

    with pytest.raises(HDFReadError, match='earlier version'):
        read_hdf(old)
    convert_legacy_hdf([str(old), str(converted)])
    actual = read_hdf(converted)

    pd.testing.assert_frame_equal(actual.assays, expected.assays)
    if plate_in_index:
        assert 'plate' in actual.doses.index.names + list(actual.doses.columns)
        assert actual.controls is None
    else:
        assert_datasets_equal(actual, expected)


def test_converting_a_current_file_is_refused(tmp_path, new_file):
    pytest.importorskip('tables')

    with pytest.raises(ValueError, match='does not need converting'):
        convert_legacy_hdf([str(new_file), str(tmp_path / 'out.h5')])
