"""
HDF5 storage of DataFrames using h5py

Files contain only numbers, so reading them never involves pickle. Text is held
as UTF-8 bytes with the length of each string.

Links, external data and variable-length types are refused. Memory and time are
not limited here: the HDF5 library can be made to exhaust either, so untrusted
files need to be read in a process which has limits.
"""

import json

import h5py
import numpy as np
import pandas as pd

_COMPRESSION = {'compression': 'gzip', 'compression_opts': 4, 'shuffle': True}

_STRING_DTYPES = ('str', 'string', 'object')


def child(group, name):
    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        raise ValueError(f'Missing or linked node: {group.name}/{name}')  # noqa: TRY004
    node = group[name]
    if isinstance(node, h5py.Dataset) and (node.external or node.is_virtual):
        raise ValueError(f'External data is not permitted: {node.name}')
    return node


def read_attribute(node, name):
    attribute = node.attrs.get_id(name)
    datatype = attribute.get_type()
    # Corrupt variable-length attributes can crash the HDF5 library
    is_fixed_string = (
        isinstance(datatype, h5py.h5t.TypeStringID) and not datatype.is_variable_str()
    )
    is_number = isinstance(datatype, h5py.h5t.TypeIntegerID | h5py.h5t.TypeEnumID)
    if attribute.shape != () or not (is_fixed_string or is_number):
        raise ValueError(f'Unexpected attribute {name!r} on {node.name}')
    value = node.attrs[name]
    return value.decode('utf-8') if is_fixed_string else value


def write_attribute(node, name, value):
    node.attrs[name] = (
        np.bytes_(value.encode('utf-8')) if isinstance(value, str) else value
    )


def _read_array(group, name):
    dataset = child(group, name)
    if dataset.dtype.kind not in 'iufb' or dataset.ndim != 1:
        raise ValueError(f'Unexpected data in {dataset.name}')
    return dataset[()]


def _write_array(group, name, values):
    group.create_dataset(name, data=values, **_COMPRESSION)


def _write_values(group, name, values, label):
    dtype = values.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in 'iufb':
        _write_array(group, name, np.asarray(values))
    elif isinstance(dtype, np.dtype) and dtype.kind in 'mM':
        _write_array(group, name, np.asarray(values).view('i8'))
        write_attribute(group[name], 'dtype', dtype.str)
    elif isinstance(dtype, pd.StringDtype) or (
        dtype == object
        and pd.api.types.infer_dtype(values, skipna=True) in ('string', 'empty')
    ):
        codes, categories = pd.factorize(values)
        encoded = [category.encode('utf-8') for category in categories]
        strings = group.create_group(name)
        write_attribute(strings, 'dtype', str(dtype))
        _write_array(strings, 'codes', codes)
        _write_array(strings, 'lengths', np.array([len(e) for e in encoded], 'i8'))
        _write_array(strings, 'utf8', np.frombuffer(b''.join(encoded), 'u1'))
    else:
        raise TypeError(f'Cannot save {label} with dtype {dtype} to HDF5')


def _read_strings(group):
    codes = _read_array(group, 'codes')
    lengths = _read_array(group, 'lengths')
    data = _read_array(group, 'utf8').tobytes()
    if (lengths < 0).any() or lengths.sum() != len(data):
        raise ValueError(f'Invalid string lengths in {group.name}')
    if codes.size and not (-1 <= codes.min() and codes.max() < len(lengths)):
        raise ValueError(f'Invalid string codes in {group.name}')
    ends = np.cumsum(lengths)
    categories = [
        data[start:end].decode('utf-8') for start, end in zip(ends - lengths, ends)
    ]
    values = np.array(categories + [np.nan], dtype=object)[codes]
    dtype = read_attribute(group, 'dtype')
    if dtype not in _STRING_DTYPES:
        raise ValueError(f'Unexpected data type in {group.name}')
    return values if dtype == 'object' else pd.array(values, dtype=dtype)


def _read_values(group, name):
    node = child(group, name)
    if isinstance(node, h5py.Group):
        return _read_strings(node)
    values = _read_array(group, name)
    if 'dtype' not in node.attrs:
        return values
    dtype = np.dtype(read_attribute(node, 'dtype'))
    if dtype.kind not in 'mM':
        raise ValueError(f'Unexpected data type in {node.name}')
    return values.view(dtype)


def write_frame(parent, key, df):
    if isinstance(df.columns, pd.MultiIndex) or not df.columns.is_unique:
        raise ValueError(f'Cannot save {key!r}: columns must be unique and flat')
    group = parent.create_group(key)
    is_multi = isinstance(df.index, pd.MultiIndex)
    write_attribute(group, 'multi_index', is_multi)
    for attr, labels in (('index_names', df.index.names), ('columns', df.columns)):
        # default converts NumPy scalars, which json does not accept
        write_attribute(
            group, attr, json.dumps(list(labels), default=lambda x: x.item())
        )
    if is_multi:
        for i, (level, codes) in enumerate(zip(df.index.levels, df.index.codes)):
            _write_values(group, f'level{i}', level, f'{key} index level {i}')
            _write_array(group, f'codes{i}', codes)
    else:
        _write_values(group, 'index', df.index, f'{key} index')
    for i, column in enumerate(df.columns):
        _write_values(group, f'column{i}', df.iloc[:, i], f'{key} column {column!r}')


def read_frame(parent, key):
    group = child(parent, key)
    names = json.loads(read_attribute(group, 'index_names'))
    columns = json.loads(read_attribute(group, 'columns'))
    if read_attribute(group, 'multi_index'):
        levels = [_read_values(group, f'level{i}') for i in range(len(names))]
        index = pd.MultiIndex(
            levels=[pd.Index(level, dtype=level.dtype) for level in levels],
            codes=[_read_array(group, f'codes{i}') for i in range(len(names))],
            names=names,
        )
    else:
        values = _read_values(group, 'index')
        index = pd.Index(values, dtype=values.dtype, name=names[0])
    data = {}
    for i, column in enumerate(columns):
        values = _read_values(group, f'column{i}')
        data[column] = pd.Series(values, index=index, dtype=values.dtype)
    return pd.DataFrame(data, index=index, columns=pd.Index(columns))
