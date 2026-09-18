from typing import Union
import math
import numbers
import zarr
import numcodecs
import numpy as np


def resolve_array_chunks(chunks: Union[dict, tuple], key, array):
    """Call when modifying the array, e.g., adding new episode.

    Args:
        chunks (Union[dict, tuple]): _description_
        key (_type_): _description_
        array (_type_): _description_

    Raises:
        TypeError: _description_

    Returns:
        _type_: _description_
    """
    cks = None
    if isinstance(chunks, dict):
        if key in chunks:
            # use the specified chunks for the key
            cks = chunks[key]
        elif isinstance(array, zarr.Array):
            # inherit from the array
            cks = array.chunks
    elif isinstance(chunks, tuple):
        # use the given chunk
        cks = chunks
    else:
        raise TypeError(f"Unsupported chunks type {type(chunks)}")
    # backup default: create new chunks
    if cks is None:
        cks = get_optimal_chunks(shape=array.shape, dtype=array.dtype)
    # check
    check_chunks_compatible(chunks=cks, shape=array.shape)
    return cks


def check_chunks_compatible(chunks: tuple, shape: tuple):
    """Check if chunks are compatible with shape.
        1. All chunks are positive integers.
        2. Length of chunks is the same as shape. e.g., (10, 3) for (100, 3)

    Args:
        chunks (tuple): _description_
        shape (tuple): _description_
    """
    assert len(shape) == len(chunks)
    for c in chunks:
        assert isinstance(c, numbers.Integral)
        assert c > 0


def rechunk_recompress_array(
    group, name, chunks=None, chunk_length=None, compressor=None, tmp_key="_temp"
):
    """Rechunk and recompress an array in a zarr group.

    Args:
        group (_type_): data_group or meta_group
        name (_type_): key of the array under the group
        chunks (_type_, optional): _description_. Defaults to None.
        chunk_length (_type_, optional): _description_. Defaults to None.
        compressor (_type_, optional): _description_. Defaults to None.
        tmp_key (str, optional): _description_. Defaults to '_temp'.

    Returns:
        _type_: _description_
    """
    old_arr = group[name]
    if chunks is None:
        if chunk_length is not None:
            chunks = (chunk_length,) + old_arr.chunks[
                1:
            ]  # the first dimension is step.
        else:
            chunks = old_arr.chunks
    check_chunks_compatible(chunks, old_arr.shape)

    if compressor is None:
        compressor = old_arr.compressor

    if (chunks == old_arr.chunks) and (compressor == old_arr.compressor):
        # no change
        return old_arr

    # rechunk recompress
    group.move(name, tmp_key)
    old_arr = group[tmp_key]
    n_copied, n_skipped, n_bytes_copied = zarr.copy(
        source=old_arr,
        dest=group,
        name=name,
        chunks=chunks,
        compressor=compressor,
    )
    del group[tmp_key]
    arr = group[name]
    return arr


def get_optimal_chunks(shape, dtype, target_chunk_bytes=2e6, max_chunk_length=None):
    """
    Common shapes
    T,D
    T,N,D
    T,H,W,C
    T,N,H,W,C
    """
    itemsize = np.dtype(dtype).itemsize
    # reversed
    rshape = list(shape[::-1])
    if max_chunk_length is not None:
        rshape[-1] = int(max_chunk_length)
    split_idx = len(shape) - 1
    for i in range(len(shape) - 1):
        this_chunk_bytes = itemsize * np.prod(rshape[:i])
        next_chunk_bytes = itemsize * np.prod(rshape[: i + 1])
        if this_chunk_bytes <= target_chunk_bytes and next_chunk_bytes > target_chunk_bytes:
            split_idx = i

    rchunks = rshape[:split_idx]
    item_chunk_bytes = itemsize * np.prod(rshape[:split_idx])
    this_max_chunk_length = rshape[split_idx]
    next_chunk_length = min(
        this_max_chunk_length, math.ceil(target_chunk_bytes / item_chunk_bytes)
    )
    rchunks.append(next_chunk_length)
    len_diff = len(shape) - len(rchunks)
    rchunks.extend([1] * len_diff)
    chunks = tuple(rchunks[::-1])
    # print(np.prod(chunks) * itemsize / target_chunk_bytes)
    return chunks


def resolve_array_compressor(
    compressors: Union[dict, str, numcodecs.abc.Codec], key, array
):
    # allows compressor to be explicitly set to None
    cpr = "nil"
    if isinstance(compressors, dict):
        if key in compressors:
            cpr = resolve_compressor(compressors[key])
        elif isinstance(array, zarr.Array):
            cpr = array.compressor
    else:
        cpr = resolve_compressor(compressors)
    # backup default
    if cpr == "nil":
        cpr = resolve_compressor("default")
    return cpr


def resolve_compressor(compressor="default"):
    if compressor == "default":
        compressor = numcodecs.Blosc(
            cname="lz4", clevel=5, shuffle=numcodecs.Blosc.NOSHUFFLE
        )
    elif compressor == "disk":
        compressor = numcodecs.Blosc(
            "zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE
        )
    return compressor


# def resolve_array_chunks(chunks: Union[dict, tuple], key, array):
#     """Call when modifying the array, e.g., adding new episode.

#     Args:
#         chunks (Union[dict, tuple]): _description_
#         key (_type_): _description_
#         array (_type_): _description_

#     Raises:
#         TypeError: _description_

#     Returns:
#         _type_: _description_
#     """
#     cks = None
#     if isinstance(chunks, dict):
#         if key in chunks:
#             # use the specified chunks for the key
#             cks = chunks[key]
#         elif isinstance(array, zarr.Array):
#             # inherit from the array
#             cks = array.chunks
#     elif isinstance(chunks, tuple):
#         # use the given chunk
#         cks = chunks
#     else:
#         raise TypeError(f"Unsupported chunks type {type(chunks)}")
#     # backup default: create new chunks
#     if cks is None:
#         cks = get_optimal_chunks(shape=array.shape, dtype=array.dtype)
#     # check
#     check_chunks_compatible(chunks=cks, shape=array.shape)
#     return cks
