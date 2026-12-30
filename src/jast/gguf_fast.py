"""Fast, low-allocation GGUF reader for JAST runtime loading.

The upstream ``gguf.GGUFReader`` eagerly materialises every metadata entry,
including large tokenizer string arrays (``tokenizer.ggml.tokens`` and
``tokenizer.ggml.merges``), which costs several seconds and hundreds of
thousands of temporary Python objects. The LFM3 runtime only needs scalar
model metadata, a handful of tokenizer fields, and tensor headers; tensor
payloads stay as memmap views until a loader consumes them.

This reader implements the same GGUF v2/v3 header, metadata, alignment and
tensor-info layout, exposes ``fields`` (with ``.contents()``) and ``tensors``
with ``name``/``tensor_type``/``shape``/``data`` compatible with the model and
tokenizer loaders, while skipping unneeded string arrays in O(1) extra memory.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import struct

from gguf.constants import (
    GGML_QUANT_SIZES,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFValueType,
)
from gguf.quants import quant_shape_to_byte_shape

_SUPPORTED_VERSIONS = (2, 3, GGUF_VERSION)
_SCALAR_FORMATS = {
    GGUFValueType.UINT8: ("<B", 1),
    GGUFValueType.INT8: ("<b", 1),
    GGUFValueType.UINT16: ("<H", 2),
    GGUFValueType.INT16: ("<h", 2),
    GGUFValueType.UINT32: ("<I", 4),
    GGUFValueType.INT32: ("<i", 4),
    GGUFValueType.FLOAT32: ("<f", 4),
    GGUFValueType.BOOL: ("<?", 1),
    GGUFValueType.UINT64: ("<Q", 8),
    GGUFValueType.INT64: ("<q", 8),
    GGUFValueType.FLOAT64: ("<d", 8),
}
_NUMPY_DTYPES = {
    GGUFValueType.UINT8: "<u1",
    GGUFValueType.INT8: "<i1",
    GGUFValueType.UINT16: "<u2",
    GGUFValueType.INT16: "<i2",
    GGUFValueType.UINT32: "<u4",
    GGUFValueType.INT32: "<i4",
    GGUFValueType.FLOAT32: "<f4",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "<u8",
    GGUFValueType.INT64: "<i8",
    GGUFValueType.FLOAT64: "<f8",
}
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_U32_UNPACK = _U32.unpack_from
_U64_UNPACK = _U64.unpack_from


@dataclass
class FastField:
    name: str
    value: Any

    def contents(self, index_or_slice: Any = slice(None)) -> Any:
        if index_or_slice != slice(None) and isinstance(self.value, (list, tuple)):
            return self.value[index_or_slice]
        return self.value


@dataclass
class FastTensor:
    name: str
    tensor_type: GGMLQuantizationType
    shape: np.ndarray
    n_elements: int
    n_bytes: int
    data_offset: int
    data: np.ndarray


class FastGGUFReader:
    """Read GGUF metadata/tensor descriptors while skipping heavy tokenizer arrays."""

    def __init__(self, path: str, mode: str = "r"):
        self.path = str(path)
        self.data = np.memmap(self.path, mode=mode)
        self._mv = memoryview(self.data)
        self.fields: "OrderedDict[str, FastField]" = OrderedDict()
        self.tensors: List[FastTensor] = []
        self.alignment = GGUF_DEFAULT_ALIGNMENT

        size = len(self._mv)
        if size < 24 or _U32_UNPACK(self._mv, 0)[0] != GGUF_MAGIC:
            raise ValueError("GGUF magic invalid")
        version = _U32_UNPACK(self._mv, 4)[0]
        if version not in _SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version}")
        tensor_count = _U64_UNPACK(self._mv, 8)[0]
        kv_count = _U64_UNPACK(self._mv, 16)[0]
        offs = 24
        offs = self._read_fields(offs, int(kv_count), size)
        offs, raw_infos = self._read_tensor_infos(offs, int(tensor_count), size)

        align_field = self.fields.get("general.alignment")
        if align_field is not None:
            try:
                alignment = int(align_field.value)
            except (TypeError, ValueError) as exc:
                raise ValueError("Bad type for general.alignment field") from exc
            if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                raise ValueError("Invalid alignment: must be a non-zero power of two")
            self.alignment = alignment
        padding = offs % self.alignment
        if padding:
            offs += self.alignment - padding
        self.data_offset = offs
        self._build_tensors(offs, raw_infos, size)

    def get_field(self, key: str) -> Optional[FastField]:
        return self.fields.get(key)

    def get_tensor(self, name: str) -> Optional[FastTensor]:
        for tensor in self.tensors:
            if tensor.name == name:
                return tensor
        return None

    def metadata(self) -> Dict[str, Any]:
        return {key: field.value for key, field in self.fields.items()}

    def _read_string(self, offs: int, size: int) -> Tuple[str, int]:
        if offs + 8 > size:
            raise ValueError("Truncated GGUF string length")
        s_len = _U64_UNPACK(self._mv, offs)[0]
        offs += 8
        end = offs + int(s_len)
        if end > size:
            raise ValueError("Truncated GGUF string payload")
        value = bytes(self._mv[offs:end]).decode("utf-8")
        return value, end

    def _skip_string_array(self, offs: int, count: int, size: int) -> int:
        unpack_from = _U64_UNPACK
        mv = self._mv
        end_offs = offs
        for _ in range(count):
            if end_offs + 8 > size:
                raise ValueError("Truncated GGUF string array")
            s_len = unpack_from(mv, end_offs)[0]
            end_offs += 8 + int(s_len)
            if end_offs > size:
                raise ValueError("Truncated GGUF string array payload")
        return end_offs

    def _read_value(self, offs: int, raw_type: int, key: str, size: int) -> Tuple[Any, int, bool]:
        gtype = GGUFValueType(raw_type)
        if gtype == GGUFValueType.STRING:
            value, offs = self._read_string(offs, size)
            return value, offs, False
        fmt = _SCALAR_FORMATS.get(gtype)
        if fmt is not None:
            if offs + fmt[1] > size:
                raise ValueError("Truncated GGUF scalar metadata")
            return struct.unpack_from(fmt[0], self._mv, offs)[0], offs + fmt[1], False
        if gtype == GGUFValueType.ARRAY:
            if offs + 12 > size:
                raise ValueError("Truncated GGUF array header")
            elem_type = _U32_UNPACK(self._mv, offs)[0]
            count = _U64_UNPACK(self._mv, offs + 4)[0]
            offs += 12
            if elem_type == GGUFValueType.STRING:
                offs = self._skip_string_array(offs, int(count), size)
                return None, offs, True
            elem = GGUFValueType(elem_type)
            if key.startswith("tokenizer.ggml."):
                nbytes = int(count) * _SCALAR_FORMATS[elem][1] if elem in _SCALAR_FORMATS else 0
                if elem not in _SCALAR_FORMATS:
                    raise ValueError(f"Unsupported GGUF array element type {elem}")
                offs += nbytes
                if offs > size:
                    raise ValueError("Truncated GGUF tokenizer array")
                return None, offs, True
            dtype = _NUMPY_DTYPES.get(elem)
            if dtype is None:
                raise ValueError(f"Unsupported GGUF array element type {elem}")
            nbytes = int(count) * np.dtype(dtype).itemsize
            if offs + nbytes > size:
                raise ValueError("Truncated GGUF array payload")
            arr = np.frombuffer(self._mv, dtype=dtype, count=int(count), offset=offs)
            return arr.tolist(), offs + nbytes, False
        raise ValueError(f"Unknown/unhandled GGUF field type {gtype}")

    def _read_fields(self, offs: int, count: int, size: int) -> int:
        for _ in range(count):
            key, offs = self._read_string(offs, size)
            if offs + 4 > size:
                raise ValueError("Truncated GGUF metadata type")
            raw_type = _U32_UNPACK(self._mv, offs)[0]
            offs += 4
            value, offs, skipped = self._read_value(offs, raw_type, key, size)
            if not skipped:
                if key in self.fields:
                    raise KeyError(f"Duplicate {key} already in metadata")
                self.fields[key] = FastField(key, value)
        return offs

    def _read_tensor_infos(self, offs: int, count: int, size: int) -> Tuple[int, List[Tuple[str, np.ndarray, int, int]]]:
        infos: List[Tuple[str, np.ndarray, int, int]] = []
        for _ in range(count):
            name, offs = self._read_string(offs, size)
            if offs + 4 > size:
                raise ValueError("Truncated GGUF tensor descriptor")
            n_dims = _U32_UNPACK(self._mv, offs)[0]
            offs += 4
            dims_bytes = int(n_dims) * 8
            if offs + dims_bytes + 12 > size:
                raise ValueError("Truncated GGUF tensor dimensions")
            dims = np.frombuffer(self._mv, dtype="<u8", count=int(n_dims), offset=offs).astype(np.uint32)
            offs += dims_bytes
            raw_dtype = _U32_UNPACK(self._mv, offs)[0]
            offs += 4
            tensor_offset = _U64_UNPACK(self._mv, offs)[0]
            offs += 8
            infos.append((name, dims, int(raw_dtype), int(tensor_offset)))
        return offs, infos

    def _build_tensors(self, data_offset: int, infos: List[Tuple[str, np.ndarray, int, int]], size: int) -> None:
        names = set()
        for name, dims, raw_dtype, tensor_offset in infos:
            if name in names:
                raise ValueError(f"Duplicate tensor in GGUF: {name}")
            names.add(name)
            ggml_type = GGMLQuantizationType(raw_dtype)
            n_elems = int(np.prod(dims, dtype=np.int64))
            np_dims = tuple(int(v) for v in reversed(dims.tolist()))
            block_size, type_size = GGML_QUANT_SIZES[ggml_type]
            n_bytes = n_elems * type_size // block_size
            data_offs = int(data_offset + tensor_offset)
            if data_offs + n_bytes > size:
                raise ValueError(f"Tensor '{name}' extends past end of GGUF file")
            if ggml_type == GGMLQuantizationType.F16:
                item_type, item_count = np.float16, n_elems
            elif ggml_type == GGMLQuantizationType.F32:
                item_type, item_count = np.float32, n_elems
            elif ggml_type == GGMLQuantizationType.F64:
                item_type, item_count = np.float64, n_elems
            elif ggml_type == GGMLQuantizationType.I8:
                item_type, item_count = np.int8, n_elems
            elif ggml_type == GGMLQuantizationType.I16:
                item_type, item_count = np.int16, n_elems
            elif ggml_type == GGMLQuantizationType.I32:
                item_type, item_count = np.int32, n_elems
            elif ggml_type == GGMLQuantizationType.I64:
                item_type, item_count = np.int64, n_elems
            else:
                item_type, item_count = np.uint8, n_bytes
                np_dims = quant_shape_to_byte_shape(np_dims, ggml_type)
            arr = self.data[data_offs : data_offs + item_count * np.dtype(item_type).itemsize]
            arr = arr.view(item_type)[:item_count].reshape(np_dims)
            self.tensors.append(
                FastTensor(
                    name=name,
                    tensor_type=ggml_type,
                    shape=dims,
                    n_elements=n_elems,
                    n_bytes=n_bytes,
                    data_offset=data_offs,
                    data=arr,
                )
            )
