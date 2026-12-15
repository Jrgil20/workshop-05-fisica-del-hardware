"""Minimal pure-Python GGUF metadata parser and static loadability validator for EXP-05.

Reads GGUF v2/v3 headers, metadata key/value pairs (skipping large arrays safely),
tensor descriptors and computes expected tensor byte extents. Used by preflight,
measurement runners and aggregation to:
  * detect truncated/corrupt GGUFs before launching llama-server,
  * derive exact total/active weight GB for dense vs MoE models without downloads.

Only standard library is required.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
GGUF_MAGIC_U32 = 0x46554747

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}
_SCALAR_SIZES = {t: struct.calcsize(fmt) for t, fmt in _SCALAR_FORMATS.items()}

# ggml tensor type table: type_id -> (block_size_elements, bytes_per_block)
# Covers the types used by Qwen/Gemma GGUF caches; unknown types trigger fallback.
GGML_TYPE_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    4: (32, 22),    # Q5_0
    5: (32, 24),    # Q5_1
    6: (32, 34),    # Q8_0
    7: (32, 36),    # Q8_1
    8: (256, 84),   # Q2_K
    9: (256, 110),  # Q3_K
    10: (256, 144), # Q4_K
    11: (256, 176), # Q5_K
    12: (256, 210), # Q6_K
    13: (256, 292), # Q8_K
    14: (256, 66),  # IQ2_XXS
    15: (256, 74),  # IQ2_XS
    16: (256, 98),  # IQ3_XXS
    17: (256, 50),  # IQ1_S
    18: (32, 18),   # IQ4_NL
    19: (256, 110), # IQ3_S
    20: (256, 82),  # IQ2_S
    21: (256, 136), # IQ4_XS
    22: (1, 1),     # I8
    23: (1, 2),     # I16
    24: (1, 4),     # I32
    25: (1, 8),     # I64
    26: (1, 8),     # F64
    27: (256, 56),  # IQ1_M
    28: (1, 2),     # BF16
    29: (256, 54),  # TQ1_0
    30: (256, 66),  # TQ2_0
}

_INTERESTING_METADATA_SUFFIXES = (
    "architecture",
    "name",
    "context_length",
    "block_count",
    "embedding_length",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "leading_dense_block_count",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "file_type",
    "parameter_count",
)


class GGUFParseError(Exception):
    """Raised when a GGUF header cannot be parsed safely."""


class _Reader:
    def __init__(self, fh: BinaryIO, size: int):
        self.fh = fh
        self.size = size

    def tell(self) -> int:
        return self.fh.tell()

    def remaining(self) -> int:
        return self.size - self.fh.tell()

    def read_exact(self, n: int, what: str = "bytes") -> bytes:
        if n < 0 or n > self.remaining():
            raise GGUFParseError(
                f"unexpected EOF while reading {what}: need {n} bytes, "
                f"remaining {max(0, self.remaining())}"
            )
        data = self.fh.read(n)
        if data is None or len(data) != n:
            raise GGUFParseError(f"short read while reading {what}")
        return data

    def skip(self, n: int, what: str = "bytes") -> None:
        if n < 0 or n > self.remaining():
            raise GGUFParseError(
                f"unexpected EOF while skipping {what}: need {n} bytes, "
                f"remaining {max(0, self.remaining())}"
            )
        self.fh.seek(n, os.SEEK_CUR)

    def unpack(self, fmt: str, what: str = "value") -> Any:
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read_exact(n, what))[0]

    def read_string(self, what: str = "string", keep: bool = True) -> str:
        length = self.unpack("<Q", f"{what} length")
        if length > self.remaining():
            raise GGUFParseError(
                f"invalid {what} length {length} exceeds remaining {self.remaining()} bytes"
            )
        # Guard against absurd strings (e.g. corrupt headers)
        if length > 256 * 1024 * 1024:
            raise GGUFParseError(f"{what} length {length} is implausibly large")
        if keep:
            raw = self.read_exact(int(length), what)
            return raw.decode("utf-8", errors="replace")
        self.skip(int(length), what)
        return ""

    def skip_array(self, elem_type: int, count: int, what: str) -> None:
        if count < 0 or count > 1_000_000_000:
            raise GGUFParseError(f"invalid array length {count} for {what}")
        if elem_type in _SCALAR_SIZES:
            self.skip(int(count) * _SCALAR_SIZES[elem_type], what)
            return
        if elem_type == GGUF_TYPE_STRING:
            for _ in range(int(count)):
                self.read_string(what, keep=False)
            return
        if elem_type == GGUF_TYPE_ARRAY:
            # Nested arrays are not used by llama.cpp metadata but handle safely.
            for _ in range(int(count)):
                sub_type = self.unpack("<I", f"{what} nested type")
                sub_count = self.unpack("<Q", f"{what} nested count")
                self.skip_array(sub_type, sub_count, what)
            return
        raise GGUFParseError(f"unknown GGUF array element type {elem_type} in {what}")

    def read_value(self, vtype: int, key: str, keep: bool = True) -> Any:
        if vtype in _SCALAR_FORMATS:
            return self.unpack(_SCALAR_FORMATS[vtype], f"metadata {key}")
        if vtype == GGUF_TYPE_STRING:
            return self.read_string(f"metadata {key}", keep=keep)
        if vtype == GGUF_TYPE_ARRAY:
            elem_type = self.unpack("<I", f"metadata {key} array type")
            count = self.unpack("<Q", f"metadata {key} array count")
            if keep:
                # Only small numeric/string arrays are retained; large arrays are skipped.
                if elem_type in _SCALAR_FORMATS and count <= 1024:
                    fmt = _SCALAR_FORMATS[elem_type]
                    vals = [struct.unpack(fmt, self.read_exact(struct.calcsize(fmt)))[0]
                            for _ in range(int(count))]
                    return vals
                if elem_type == GGUF_TYPE_STRING and count <= 64:
                    return [self.read_string(f"metadata {key} element") for _ in range(int(count))]
            self.skip_array(elem_type, count, f"metadata {key} array")
            return None
        raise GGUFParseError(f"unknown GGUF metadata type {vtype} for key {key}")


def _is_expert_tensor(name: str) -> bool:
    lowered = name.lower()
    return (
        "_exps" in lowered
        or ".experts." in lowered
        or ".expert." in lowered
        or lowered.endswith("_exps.weight")
    )


def _tensor_nbytes(dims: list[int], ggml_type: int) -> int | None:
    if not dims or any(d <= 0 for d in dims):
        return None
    nelements = 1
    for d in dims:
        nelements *= int(d)
    spec = GGML_TYPE_SIZES.get(int(ggml_type))
    if spec is None:
        return None
    block_elems, block_bytes = spec
    if nelements % block_elems != 0:
        # Rows can be padded; compute per-row blocks when first dim is not a multiple.
        # Fallback to ceil over total elements only when divisible; otherwise unknown.
        return int((nelements + block_elems - 1) // block_elems) * block_bytes
    return (nelements // block_elems) * block_bytes


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        alignment = 1
    return ((value + alignment - 1) // alignment) * alignment


def inspect_gguf(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a GGUF file and return a JSON-serializable validation report.

    Never raises for missing/corrupt files; returns status and error details instead.
    """
    p = Path(os.path.expanduser(str(path)))
    result: dict[str, Any] = {
        "path": str(p),
        "exists": p.is_file(),
        "size_bytes": None,
        "valid_header": False,
        "metadata_complete": False,
        "tensors_complete": False,
        "header_error": None,
        "version": None,
        "tensor_count": None,
        "kv_count": None,
        "architecture": None,
        "model_name": None,
        "metadata": {},
        "expert_count": None,
        "expert_used_count": None,
        "parameter_count": None,
        "alignment": 32,
        "tensor_count_read": 0,
        "tensor_bytes_total": None,
        "expert_tensor_count": 0,
        "expert_tensor_bytes": None,
        "dense_tensor_bytes": None,
        "unknown_tensor_types": [],
        "data_start": None,
        "required_file_size": None,
        "truncated": None,
        "truncation_detail": None,
        "status": "model_unavailable",
        "reason": None,
        "static_valid": False,
        "loadable_static": False,
        "weights": None,
    }
    if not p.is_file():
        result["reason"] = f"model file not found: {p}"
        return result

    size = p.stat().st_size
    result["size_bytes"] = size
    if size < 8:
        result["reason"] = f"model file too small ({size} bytes) to be GGUF"
        return result

    try:
        with p.open("rb") as fh:
            r = _Reader(fh, size)
            magic = r.read_exact(4, "magic")
            if magic != GGUF_MAGIC:
                result["reason"] = (
                    f"invalid GGUF magic {magic!r} (expected b'GGUF')"
                )
                return result
            version = r.unpack("<I", "version")
            if version not in (2, 3):
                result["reason"] = f"unsupported GGUF version {version}"
                return result
            result["version"] = version
            tensor_count = r.unpack("<Q", "tensor_count")
            kv_count = r.unpack("<Q", "kv_count")
            if tensor_count > 1_000_000 or kv_count > 10_000_000:
                result["reason"] = (
                    f"implausible GGUF counts tensor_count={tensor_count} kv_count={kv_count}"
                )
                return result
            result["tensor_count"] = int(tensor_count)
            result["kv_count"] = int(kv_count)

            metadata: dict[str, Any] = {}
            for i in range(int(kv_count)):
                key = r.read_string(f"metadata key #{i}")
                vtype = r.unpack("<I", f"metadata type for {key}")
                keep = True
                if key != "general.alignment":
                    # Keep compact scalars/small values; skip arrays quickly if not needed.
                    keep = True
                value = r.read_value(vtype, key, keep=keep)
                if value is not None:
                    if key == "general.alignment" or (
                        key.startswith("general.")
                        or key.startswith("tokenizer.")
                        or "." in key
                    ):
                        if not isinstance(value, list) or len(value) <= 64:
                            metadata[key] = value
            result["metadata_complete"] = True

            arch = metadata.get("general.architecture")
            result["architecture"] = arch
            result["model_name"] = metadata.get("general.name")
            result["metadata"] = {
                k: v
                for k, v in metadata.items()
                if any(k.endswith(s) for s in _INTERESTING_METADATA_SUFFIXES)
                and not isinstance(v, list)
            }
            result["metadata"] = {
                **result["metadata"],
                "general.alignment": metadata.get("general.alignment", 32),
            }
            # Include expert counts even when prefix is architecture specific
            for k, v in metadata.items():
                if k.endswith(".expert_count") or k.endswith(".expert_used_count"):
                    result["metadata"][k] = v

            alignment = metadata.get("general.alignment", 32)
            try:
                alignment = int(alignment)
            except Exception:
                alignment = 32
            result["alignment"] = alignment
            result["metadata"]["general.alignment"] = alignment

            if isinstance(arch, str):
                for suffix in ("expert_count", "expert_used_count", "block_count",
                               "context_length", "embedding_length", "leading_dense_block_count"):
                    key = f"{arch}.{suffix}"
                    if key in metadata:
                        result["metadata"][key] = metadata[key]
                result["expert_count"] = (
                    metadata.get(f"{arch}.expert_count")
                    if metadata.get(f"{arch}.expert_count") is not None
                    else metadata.get("expert_count")
                )
                result["expert_used_count"] = (
                    metadata.get(f"{arch}.expert_used_count")
                    if metadata.get(f"{arch}.expert_used_count") is not None
                    else metadata.get("expert_used_count")
                )
            result["parameter_count"] = metadata.get("general.parameter_count")

            tensors: list[dict[str, Any]] = []
            total_bytes = 0
            dense_bytes = 0
            expert_bytes = 0
            unknown_types: set[int] = set()
            max_extent = 0
            tensor_bytes_known = True
            tensor_elems_total = 0
            tensor_elems_dense = 0
            tensor_elems_expert = 0

            for i in range(int(tensor_count)):
                name = r.read_string(f"tensor name #{i}")
                n_dims = r.unpack("<I", f"tensor dims for {name}")
                if n_dims > 8:
                    raise GGUFParseError(f"tensor {name} has implausible n_dims={n_dims}")
                dims = [int(r.unpack("<Q", f"tensor dim for {name}")) for _ in range(int(n_dims))]
                ggml_type = int(r.unpack("<I", f"tensor type for {name}"))
                offset = int(r.unpack("<Q", f"tensor offset for {name}"))
                nelems = 1
                for d in dims:
                    nelems *= max(0, d)
                nbytes = _tensor_nbytes(dims, ggml_type)
                is_expert = _is_expert_tensor(name)
                if nbytes is None:
                    unknown_types.add(ggml_type)
                    tensor_bytes_known = False
                else:
                    total_bytes += nbytes
                    if is_expert:
                        expert_bytes += nbytes
                    else:
                        dense_bytes += nbytes
                    max_extent = max(max_extent, offset + nbytes)
                tensor_elems_total += nelems
                if is_expert:
                    tensor_elems_expert += nelems
                else:
                    tensor_elems_dense += nelems
                if is_expert:
                    result["expert_tensor_count"] += 1
                tensors.append({
                    "name": name,
                    "dims": dims,
                    "type": ggml_type,
                    "offset": offset,
                    "nbytes": nbytes,
                    "is_expert": is_expert,
                })

            result["tensors_complete"] = True
            result["tensor_count_read"] = len(tensors)
            result["unknown_tensor_types"] = sorted(unknown_types)
            data_start = _align_up(r.tell(), alignment)
            result["data_start"] = data_start
            if tensor_bytes_known:
                result["tensor_bytes_total"] = total_bytes
                result["dense_tensor_bytes"] = dense_bytes
                result["expert_tensor_bytes"] = expert_bytes
                required = data_start + max_extent
                result["required_file_size"] = required
                result["truncated"] = size < required
                if result["truncated"]:
                    result["truncation_detail"] = {
                        "expected_min_bytes": required,
                        "actual_bytes": size,
                        "missing_bytes": required - size,
                    }
            else:
                result["truncated"] = None
                result["tensor_bytes_total"] = None

            result["valid_header"] = True

            # Weight estimate: dense active == total; MoE uses expert_used/expert_count.
            weights = _compute_weights(
                architecture=arch,
                file_size=size,
                result=result,
                tensor_elems_total=tensor_elems_total,
                tensor_elems_dense=tensor_elems_dense,
                tensor_elems_expert=tensor_elems_expert,
                tensor_bytes_known=tensor_bytes_known,
            )
            result["weights"] = weights

            if result["truncated"]:
                td = result["truncation_detail"]
                result["reason"] = (
                    f"truncated_gguf: file has {td['actual_bytes']} bytes, "
                    f"expected at least {td['expected_min_bytes']} bytes "
                    f"(missing {td['missing_bytes']})"
                )
                result["status"] = "model_unavailable"
                result["static_valid"] = False
                mask_models = p.name
                del mask_models
            elif tensor_bytes_known and not unknown_types:
                result["status"] = "static_ok"
                result["static_valid"] = True
                result["loadable_static"] = True
            else:
                # Unknown tensor type means size check is incomplete; allow server load check to decide.
                result["status"] = "static_incomplete"
                result["static_valid"] = False
                result["reason"] = (
                    f"unknown ggml tensor types {sorted(unknown_types)} prevent exact extent validation"
                )
            return result
    except GGUFParseError as exc:
        result["header_error"] = str(exc)
        result["reason"] = f"invalid_or_truncated_gguf_header: {exc}"
        result["status"] = "model_unavailable"
        return result
    except OSError as exc:
        result["header_error"] = str(exc)
        result["reason"] = f"io_error_reading_gguf: {exc}"
        result["status"] = "model_unavailable"
        return result


def _compute_weights(
    architecture: str | None,
    file_size: int,
    result: dict[str, Any],
    tensor_elems_total: int,
    tensor_elems_dense: int,
    tensor_elems_expert: int,
    tensor_bytes_known: bool,
) -> dict[str, Any]:
    arch = architecture if isinstance(architecture, str) else ""
    expert_count = result.get("expert_count")
    expert_used = result.get("expert_used_count")
    try:
        expert_count = int(expert_count) if expert_count is not None else None
    except Exception:
        expert_count = None
    try:
        expert_used = int(expert_used) if expert_used is not None else None
    except Exception:
        expert_used = None

    total_bytes = int(file_size)
    total_gb = total_bytes / 1e9

    is_moe = (expert_count is not None and expert_count > 1) or result["expert_tensor_count"] > 0
    if not is_moe:
        return {
            "model_type": "dense",
            "total_bytes": total_bytes,
            "active_bytes": total_bytes,
            "total_gb": total_gb,
            "active_gb": total_gb,
            "active_fraction": 1.0,
            "active_source": "file_size_dense",
            "expert_count": expert_count,
            "expert_used_count": expert_used,
        }

    source = None
    active_bytes: int | None = None
    if (
        tensor_bytes_known
        and result.get("dense_tensor_bytes") is not None
        and result.get("expert_tensor_bytes") is not None
        and expert_count
        and expert_used is not None
        and 0 < expert_used <= expert_count
    ):
        dense_b = int(result["dense_tensor_bytes"])
        expert_b = int(result["expert_tensor_bytes"])
        active_weights = dense_b + int(round(expert_b * (expert_used / expert_count)))
        # Add metadata/file delta proportionally? Use exact tensor bytes for weights.
        active_bytes = int(round(active_weights))
        source = "gguf_tensor_bytes_with_expert_used_ratio"
        # active_bytes should not exceed file size
        if active_bytes > total_bytes:
            active_bytes = total_bytes
    elif (
        expert_count
        and expert_used is not None
        and 0 < expert_used <= expert_count
        and tensor_elems_total > 0
        and (tensor_elems_dense + tensor_elems_expert) > 0
    ):
        frac = (tensor_elems_dense + tensor_elems_expert * (expert_used / expert_count)) / float(
            tensor_elems_total
        )
        active_bytes = int(round(total_bytes * frac))
        source = "file_size_with_tensor_element_expert_ratio"
    if active_bytes is None:
        # No reliable MoE metadata: do not fabricate active weight; report None.
        return {
            "model_type": "moe",
            "total_bytes": total_bytes,
            "active_bytes": None,
            "total_gb": total_gb,
            "active_gb": None,
            "active_fraction": None,
            "active_source": "unavailable_missing_expert_metadata",
            "expert_count": expert_count,
            "expert_used_count": expert_used,
        }
    return {
        "model_type": "moe",
        "total_bytes": total_bytes,
        "active_bytes": active_bytes,
        "total_gb": total_gb,
        "active_gb": active_bytes / 1e9,
        "active_fraction": active_bytes / total_bytes if total_bytes else None,
        "active_source": source,
        "expert_count": expert_count,
        "expert_used_count": expert_used,
    }


def model_static_availability(
    path: str | os.PathLike[str],
    min_bytes: int = 0,
) -> dict[str, Any]:
    """Return a compact availability report consumed by preflight and runners."""
    info = inspect_gguf(path)
    available = bool(info.get("static_valid"))
    reason = info.get("reason")
    if info.get("exists") and info.get("size_bytes") is not None and min_bytes > 0:
        if int(info["size_bytes"]) < int(min_bytes):
            available = False
            reason = (
                f"model file implausibly small: {info['size_bytes']} bytes "
                f"< min_model_bytes {min_bytes}"
            )
            info["status"] = "model_unavailable"
            info["static_valid"] = False
            info["loadable_static"] = False
    elif info.get("status") == "static_incomplete":
        # Cannot verify completeness statically; server dry-load may still succeed.
        available = True
        reason = info.get("reason")
    info["available_static"] = available
    if not available and not reason:
        reason = "static validation failed"
    info["unavailable_reason"] = None if available else reason
    return info


# ---------------------------------------------------------------------------
# Synthetic GGUF writer (test/mock assets only; never used for real models)
# ---------------------------------------------------------------------------

def _encode_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_kv(key: str, value: Any) -> bytes:
    out = _encode_string(key)
    if isinstance(value, bool):
        return out + struct.pack("<IB?", GGUF_TYPE_BOOL, int(value))
    if isinstance(value, int):
        if 0 <= value < 2**32:
            return out + struct.pack("<II", GGUF_TYPE_UINT32, value)
        if value >= 0:
            return out + struct.pack("<IQ", GGUF_TYPE_UINT64, value)
        return out + struct.pack("<Ii", GGUF_TYPE_INT32, value)
    if isinstance(value, float):
        return out + struct.pack("<If", GGUF_TYPE_FLOAT32, value)
    if isinstance(value, str):
        return out + struct.pack("<I", GGUF_TYPE_STRING) + _encode_string(value)
    raise TypeError(f"unsupported synthetic metadata type for {key}: {type(value)}")


def build_synthetic_gguf_bytes(
    metadata_kvs: list[tuple[str, Any]] | dict[str, Any],
    tensors: list[tuple[str, list[int], int]],
    tensor_data: list[bytes] | None = None,
    alignment: int = 32,
) -> bytes:
    """Build a minimal valid GGUF v3 file in memory.

    tensors: list of (name, dims, ggml_type). If tensor_data is omitted, zero bytes
    of the exact expected size are written for each tensor.
    """
    if isinstance(metadata_kvs, dict):
        metadata_kvs = list(metadata_kvs.items())
    items = list(metadata_kvs)
    if not any(k == "general.alignment" for k, _ in items):
        items.append(("general.alignment", alignment))
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", 3, len(tensors), len(items))
    for key, value in items:
        header += _encode_kv(key, value)

    tensor_infos = bytearray()
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for idx, (name, dims, ggml_type) in enumerate(tensors):
        nbytes = _tensor_nbytes(dims, ggml_type)
        if nbytes is None:
            raise ValueError(f"cannot compute synthetic tensor size for {name} type {ggml_type}")
        offsets.append((cursor, nbytes))
        tensor_infos += _encode_string(name)
        tensor_infos += struct.pack("<I", len(dims))
        for d in dims:
            tensor_infos += struct.pack("<Q", int(d))
        tensor_infos += struct.pack("<IQ", ggml_type, cursor)
        cursor = _align_up(cursor + nbytes, alignment)

    data_start = _align_up(len(header) + len(tensor_infos), alignment)
    out = bytearray(header)
    out += tensor_infos
    out += b"\x00" * (data_start - len(out))
    out += b"\x00" * cursor
    for idx, (offset, nbytes) in enumerate(offsets):
        if tensor_data is not None and idx < len(tensor_data) and tensor_data[idx] is not None:
            chunk = tensor_data[idx]
            if len(chunk) > nbytes:
                raise ValueError(f"tensor data too long for tensor {tensors[idx][0]}")
            out[data_start + offset:data_start + offset + len(chunk)] = chunk
    return bytes(out)
