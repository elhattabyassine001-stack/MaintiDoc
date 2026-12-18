r"""Losslessly un-fuse Qwen 3.5 GGUF headers for Ollama 0.35.x compatibility.

Upstream llama.cpp merges shared-input Qwen 3.5 weights (`attn_qkv` + `attn_gate` ->
`attn_qkv_gate`, `ssm_beta` + `ssm_alpha` -> `ssm_beta_alpha`) and may emit a trailing
Multi-Token Prediction (`nextn`) block (`blk.32.*`). Because both merged pairs are simple
row concatenations along `ne1` whose split offsets align on 32-byte boundaries when `ne0`
is a multiple of 256, rewriting only the GGUF v3 header table splits them losslessly in ~4s.
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path
from typing import BinaryIO

_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}

_GGML_TYPE_SPECS: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    30: (1, 2),     # BF16
}


def ggml_row_bytes(ne0: int, ttype: int) -> int:
    """Return byte size of a single row of length `ne0` for a supported GGML tensor type."""
    if ttype not in _GGML_TYPE_SPECS:
        raise ValueError(f"Unsupported GGML tensor type for splitting: {ttype}")
    block_size, type_bytes = _GGML_TYPE_SPECS[ttype]
    if ne0 % block_size != 0:
        raise ValueError(f"Row width ne0={ne0} is not divisible by block size {block_size} for type {ttype}")
    return (ne0 // block_size) * type_bytes


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def _read_gguf_str(fh: BinaryIO) -> tuple[bytes, str]:
    raw_len = fh.read(8)
    if len(raw_len) != 8:
        raise EOFError("Unexpected EOF reading GGUF string length")
    length = struct.unpack("<Q", raw_len)[0]
    raw_bytes = fh.read(length)
    if len(raw_bytes) != length:
        raise EOFError("Unexpected EOF reading GGUF string payload")
    return raw_len + raw_bytes, raw_bytes.decode("utf-8", "replace")


def _skip_gguf_value(fh: BinaryIO, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        if len(fh.read(size)) != size:
            raise EOFError("Unexpected EOF reading GGUF scalar")
        return
    if vtype == 8:
        _read_gguf_str(fh)
        return
    if vtype == 9:
        hdr = fh.read(12)
        if len(hdr) != 12:
            raise EOFError("Unexpected EOF reading GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in _GGUF_SCALAR_SIZES:
            total = _GGUF_SCALAR_SIZES[elem_type] * count
            fh.seek(total, os.SEEK_CUR)
            return
        for _ in range(count):
            _skip_gguf_value(fh, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _encode_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def patch_gguf_for_ollama(
    src_path: Path,
    dst_path: Path | None = None,
    *,
    alias_output_weight: bool = False,
) -> dict[str, int]:
    """Rewrite GGUF header metadata and tensor table for Ollama compatibility."""
    in_place = dst_path is None or dst_path.resolve() == src_path.resolve()
    out_path = src_path.with_suffix(".gguf.tmp") if in_place else dst_path

    try:
        with src_path.open("rb") as fin:
            if fin.read(4) != b"GGUF":
                raise ValueError(f"{src_path} is not a valid GGUF file")
            version, orig_n_tensors, orig_n_kv = struct.unpack("<IQQ", fin.read(20))
            if version != 3:
                raise ValueError(f"Unsupported GGUF version {version} (expected 3)")

            align = 32
            ssm_inner_size = 4096
            block_count: int | None = None
            kv_entries: list[tuple[str, bytes, int, bytes]] = []

            for _ in range(orig_n_kv):
                raw_key, key = _read_gguf_str(fin)
                vtype = struct.unpack("<I", fin.read(4))[0]
                val_start = fin.tell()
                _skip_gguf_value(fin, vtype)
                val_end = fin.tell()
                fin.seek(val_start)
                raw_val = fin.read(val_end - val_start)

                if key == "general.alignment" and vtype == 4:
                    align = struct.unpack("<I", raw_val)[0]
                elif key == "qwen35.ssm.inner_size" and vtype == 4:
                    ssm_inner_size = struct.unpack("<I", raw_val)[0]
                elif key == "qwen35.block_count" and vtype == 4:
                    block_count = struct.unpack("<I", raw_val)[0]

                kv_entries.append((key, raw_key, vtype, raw_val))

            orig_tensors: list[tuple[str, list[int], int, int]] = []
            for _ in range(orig_n_tensors):
                _, name = _read_gguf_str(fin)
                ndims = struct.unpack("<I", fin.read(4))[0]
                dims = list(struct.unpack(f"<{ndims}Q", fin.read(8 * ndims)))
                ttype, offset = struct.unpack("<IQ", fin.read(12))
                orig_tensors.append((name, dims, ttype, offset))

            orig_header_end = fin.tell()
            orig_data_start = _align_up(orig_header_end, align)

        drop_block_prefix: str | None = None
        new_block_count = block_count
        if block_count is not None and block_count > 1:
            last_prefix = f"blk.{block_count - 1}."
            if any(name.startswith(f"{last_prefix}nextn.") for name, _, _, _ in orig_tensors):
                drop_block_prefix = last_prefix
                new_block_count = block_count - 1

        new_kv_entries: list[tuple[bytes, int, bytes]] = []
        for key, raw_key, vtype, raw_val in kv_entries:
            if key == "qwen35.nextn_predict_layers":
                continue
            if key == "qwen35.block_count" and new_block_count is not None and new_block_count != block_count:
                raw_val = struct.pack("<I", new_block_count)
            if key == "qwen35.attention.recurrent_layers" and vtype == 9 and new_block_count is not None:
                elem_type, arr_len = struct.unpack("<IQ", raw_val[:12])
                if arr_len > new_block_count and elem_type in _GGUF_SCALAR_SIZES:
                    elem_sz = _GGUF_SCALAR_SIZES[elem_type]
                    raw_val = struct.pack("<IQ", elem_type, new_block_count) + raw_val[12 : 12 + new_block_count * elem_sz]
            new_kv_entries.append((raw_key, vtype, raw_val))

        new_tensors: list[tuple[str, list[int], int, int]] = []
        split_qkv_count = 0
        split_ba_count = 0
        dropped_nextn_count = 0
        has_output_weight = any(name == "output.weight" for name, _, _, _ in orig_tensors)
        token_embd: tuple[list[int], int, int] | None = None

        for name, dims, ttype, offset in orig_tensors:
            if drop_block_prefix and name.startswith(drop_block_prefix):
                dropped_nextn_count += 1
                continue

            if name == "token_embd.weight":
                token_embd = (dims, ttype, offset)

            if name.endswith(".attn_qkv_gate.weight"):
                if len(dims) != 2 or dims[1] <= ssm_inner_size:
                    raise ValueError(f"Unexpected dims for {name}: {dims}")
                ne0, ne1 = dims
                gate_rows = ssm_inner_size
                qkv_rows = ne1 - gate_rows
                split_bytes = qkv_rows * ggml_row_bytes(ne0, ttype)
                if split_bytes % align != 0:
                    raise ValueError(f"Unaligned split_bytes={split_bytes} for {name} (align={align})")
                prefix = name[: -len("attn_qkv_gate.weight")]
                new_tensors.append((f"{prefix}attn_qkv.weight", [ne0, qkv_rows], ttype, offset))
                new_tensors.append((f"{prefix}attn_gate.weight", [ne0, gate_rows], ttype, offset + split_bytes))
                split_qkv_count += 1
                continue

            if name.endswith(".ssm_beta_alpha.weight"):
                if len(dims) != 2 or dims[1] % 2 != 0:
                    raise ValueError(f"Unexpected dims for {name}: {dims}")
                ne0, ne1 = dims
                half = ne1 // 2
                split_bytes = half * ggml_row_bytes(ne0, ttype)
                if split_bytes % align != 0:
                    raise ValueError(f"Unaligned split_bytes={split_bytes} for {name} (align={align})")
                prefix = name[: -len("ssm_beta_alpha.weight")]
                new_tensors.append((f"{prefix}ssm_beta.weight", [ne0, half], ttype, offset))
                new_tensors.append((f"{prefix}ssm_alpha.weight", [ne0, half], ttype, offset + split_bytes))
                split_ba_count += 1
                continue

            new_tensors.append((name, dims, ttype, offset))

        aliased_output = 0
        if alias_output_weight and not has_output_weight and token_embd is not None:
            new_tensors.append(("output.weight", token_embd[0], token_embd[1], token_embd[2]))
            aliased_output = 1

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with src_path.open("rb") as fin, out_path.open("wb") as fout:
            fout.write(b"GGUF")
            fout.write(struct.pack("<IQQ", version, len(new_tensors), len(new_kv_entries)))
            for raw_key, vtype, raw_val in new_kv_entries:
                fout.write(raw_key)
                fout.write(struct.pack("<I", vtype))
                fout.write(raw_val)
            for name, dims, ttype, offset in new_tensors:
                fout.write(_encode_gguf_str(name))
                fout.write(struct.pack("<I", len(dims)))
                fout.write(struct.pack(f"<{len(dims)}Q", *dims))
                fout.write(struct.pack("<IQ", ttype, offset))

            new_header_end = fout.tell()
            new_data_start = _align_up(new_header_end, align)
            if new_data_start > new_header_end:
                fout.write(b"\x00" * (new_data_start - new_header_end))

            fin.seek(orig_data_start)
            buf_size = 64 * 1024 * 1024
            while True:
                chunk = fin.read(buf_size)
                if not chunk:
                    break
                fout.write(chunk)

        if in_place:
            os.replace(out_path, src_path)
    except Exception:
        if in_place and out_path.exists():
            out_path.unlink(missing_ok=True)
        raise

    return {
        "orig_tensors": orig_n_tensors,
        "new_tensors": len(new_tensors),
        "split_qkv_gate": split_qkv_count,
        "split_ssm_beta_alpha": split_ba_count,
        "dropped_nextn_tensors": dropped_nextn_count,
        "aliased_output_weight": aliased_output,
        "new_block_count": int(new_block_count or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Unsloth Qwen 3.5 GGUF headers for Ollama compatibility.")
    parser.add_argument("gguf_path", type=Path, help="Input GGUF path.")
    parser.add_argument("--out", type=Path, default=None, help="Output path (omit with --in-place).")
    parser.add_argument("--in-place", action="store_true", help="Atomically replace input GGUF file in place.")
    parser.add_argument(
        "--alias-output-weight",
        action="store_true",
        help="Add an output.weight tensor entry aliasing token_embd.weight if absent.",
    )
    args = parser.parse_args()
    if not args.in_place and args.out is None:
        parser.error("Specify --out <path> or --in-place")
    stats = patch_gguf_for_ollama(
        args.gguf_path,
        None if args.in_place else args.out,
        alias_output_weight=args.alias_output_weight,
    )
    print(stats)


if __name__ == "__main__":
    main()
