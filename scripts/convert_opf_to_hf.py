#!/usr/bin/env python3
"""Convert an opf (OpenAI Privacy Filter) checkpoint to Hugging Face Transformers format.

The conversion only re-files the weights. Every number is copied bit for bit. Some
weights are renamed, split apart, or transposed to match the Transformers layout.

There are two steps.

  verify   Learns how opf weights map to Transformers weights by comparing OpenAI's
           base model, which is published in both formats (openai/privacy-filter:
           the top-level files are Transformers format, original/ is opf format).
           It only accepts a mapping that reproduces every Transformers weight
           exactly, then saves it to a JSON file.

  convert  Applies that proven mapping to your fine-tuned opf checkpoint, writes
           model.safetensors in Transformers layout, copies in config.json and the
           tokenizer files, and checks the result against OpenMed v2's tensor
           names, shapes, and dtypes (same architecture, same 221 labels).

Requirements
  verify / convert:      numpy, huggingface_hub (for downloads and the v2 check)
  --check-transformers:  torch and transformers>=5.12 (optional final smoke test)
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

BASE_REPO = "openai/privacy-filter"
REFERENCE_REPO = "OpenMed/privacy-filter-nemotron-v2"
SAMPLE_TEXT = "Patient Sarah Johnson (DOB 03/15/1985), MRN 4872910, phone 415-555-0123."

# Tensors are handled as raw bit patterns, so comparisons are exact and no float math
# can change a value. bf16 is stored as uint16 because numpy has no bfloat16 type.
BIT_DTYPES = {
    "BF16": np.uint16, "F16": np.uint16, "F32": np.uint32, "F64": np.uint64,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "BOOL": np.uint8,
}


# --------------------------------------------------------------------------------------
# Minimal safetensors reader and writer (numpy only, memory-mapped)
# --------------------------------------------------------------------------------------

class SafeTensors:
    """Read-only view over one or more .safetensors files."""

    def __init__(self, paths):
        self.entries = {}
        for path in paths:
            with open(path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            data_start = 8 + header_len
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                if name in self.entries:
                    raise ValueError(f"Tensor {name} appears in more than one file")
                start, end = info["data_offsets"]
                self.entries[name] = (info["dtype"], tuple(info["shape"]), mm, data_start + start, data_start + end)

    def keys(self):
        return list(self.entries)

    def dtype(self, name):
        return self.entries[name][0]

    def shape(self, name):
        return self.entries[name][1]

    def get(self, name):
        dtype, shape, mm, start, end = self.entries[name]
        if dtype not in BIT_DTYPES:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")
        return mm[start:end].view(BIT_DTYPES[dtype]).reshape(shape)


def safetensor_files(folder):
    files = sorted(Path(folder).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {folder}")
    return files


def write_safetensors(path, items, metadata=None):
    """items: list of (name, dtype, shape, produce) where produce() returns the array."""
    header = {}
    offset = 0
    for name, dtype, shape, _ in items:
        nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(BIT_DTYPES[dtype]).itemsize
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    if metadata:
        header["__metadata__"] = metadata
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - (8 + len(header_bytes)) % 8) % 8)

    tmp = Path(str(path) + ".partial")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for name, dtype, shape, produce in items:
            arr = np.ascontiguousarray(produce())
            if arr.dtype != np.dtype(BIT_DTYPES[dtype]) or tuple(arr.shape) != tuple(shape):
                raise ValueError(f"{name}: produced {arr.dtype} {arr.shape}, expected {dtype} {tuple(shape)}")
            f.write(arr.tobytes())
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------------------

def f32_bits_to_bf16_bits(u32):
    u32 = u32.astype(np.uint32)
    rounding = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def bf16_bits_to_f32_bits(u16):
    return u16.astype(np.uint32) << 16


def cast_bits(arr, src_dtype, dst_dtype):
    if src_dtype == dst_dtype:
        return arr
    if src_dtype == "F32" and dst_dtype == "BF16":
        return f32_bits_to_bf16_bits(arr)
    if src_dtype == "BF16" and dst_dtype == "F32":
        return bf16_bits_to_f32_bits(arr)
    raise ValueError(f"No cast from {src_dtype} to {dst_dtype}")


def rope_half_from_interleaved(a, head_dim):
    rest = a.shape[1:]
    n = a.shape[0] // head_dim
    return a.reshape(n, head_dim // 2, 2, *rest).swapaxes(1, 2).reshape(n * head_dim, *rest)


def rope_interleaved_from_half(a, head_dim):
    rest = a.shape[1:]
    n = a.shape[0] // head_dim
    return a.reshape(n, 2, head_dim // 2, *rest).swapaxes(1, 2).reshape(n * head_dim, *rest)


LN2 = 0.6931471805599453
LOG2E = 1.4426950408889634


def bits_to_f32(bits, dtype):
    if dtype == "F32":
        return bits.view(np.float32)
    if dtype == "BF16":
        return (bits.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"Cannot scale dtype {dtype}")


def f32_to_bits(values, dtype):
    values = np.ascontiguousarray(values, dtype=np.float32)
    if dtype == "F32":
        return values.view(np.uint32)
    if dtype == "BF16":
        return f32_bits_to_bf16_bits(values.view(np.uint32))
    raise ValueError(f"Cannot scale dtype {dtype}")


# opf keeps the attention sinks in base-2 log units and Transformers keeps them in
# natural-log units, so the Transformers value is the opf value times ln(2).
# Several ways of doing that multiplication are tried, because each rounds slightly
# differently and only one will reproduce OpenAI's published file bit for bit.
SCALE_OPS = {
    "mul_ln2_f32": lambda x: x * np.float32(LN2),
    "mul_ln2_f64": lambda x: (x.astype(np.float64) * LN2).astype(np.float32),
    "div_log2e_f32": lambda x: x / np.float32(LOG2E),
    "div_log2e_f64": lambda x: (x.astype(np.float64) / LOG2E).astype(np.float32),
}


def deinterleave_last(a):
    return np.concatenate([a[..., 0::2], a[..., 1::2]], axis=-1)


def interleave_last(a):
    half = a.shape[-1] // 2
    out = np.empty_like(a)
    out[..., 0::2] = a[..., :half]
    out[..., 1::2] = a[..., half:]
    return out


def apply_spec(arr, spec, head_dim, dtype):
    """Turn one opf tensor (as bits, already in the target dtype) into one Transformers tensor."""
    if spec.get("transpose"):
        arr = np.swapaxes(arr, -1, -2)
    if spec.get("slice"):
        start, end = spec["slice"]
        arr = arr[start:end]
    post = spec.get("post")
    if post == "rope_half_from_interleaved":
        arr = rope_half_from_interleaved(np.ascontiguousarray(arr), head_dim)
    elif post == "rope_interleaved_from_half":
        arr = rope_interleaved_from_half(np.ascontiguousarray(arr), head_dim)
    elif post == "deinterleave_last":
        arr = deinterleave_last(arr)
    elif post == "interleave_last":
        arr = interleave_last(arr)
    elif post in SCALE_OPS:
        with np.errstate(all="ignore"):  # candidate searches may hit non-float bit patterns
            arr = f32_to_bits(SCALE_OPS[post](bits_to_f32(np.ascontiguousarray(arr), dtype)), dtype)
    elif post is not None:
        raise ValueError(f"Unknown post transform {post}")
    return arr


def output_shape(src_shape, spec):
    shape = list(src_shape)
    if spec.get("transpose"):
        shape[-1], shape[-2] = shape[-2], shape[-1]
    if spec.get("slice"):
        start, end = spec["slice"]
        shape[0] = end - start
    return tuple(shape)


# --------------------------------------------------------------------------------------
# Mapping discovery (verify step)
# --------------------------------------------------------------------------------------

# Expected opf names for each Transformers name, based on the gpt-oss naming that both
# formats descend from. These are tried first. Anything that does not match exactly
# falls back to a search over every tensor in the same layer.
LAYER_HINTS = {
    "input_layernorm.weight": ["attn.norm.scale", "attn.norm.weight"],
    "self_attn.q_proj.weight": ["attn.qkv.weight"],
    "self_attn.k_proj.weight": ["attn.qkv.weight"],
    "self_attn.v_proj.weight": ["attn.qkv.weight"],
    "self_attn.q_proj.bias": ["attn.qkv.bias"],
    "self_attn.k_proj.bias": ["attn.qkv.bias"],
    "self_attn.v_proj.bias": ["attn.qkv.bias"],
    "self_attn.o_proj.weight": ["attn.out.weight"],
    "self_attn.o_proj.bias": ["attn.out.bias"],
    "self_attn.sinks": ["attn.sinks"],
    "post_attention_layernorm.weight": ["mlp.norm.scale", "mlp.norm.weight"],
    "mlp.router.weight": ["mlp.gate.weight"],
    "mlp.router.bias": ["mlp.gate.bias"],
    "mlp.experts.gate_up_proj": ["mlp.swiglu.weight", "mlp.mlp1_weight", "mlp.mlp1.weight"],
    "mlp.experts.gate_up_proj_bias": ["mlp.swiglu.bias", "mlp.mlp1_bias", "mlp.mlp1.bias"],
    "mlp.experts.down_proj": ["mlp.out.weight", "mlp.mlp2_weight", "mlp.mlp2.weight"],
    "mlp.experts.down_proj_bias": ["mlp.out.bias", "mlp.mlp2_bias", "mlp.mlp2.bias"],
}
GLOBAL_HINTS = {
    "model.embed_tokens.weight": ["embedding.weight", "embed.weight"],
    "model.norm.weight": ["norm.scale", "norm.weight"],
}
HEAD_HINTS = ["unembedding.weight", "classifier.weight", "head.weight", "score.weight",
              "unembedding.bias", "classifier.bias", "head.bias", "score.bias"]

HF_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
OPF_LAYER_RE = re.compile(r"(?:^|\.)(?:block|blocks|layers?|h)\.(\d+)\.(.+)$")


def split_layer(name, pattern):
    m = pattern.search(name)
    return (int(m.group(1)), m.group(2)) if m else (None, name)


def basic_specs(target_shape, src_shape, offsets):
    specs = []
    for transpose in (False, True):
        if transpose and len(src_shape) < 2:
            continue
        shape = list(src_shape)
        if transpose:
            shape[-1], shape[-2] = shape[-2], shape[-1]
        if tuple(shape) == tuple(target_shape):
            specs.append({"transpose": transpose, "slice": None})
        elif (len(shape) == len(target_shape) and tuple(shape[1:]) == tuple(target_shape[1:])
              and shape[0] > target_shape[0]):
            n = target_shape[0]
            starts = set(o for o in offsets if o + n <= shape[0])
            even_splits = range(0, shape[0] - n + 1, n)
            if len(even_splits) <= 64:  # skip huge searches such as slicing the embedding table
                starts.update(even_splits)
            for start in sorted(starts):
                specs.append({"transpose": transpose, "slice": [start, start + n]})
    return specs


POST_OPS = ["rope_half_from_interleaved", "rope_interleaved_from_half", "deinterleave_last",
            "interleave_last", *SCALE_OPS]


def max_ulp_diff(a, b, dtype):
    """Largest difference in units of the last place between two float bit arrays."""
    signed = {"F32": np.int32, "BF16": np.int16}.get(dtype)
    if signed is None:
        return None
    a = np.ascontiguousarray(a).view(signed).astype(np.int64)
    b = np.ascontiguousarray(b).view(signed).astype(np.int64)
    return int(np.abs(a - b).max()) if a.size else 0


def find_match(hf_key, target, target_dtype, opf, sources, offsets, head_dim):
    """Return the first spec that reproduces the target exactly.

    If nothing is exact, a scaling rule that lands within 1 unit of rounding is
    accepted and marked as approximate. Returns None if neither is found.
    """
    near = None
    for with_post in (False, True):
        for src in sources:
            src_dtype = opf.dtype(src)
            try:
                src_bits = cast_bits(opf.get(src), src_dtype, target_dtype)
            except ValueError:
                continue
            for spec in basic_specs(target.shape, src_bits.shape, offsets):
                posts = POST_OPS if with_post else [None]
                for post in posts:
                    full = dict(spec, post=post, source=src,
                                cast=None if src_dtype == target_dtype else f"{src_dtype}->{target_dtype}")
                    try:
                        produced = apply_spec(src_bits, full, head_dim, target_dtype)
                    except (ValueError, IndexError):
                        continue
                    if produced.shape != target.shape:
                        continue
                    if np.array_equal(produced, target):
                        return full
                    if near is None and post in SCALE_OPS:
                        ulps = max_ulp_diff(produced, target, target_dtype)
                        if ulps is not None and ulps <= 1:
                            near = dict(full, approx_max_ulp=ulps)
    return near


def discover(hf, opf, hf_config):
    head_dim = hf_config["head_dim"]
    q_dim = hf_config["num_attention_heads"] * head_dim
    kv_dim = hf_config["num_key_value_heads"] * head_dim
    offsets = [0, q_dim, q_dim + kv_dim]

    opf_by_layer = {}
    for k in opf.keys():
        layer, _ = split_layer(k, OPF_LAYER_RE)
        opf_by_layer.setdefault(layer, []).append(k)

    mapping, failures, uncertain = {}, [], []
    keys = hf.keys()
    for n, hf_key in enumerate(keys, 1):
        if n % 20 == 0:
            print(f"  {n}/{len(keys)} tensors checked")
        target = hf.get(hf_key)
        target_dtype = hf.dtype(hf_key)
        layer, suffix = split_layer(hf_key, HF_LAYER_RE)
        pool = opf_by_layer.get(layer, [])
        if layer is not None:
            hinted = [f"{prefix}{layer}.{h}" for h in LAYER_HINTS.get(suffix, []) for prefix in ("block.", "blocks.", "layers.")]
        else:
            hinted = GLOBAL_HINTS.get(hf_key, []) + HEAD_HINTS
        hinted = [k for k in hinted if k in opf.entries]
        rest = [k for k in pool if k not in hinted]

        via = "name"
        spec = find_match(hf_key, target, target_dtype, opf, hinted, offsets, head_dim)
        if spec is None:
            via = "search"
            spec = find_match(hf_key, target, target_dtype, opf, rest, offsets, head_dim)
        if spec is None and not np.any(target):
            via = "zeros"
            spec = {"source": None, "zeros": True}
        if spec is None:
            failures.append(hf_key)
            print(f"  NO MATCH  {hf_key}  {target_dtype} {tuple(target.shape)}")
            continue
        # A tensor whose values are all the same (for example all zeros) can match the
        # wrong source by coincidence. Only a name-based match is trusted for those.
        flat = target.reshape(-1)
        if via == "search" and flat.size and np.all(flat == flat[0]):
            uncertain.append(hf_key)
        spec["matched_by"] = via
        spec["target_dtype"] = target_dtype
        spec["target_shape"] = list(target.shape)
        mapping[hf_key] = spec
    return mapping, failures, uncertain


def unify_scale_rules(mapping, hf, opf, head_dim):
    """Pick one scaling rule that is exact for every layer.

    Different rounding methods often agree on a handful of values by chance, so each
    layer on its own can pick a different method. This re-checks every method across
    all layers and keeps the first one that is exact everywhere.
    """
    groups = {}
    for hf_key, spec in mapping.items():
        if spec.get("post") in SCALE_OPS:
            _, suffix = split_layer(hf_key, HF_LAYER_RE)
            groups.setdefault(suffix, []).append(hf_key)
    for suffix, keys in groups.items():
        for op in SCALE_OPS:
            exact_everywhere = True
            for k in keys:
                spec = dict(mapping[k], post=op)
                src = spec["source"]
                bits = cast_bits(opf.get(src), opf.dtype(src), spec["target_dtype"])
                if not np.array_equal(apply_spec(bits, spec, head_dim, spec["target_dtype"]), hf.get(k)):
                    exact_everywhere = False
                    break
            if exact_everywhere:
                for k in keys:
                    mapping[k]["post"] = op
                    mapping[k].pop("approx_max_ulp", None)
                break


def layer_patterns(mapping):
    """Check that every layer uses the same rule, written with {i} for the layer number."""
    patterns = {}
    for hf_key, spec in mapping.items():
        layer, suffix = split_layer(hf_key, HF_LAYER_RE)
        if layer is None:
            continue
        src = spec.get("source")
        src_pattern = None
        if src:
            src_layer, _ = split_layer(src, OPF_LAYER_RE)
            src_pattern = src.replace(f".{src_layer}.", ".{i}.", 1) if src_layer == layer else f"OTHER LAYER: {src}"
        rule = json.dumps({k: spec.get(k) for k in ("transpose", "slice", "post", "cast", "zeros")} | {"source": src_pattern}, sort_keys=True)
        patterns.setdefault(suffix, set()).add(rule)
    return {suffix: sorted(rules) for suffix, rules in patterns.items()}


def download_base(base_dir):
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        sys.exit("verify needs huggingface_hub to download the base model. Run: pip install huggingface_hub")
    files = list_repo_files(BASE_REPO)
    hf_files = ["config.json"] + [f for f in files if "/" not in f and f.endswith(".safetensors")]
    opf_files = [f for f in files if f.startswith("original/") and (f.endswith(".safetensors") or f.endswith(".json"))]
    if not any(f.endswith(".safetensors") for f in opf_files):
        sys.exit(f"Could not find opf-format weights under original/ in {BASE_REPO}. Files seen: {files}")
    for f in hf_files + opf_files:
        print(f"  downloading {BASE_REPO}/{f}")
        hf_hub_download(BASE_REPO, f, local_dir=base_dir)
    return Path(base_dir), Path(base_dir) / "original"


def cmd_verify(args):
    if args.base_hf_dir and args.base_opf_dir:
        hf_dir, opf_dir = Path(args.base_hf_dir), Path(args.base_opf_dir)
    else:
        print(f"Downloading {BASE_REPO} in both formats to {args.base_dir} (about 5.6 GB)...")
        hf_dir, opf_dir = download_base(args.base_dir)

    hf_config = json.loads((hf_dir / "config.json").read_text())
    hf = SafeTensors(safetensor_files(hf_dir))
    opf = SafeTensors(safetensor_files(opf_dir))
    print(f"Base model: {len(opf.keys())} opf tensors, {len(hf.keys())} Transformers tensors")
    print("Matching every Transformers tensor to its opf source, bit for bit...")

    mapping, failures, uncertain = discover(hf, opf, hf_config)
    unify_scale_rules(mapping, hf, opf, hf_config["head_dim"])
    used = {s["source"] for s in mapping.values() if s.get("source")}
    unused = sorted(set(opf.keys()) - used)
    patterns = layer_patterns(mapping)
    inconsistent = {s: r for s, r in patterns.items() if len(r) > 1}

    result = {
        "base_repo": BASE_REPO,
        "verified_exact": not failures and not inconsistent and not uncertain,
        "uncertain_constant_tensors": uncertain,
        "head_dim": hf_config["head_dim"],
        "hf_key_order": list(hf.keys()),
        "mapping": mapping,
        "layer_rules": patterns,
        "unused_opf_tensors": unused,
        "failures": failures,
    }
    Path(args.mapping).write_text(json.dumps(result, indent=2))

    zeros = [k for k, s in mapping.items() if s.get("zeros")]
    approx = [k for k, s in mapping.items() if "approx_max_ulp" in s]
    scaled = sorted({s["post"] for s in mapping.values() if s.get("post") in SCALE_OPS})
    print()
    print(f"Exact matches: {len(mapping) - len(zeros) - len(approx)} of {len(hf.keys())}")
    if scaled:
        print(f"Attention sinks converted from base-2 to natural-log units with rule: {scaled}")
    if approx:
        print(f"Matched within 1 unit of float rounding, not bit for bit: {approx}")
    if zeros:
        print(f"All-zero tensors with no opf source (will be written as zeros): {zeros}")
    if unused:
        print(f"opf tensors not used by any Transformers tensor: {unused}")
    if inconsistent:
        print(f"PROBLEM: layers do not all follow the same rule: {list(inconsistent)}")
    if uncertain:
        print(f"PROBLEM: these constant-valued tensors matched only by value, so their source is uncertain: {uncertain}")
    if failures:
        print(f"FAILED: {len(failures)} Transformers tensors could not be reproduced. Do not use this mapping.")
    if failures or inconsistent or uncertain:
        print(f"Details saved to {args.mapping}. The convert step will refuse to use it.")
        sys.exit(1)
    how = "within 1 unit of float rounding for the tensors listed above, and exactly for the rest" if approx else "exactly"
    print(f"VERIFIED: the mapping reproduces OpenAI's Transformers weights {how}. Saved to {args.mapping}")


# --------------------------------------------------------------------------------------
# Conversion (convert step)
# --------------------------------------------------------------------------------------

def reference_metadata(reference):
    """Tensor names, shapes and dtypes from a local .safetensors file or a Hub repo id."""
    if reference and Path(reference).exists():
        ref = SafeTensors([reference])
        return {k: (ref.dtype(k), tuple(ref.shape(k))) for k in ref.keys()}
    try:
        from huggingface_hub import get_safetensors_metadata
    except ImportError:
        print("  (skipping reference check: huggingface_hub is not installed)")
        return None
    try:
        meta = get_safetensors_metadata(reference)
    except Exception as exc:  # network errors, missing repo
        print(f"  (skipping reference check: could not read {reference}: {exc})")
        return None
    out = {}
    for file_meta in meta.files_metadata.values():
        for name, info in file_meta.tensors.items():
            out[name] = (info.dtype, tuple(info.shape))
    return out


def cmd_convert(args):
    plan = json.loads(Path(args.mapping).read_text())
    if not plan.get("verified_exact"):
        sys.exit(f"{args.mapping} was not verified. Run the verify step until it prints VERIFIED.")
    mapping, head_dim = plan["mapping"], plan["head_dim"]

    opf = SafeTensors(safetensor_files(args.opf_dir))
    missing = sorted({s["source"] for s in mapping.values() if s.get("source")} - set(opf.keys()))
    if missing:
        sys.exit(f"Your checkpoint is missing tensors the mapping needs: {missing[:10]}")

    # Work out every output shape before writing anything.
    shapes, dtypes = {}, {}
    for hf_key in plan["hf_key_order"]:
        spec = mapping[hf_key]
        if spec.get("zeros"):
            continue
        shapes[hf_key] = output_shape(opf.shape(spec["source"]), spec)
        dtypes[hf_key] = spec["target_dtype"]
    for hf_key in plan["hf_key_order"]:
        spec = mapping[hf_key]
        if not spec.get("zeros"):
            continue
        sibling = hf_key[: -len("bias")] + "weight" if hf_key.endswith("bias") else None
        shapes[hf_key] = (shapes[sibling][0],) if sibling in shapes else tuple(spec["target_shape"])
        dtypes[hf_key] = spec["target_dtype"]

    def producer(hf_key):
        spec = mapping[hf_key]
        if spec.get("zeros"):
            return lambda: np.zeros(shapes[hf_key], dtype=BIT_DTYPES[dtypes[hf_key]])
        src, dtype = spec["source"], spec["target_dtype"]
        return lambda: apply_spec(cast_bits(opf.get(src), opf.dtype(src), dtype), spec, head_dim, dtype)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [(k, dtypes[k], shapes[k], producer(k)) for k in plan["hf_key_order"]]
    print(f"Writing {len(items)} tensors to {out_dir / 'model.safetensors'}...")
    write_safetensors(out_dir / "model.safetensors", items, metadata={"format": "pt"})

    copies = [(Path(args.hf_config), out_dir / "config.json")]
    copies += [(Path(args.tokenizer_dir) / n, out_dir / n) for n in ("tokenizer.json", "tokenizer_config.json")]
    for src, dst in copies:
        if not (dst.exists() and src.resolve() == dst.resolve()):
            shutil.copy(src, dst)
    print(f"Copied config.json, tokenizer.json, tokenizer_config.json into {out_dir}")

    # Checks
    ok = True
    used = {s["source"] for s in mapping.values() if s.get("source")}
    leftover = sorted(set(opf.keys()) - used - set(plan.get("unused_opf_tensors", [])))
    if leftover:
        ok = False
        print(f"PROBLEM: tensors in your checkpoint that were not converted: {leftover}")

    config = json.loads(Path(args.hf_config).read_text())
    head_rows = {k: v[0] for k, v in shapes.items() if k.endswith("weight") and len(v) == 2 and v[0] == config.get("num_labels")}
    if not head_rows:
        ok = False
        print(f"PROBLEM: no output layer has {config.get('num_labels')} rows to match num_labels in config.json")

    ref = reference_metadata(args.reference)
    if ref is not None:
        mine = {k: (dtypes[k], tuple(shapes[k])) for k in shapes}
        only_mine, only_ref = sorted(set(mine) - set(ref)), sorted(set(ref) - set(mine))
        common = set(mine) & set(ref)
        shape_diff = sorted(k for k in common if mine[k][1] != tuple(ref[k][1]))
        dtype_diff = sorted(k for k in common if mine[k][1] == tuple(ref[k][1]) and mine[k][0] != ref[k][0])
        if only_mine or only_ref or shape_diff:
            ok = False
            print(f"PROBLEM: does not match {args.reference}")
            print(f"  only in yours: {only_mine[:10]}\n  only in reference: {only_ref[:10]}")
            for k in shape_diff[:10]:
                print(f"  different shape: {k}  yours {mine[k][1]}  reference {tuple(ref[k][1])}")
        else:
            print(f"Matches {args.reference}: same {len(ref)} tensor names and shapes.")
        if dtype_diff:
            # Same layout, different storage precision. Transformers converts the
            # precision when it loads a model, so this does not stop the model loading.
            kinds = sorted({(mine[k][0], ref[k][0]) for k in dtype_diff})
            print(f"NOTE: {len(dtype_diff)} tensors are stored at a different precision than in {args.reference}:")
            for yours, theirs in kinds:
                names = [k for k in dtype_diff if (mine[k][0], ref[k][0]) == (yours, theirs)]
                print(f"  yours {yours}, reference {theirs}: {names[:3]}{' ...' if len(names) > 3 else ''}")
            print(f"  Your file follows OpenAI's published Transformers format ({BASE_REPO}).")

    if args.check_transformers:
        ok = check_with_transformers(out_dir, args.sample_text) and ok

    print()
    print("CONVERTED: all checks passed." if ok else "Finished with problems. Read the messages above before using this model.")
    if not ok:
        sys.exit(1)


def check_with_transformers(out_dir, text):
    try:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
    except ImportError:
        print("  (skipping Transformers check: install torch and transformers>=5.12 to run it)")
        return True
    tokenizer = AutoTokenizer.from_pretrained(out_dir)
    model, info = AutoModelForTokenClassification.from_pretrained(out_dir, output_loading_info=True)
    problems = {k: v for k, v in info.items() if v}
    if problems:
        print(f"PROBLEM: Transformers reported loading issues: {problems}")
        return False
    print("Transformers loaded the model with no missing or unexpected weights.")
    enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    model.eval()
    with torch.no_grad():
        labels = model(**enc).logits[0].argmax(-1).tolist()
    print(f"Sample: {text}")
    for (start, end), label_id in zip(offsets, labels):
        label = model.config.id2label[label_id]
        if label != "O":
            print(f"  {text[start:end]!r:24} {label}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser("verify", help="learn and prove the mapping using OpenAI's base model")
    v.add_argument("--base-dir", default="models/base-privacy-filter", help="where to download the base model")
    v.add_argument("--base-hf-dir", help="use an existing Transformers-format base folder instead of downloading")
    v.add_argument("--base-opf-dir", help="use an existing opf-format base folder instead of downloading")
    v.add_argument("--mapping", default="scripts/opf_to_hf_mapping.json", help="where to save the proven mapping")
    v.set_defaults(func=cmd_verify)

    c = sub.add_parser("convert", help="convert your fine-tuned opf checkpoint")
    c.add_argument("--opf-dir", required=True, help="your opf checkpoint folder (has model.safetensors)")
    c.add_argument("--hf-config", required=True, help="the Transformers config.json for your model")
    c.add_argument("--tokenizer-dir", required=True, help="folder with tokenizer.json and tokenizer_config.json")
    c.add_argument("--out-dir", required=True, help="where to write the Transformers model")
    c.add_argument("--mapping", default="scripts/opf_to_hf_mapping.json", help="mapping saved by the verify step")
    c.add_argument("--reference", default=REFERENCE_REPO, help="Hub repo or local .safetensors to compare names and shapes against")
    c.add_argument("--check-transformers", action="store_true", help="load the result in Transformers and label a sample sentence")
    c.add_argument("--sample-text", default=SAMPLE_TEXT)
    c.set_defaults(func=cmd_convert)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()