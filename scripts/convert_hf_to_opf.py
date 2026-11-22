#!/usr/bin/env python3
"""Convert a Hugging Face Transformers Privacy Filter checkpoint back to opf format.

This is the reverse of convert_opf_to_hf.py. It lets `opf eval` run on models that are
only published in Transformers format, such as OpenMed/privacy-filter-nemotron-v2.

No new mapping is learned. The script inverts the mapping that convert_opf_to_hf.py
proved bit for bit against OpenAI's base model (opf_to_hf_mapping.json):

  - q, k and v are joined back into one qkv tensor.
  - Attention sinks are converted from natural-log units back to base-2 log units.
    The script searches for the exact value that the forward rule turns back into
    the stored value, so no rounding is lost or added.
    Some exports skip that conversion and store the opf base-2 values directly.
    OpenMed/privacy-filter-nemotron-v2 does this. Its sinks are within about 0.04 of
    OpenAI's base opf (base-2) sinks but about 1.3 away from the base Transformers
    (natural-log) sinks. For such files pass --sinks-units log2, which copies the
    sinks unchanged.
  - score.bias has no opf counterpart, because opf's output layer has no bias. The
    script refuses to convert a model whose score.bias is not all zeros.

Before anything is written, every opf tensor is pushed through the forward mapping
again and must reproduce the input Transformers tensor bit for bit.

The opf config.json is a template opf config (OpenAI's base config by default) with
the label space taken from the Transformers config. Architecture fields that appear
in both configs must agree.

Self-check on a pair that exists in both formats (compares every tensor bit for bit):
  python scripts/convert_hf_to_opf.py --hf-dir models/opf_pii_phi_v1/hf \\
      --out-dir /tmp/opf_roundtrip --expect-opf-dir models/opf_pii_phi_v1/opf-info/ckpt

Convert OpenMed v2 (its sinks are stored in base-2 units, see above):
  python scripts/convert_hf_to_opf.py --hf-dir models/privacy-filter-nemotron-v2/hf \\
      --out-dir models/privacy-filter-nemotron-v2/opf-info/ckpt --sinks-units log2

Requirements: numpy, plus convert_opf_to_hf.py in the same folder.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from convert_opf_to_hf import (
    BIT_DTYPES,
    LN2,
    SCALE_OPS,
    SafeTensors,
    apply_spec,
    bits_to_f32,
    cast_bits,
    deinterleave_last,
    f32_to_bits,
    interleave_last,
    rope_half_from_interleaved,
    rope_interleaved_from_half,
    safetensor_files,
    write_safetensors,
)

# Each layout transform paired with the transform that undoes it.
LAYOUT_INVERSES = {
    "rope_half_from_interleaved": lambda a, head_dim: rope_interleaved_from_half(a, head_dim),
    "rope_interleaved_from_half": lambda a, head_dim: rope_half_from_interleaved(a, head_dim),
    "deinterleave_last": lambda a, head_dim: interleave_last(a),
    "interleave_last": lambda a, head_dim: deinterleave_last(a),
}

# opf storage dtypes to try for each Transformers dtype, smallest first. `opf train`
# saves every tensor as BF16, while OpenAI's base keeps the sinks in F32.
OPF_DTYPE_CANDIDATES = {"BF16": ["BF16"], "F32": ["BF16", "F32"]}

# Neighbouring bit patterns tried around the first guess when undoing a scaling rule.
SEARCH_STEPS = (0, -1, 1, -2, 2, -3, 3)

# opf config field -> where the same value lives in the Transformers config.
SHARED_CONFIG_FIELDS = {
    "hidden_size": ("hidden_size",),
    "intermediate_size": ("intermediate_size",),
    "head_dim": ("head_dim",),
    "num_attention_heads": ("num_attention_heads",),
    "num_key_value_heads": ("num_key_value_heads",),
    "num_hidden_layers": ("num_hidden_layers",),
    "vocab_size": ("vocab_size",),
    "initial_context_length": ("initial_context_length",),
    "max_position_embeddings": ("max_position_embeddings",),
    "default_n_ctx": ("default_n_ctx",),
    "num_experts": ("num_local_experts",),
    "experts_per_token": ("num_experts_per_tok",),
    "bidirectional_left_context": ("sliding_window",),
    "bidirectional_right_context": ("sliding_window",),
    "rope_theta": ("rope_parameters", "rope_theta"),
    "rope_scaling_factor": ("rope_parameters", "factor"),
    "rope_ntk_alpha": ("rope_parameters", "beta_slow"),
    "rope_ntk_beta": ("rope_parameters", "beta_fast"),
    "encoding": ("opf_metadata", "encoding"),
}


def _load_plan(mapping_path):
    """Load the verified opf -> Transformers mapping saved by convert_opf_to_hf.py.

    Args:
        mapping_path: Path to the mapping JSON written by `convert_opf_to_hf.py verify`.

    Returns:
        The parsed mapping dict. Exits if the mapping was not verified or if it
        drops opf tensors, since those could not be recreated.

    Example:
        >>> plan = _load_plan("scripts/opf_to_hf_mapping.json")
        >>> plan["head_dim"]
        64
    """
    plan = json.loads(Path(mapping_path).read_text())
    if not plan.get("verified_exact"):
        sys.exit(f"{mapping_path} was not verified. Run `convert_opf_to_hf.py verify` until it prints VERIFIED.")
    if plan.get("unused_opf_tensors"):
        sys.exit(f"The mapping ignores some opf tensors, so they cannot be rebuilt: {plan['unused_opf_tensors']}")
    return plan


def _group_by_source(mapping):
    """Group Transformers tensors by the opf tensor they were cut from.

    Args:
        mapping: The "mapping" dict from the plan, keyed by Transformers tensor name.

    Returns:
        A tuple (groups, zero_keys). groups maps each opf name to a list of
        (transformers_name, spec) pairs. zero_keys lists Transformers tensors that
        have no opf source and were written as zeros by the forward conversion.

    Example:
        >>> groups, zero_keys = _group_by_source(plan["mapping"])
        >>> [k for k, _ in groups["block.0.attn.qkv.weight"]]
        ['model.layers.0.self_attn.q_proj.weight', 'model.layers.0.self_attn.k_proj.weight', ...]
        >>> zero_keys
        ['score.bias']
    """
    groups, zero_keys = {}, []
    for hf_key, spec in mapping.items():
        if spec.get("zeros"):
            zero_keys.append(hf_key)
        else:
            groups.setdefault(spec["source"], []).append((hf_key, spec))
    return groups, zero_keys


def _assemble_layout(hf, parts, head_dim):
    """Undo the layout changes (transpose, slicing, reordering) for one opf tensor.

    Values are left in the Transformers dtype and units. Scaling is undone later by
    _invert_elementwise.

    Args:
        hf: SafeTensors view of the Transformers checkpoint.
        parts: (transformers_name, spec) pairs that all came from one opf tensor.
        head_dim: Attention head size, needed by the rotary reordering transforms.

    Returns:
        A tuple (bits, hf_dtype, scale_op). bits is the tensor in opf layout as raw
        bits, hf_dtype is the Transformers dtype string, and scale_op is the name of
        the scaling rule to undo, or None.

    Example:
        >>> bits, dtype, scale_op = _assemble_layout(hf, groups["block.0.attn.qkv.weight"], 64)
        >>> bits.shape, dtype, scale_op
        ((1152, 640), 'BF16', None)
    """
    names = [k for k, _ in parts]
    dtypes = {hf.dtype(k) for k in names}
    transposes = {bool(s.get("transpose")) for _, s in parts}
    scale_ops = {s.get("post") if s.get("post") in SCALE_OPS else None for _, s in parts}
    if len(dtypes) > 1 or len(transposes) > 1 or len(scale_ops) > 1:
        raise ValueError(f"Pieces of one opf tensor disagree on dtype, transpose or scaling: {names}")

    ordered = sorted(parts, key=lambda part: (part[1].get("slice") or [0, 0])[0])
    if len(ordered) > 1 and any(not s.get("slice") for _, s in ordered):
        raise ValueError(f"Several Transformers tensors share one opf source without slices: {names}")
    pieces, next_row = [], 0
    for hf_key, spec in ordered:
        arr = hf.get(hf_key)
        if spec.get("post") in LAYOUT_INVERSES:
            arr = LAYOUT_INVERSES[spec["post"]](np.ascontiguousarray(arr), head_dim)
        if spec.get("slice"):
            start, end = spec["slice"]
            if start != next_row or arr.shape[0] != end - start:
                raise ValueError(f"Slices of {names} do not tile the opf tensor from row 0 without gaps")
            next_row = end
        pieces.append(arr)

    bits = pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=0)
    if transposes.pop():
        bits = np.swapaxes(bits, -1, -2)
    return bits, dtypes.pop(), scale_ops.pop()


def _invert_elementwise(y_bits, hf_dtype, opf_dtype, scale_op):
    """Find opf values that the forward cast and scaling turn into y_bits exactly.

    Args:
        y_bits: Transformers values as raw bits, already in opf layout.
        hf_dtype: Transformers dtype string, such as "BF16" or "F32".
        opf_dtype: opf dtype string to solve for.
        scale_op: Name of the forward scaling rule (a key of SCALE_OPS), or None.

    Returns:
        A tuple (x_bits, n_ambiguous). x_bits is None if some value has no exact
        opf counterpart in opf_dtype. n_ambiguous counts values where two opf values
        give the same Transformers value; the one nearest the exact inverse is kept.

    Example:
        >>> sinks_hf = np.array([0x3F31], dtype=np.uint16)  # BF16 for about 0.69
        >>> x_bits, n_ambiguous = _invert_elementwise(sinks_hf, "BF16", "BF16", "mul_ln2_f32")
        >>> hex(int(x_bits[0])), n_ambiguous
        ('0x3f80', 0)
    """
    if scale_op is None:
        try:
            x_bits = cast_bits(y_bits, hf_dtype, opf_dtype)
        except ValueError:
            return None, 0
        exact = np.array_equal(cast_bits(x_bits, opf_dtype, hf_dtype), y_bits)
        return (x_bits, 0) if exact else (None, 0)

    # Every rule in SCALE_OPS multiplies by ln(2), so dividing by ln(2) gives a first
    # guess that is at most a step or two away from an exact answer.
    y_bits = np.ascontiguousarray(y_bits)
    guess = f32_to_bits((bits_to_f32(y_bits, hf_dtype).astype(np.float64) / LN2).astype(np.float32), opf_dtype)
    signed = {"F32": np.int32, "BF16": np.int16}[opf_dtype]
    x_bits = np.zeros_like(guess)
    found = np.zeros(guess.shape, dtype=bool)
    n_matches = np.zeros(guess.shape, dtype=np.int64)
    for step in SEARCH_STEPS:
        candidate = (guess.view(signed).astype(np.int64) + step).astype(signed).view(BIT_DTYPES[opf_dtype])
        with np.errstate(all="ignore"):
            produced = apply_spec(cast_bits(candidate, opf_dtype, hf_dtype), {"post": scale_op}, None, hf_dtype)
        hit = produced == y_bits
        n_matches += hit
        new = hit & ~found
        x_bits[new] = candidate[new]
        found |= hit
    if not found.all():
        return None, 0
    return x_bits, int((n_matches > 1).sum())


def _forward_matches(hf, parts, x_bits, opf_dtype, head_dim):
    """Check that the forward mapping turns x_bits back into every Transformers piece.

    Args:
        hf: SafeTensors view of the Transformers checkpoint.
        parts: (transformers_name, spec) pairs cut from this opf tensor.
        x_bits: Candidate opf tensor as raw bits.
        opf_dtype: dtype string of x_bits.
        head_dim: Attention head size.

    Returns:
        True only if every piece is reproduced bit for bit.

    Example:
        >>> _forward_matches(hf, groups["norm.scale"], hf.get("model.norm.weight"), "BF16", 64)
        True
    """
    for hf_key, spec in parts:
        hf_dtype = hf.dtype(hf_key)
        with np.errstate(all="ignore"):
            produced = apply_spec(cast_bits(x_bits, opf_dtype, hf_dtype), spec, head_dim, hf_dtype)
        if produced.shape != hf.get(hf_key).shape or not np.array_equal(produced, hf.get(hf_key)):
            return False
    return True


def _invert_tensor(hf, opf_name, parts, head_dim):
    """Rebuild one opf tensor from its Transformers pieces.

    Args:
        hf: SafeTensors view of the Transformers checkpoint.
        opf_name: Name of the opf tensor, used in error messages.
        parts: (transformers_name, spec) pairs cut from this opf tensor.
        head_dim: Attention head size.

    Returns:
        A tuple (opf_dtype, x_bits, n_ambiguous) for the smallest opf dtype that
        round-trips exactly. Raises ValueError if no dtype does.

    Example:
        >>> dtype, bits, n_ambiguous = _invert_tensor(hf, "block.0.attn.sinks", groups["block.0.attn.sinks"], 64)
        >>> dtype, bits.shape
        ('BF16', (14,))
    """
    y_bits, hf_dtype, scale_op = _assemble_layout(hf, parts, head_dim)
    for opf_dtype in OPF_DTYPE_CANDIDATES.get(hf_dtype, [hf_dtype]):
        x_bits, n_ambiguous = _invert_elementwise(y_bits, hf_dtype, opf_dtype, scale_op)
        if x_bits is not None and _forward_matches(hf, parts, x_bits, opf_dtype, head_dim):
            return opf_dtype, x_bits, n_ambiguous
    raise ValueError(f"No opf value reproduces {[k for k, _ in parts]} exactly, so {opf_name} cannot be rebuilt")


def _check_zero_tensors(hf, zero_keys):
    """Confirm that tensors with no opf counterpart are all zeros.

    Args:
        hf: SafeTensors view of the Transformers checkpoint.
        zero_keys: Transformers tensor names that opf cannot store.

    Returns:
        A list of names that hold nonzero values. Dropping those would change the
        model's predictions.

    Example:
        >>> _check_zero_tensors(hf, ["score.bias"])
        []
    """
    nonzero = []
    for hf_key in zero_keys:
        bits = hf.get(hf_key)
        sign_bit = np.array(1 << (bits.dtype.itemsize * 8 - 1), dtype=np.uint64).astype(bits.dtype)
        if np.any(bits & ~sign_bit):  # +0.0 and -0.0 both count as zero
            nonzero.append(hf_key)
    return nonzero


def _lookup(config, path):
    """Read a nested value from a config dict.

    Args:
        config: Parsed config.json.
        path: Tuple of keys, such as ("rope_parameters", "factor").

    Returns:
        The value, or None if any key along the path is missing.

    Example:
        >>> _lookup({"rope_parameters": {"factor": 32.0}}, ("rope_parameters", "factor"))
        32.0
    """
    for key in path:
        if not isinstance(config, dict) or key not in config:
            return None
        config = config[key]
    return config


def _build_opf_config(hf_config, template):
    """Build the opf config.json from a template opf config and the Transformers config.

    Args:
        hf_config: Parsed Transformers config.json of the model being converted.
        template: Parsed opf config.json with the same architecture (OpenAI's base).

    Returns:
        A tuple (config, problems). config is the opf config with the model's
        label space. problems lists architecture fields where the two configs disagree.

    Example:
        >>> config, problems = _build_opf_config(hf_config, base_opf_config)
        >>> config["num_labels"], config["category_version"], problems
        (221, 'nemotron_fine_v1', [])
    """
    problems = []
    for opf_key, hf_path in SHARED_CONFIG_FIELDS.items():
        hf_value = _lookup(hf_config, hf_path)
        if opf_key not in template or hf_value is None:
            continue
        same = hf_value == template[opf_key]
        if not isinstance(hf_value, str):
            same = float(hf_value) == float(template[opf_key])
        if not same:
            problems.append(f"{opf_key}: template {template[opf_key]!r}, Transformers {'.'.join(hf_path)}={hf_value!r}")

    id2label = hf_config["id2label"]
    ner_class_names = [id2label[str(i)] for i in range(len(id2label))]
    metadata = hf_config.get("opf_metadata", {})
    if metadata.get("ner_class_names") not in (None, ner_class_names):
        problems.append("opf_metadata.ner_class_names does not match id2label")
    span_class_names = metadata.get("span_class_names")
    if span_class_names is None:
        span_class_names = list(dict.fromkeys(["O"] + [n.split("-", 1)[1] for n in ner_class_names if n != "O"]))

    config = dict(template)
    config["num_labels"] = len(ner_class_names)
    config["ner_class_names"] = ner_class_names
    config["span_class_names"] = span_class_names
    if metadata.get("category_version"):
        config["category_version"] = metadata["category_version"]
    return config, problems


def _compare_with_expected(tensors, config, expected_dir, same_forward):
    """Compare the converted checkpoint with a known opf checkpoint of the same model.

    Args:
        tensors: Dict of opf name -> (dtype, bits) produced by this script.
        config: The opf config dict produced by this script.
        expected_dir: Folder with the known opf model.safetensors and config.json.
        same_forward: Function (opf_name, dtype, bits) -> bool that reports whether
            a tensor converts forward to the same Transformers tensors as ours.

    Returns:
        True if every tensor matches in name, dtype and shape, and every value either
        matches bit for bit or converts forward to the same Transformers value (the
        ambiguous sink case). Config differences are printed but do not fail the check.

    Example:
        >>> _compare_with_expected(tensors, config, "models/opf_pii_phi_v1/opf-info/ckpt", same_forward)
        True
    """
    expected = SafeTensors(safetensor_files(expected_dir))
    ok = True
    only_ours = sorted(set(tensors) - set(expected.keys()))
    only_expected = sorted(set(expected.keys()) - set(tensors))
    if only_ours or only_expected:
        ok = False
        print(f"PROBLEM: tensor names differ. Only ours: {only_ours[:10]}  Only expected: {only_expected[:10]}")
    n_exact, same_after_forward = 0, []
    for name in sorted(set(tensors) & set(expected.keys())):
        dtype, bits = tensors[name]
        if dtype != expected.dtype(name) or tuple(bits.shape) != expected.shape(name):
            ok = False
            print(f"PROBLEM: {name}: ours {dtype} {tuple(bits.shape)}, expected {expected.dtype(name)} {expected.shape(name)}")
        elif np.array_equal(bits, expected.get(name)):
            n_exact += 1
        elif same_forward(name, expected.dtype(name), expected.get(name)):
            same_after_forward.append(name)
        else:
            ok = False
            print(f"PROBLEM: {name}: values differ")
    print(f"Bit-for-bit equal to {expected_dir}: {n_exact} of {len(expected.keys())} tensors")
    if same_after_forward:
        print(f"NOTE: {len(same_after_forward)} tensors differ only where two opf values give the same "
              f"Transformers value, so the Transformers file cannot tell them apart: {same_after_forward}")

    expected_config_path = Path(expected_dir) / "config.json"
    if expected_config_path.exists():
        expected_config = json.loads(expected_config_path.read_text())
        differ = sorted(k for k in expected_config if config.get(k) != expected_config[k])
        extra = sorted(set(config) - set(expected_config))
        if differ:
            print(f"NOTE: config.json values differ from the expected config: {differ}")
        if extra:
            print(f"NOTE: config.json has keys the expected config lacks: {extra}")
        if not differ and not extra:
            print("config.json matches the expected config exactly.")
    return ok


def main():
    """Parse arguments, convert the checkpoint, check it, and write it.

    Args:
        None. Reads command-line arguments (run with --help for the list).

    Returns:
        None. Writes model.safetensors and config.json into --out-dir and exits
        with status 1 if any check fails.

    Example:
        $ python scripts/convert_hf_to_opf.py --hf-dir models/privacy-filter-nemotron-v2/hf \\
              --out-dir models/privacy-filter-nemotron-v2/opf-info/ckpt --sinks-units log2
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-dir", required=True, help="Transformers model folder (config.json and .safetensors)")
    parser.add_argument("--out-dir", required=True, help="where to write the opf checkpoint")
    parser.add_argument("--mapping", default="scripts/opf_to_hf_mapping.json", help="verified mapping from convert_opf_to_hf.py verify")
    parser.add_argument("--opf-config-template", default="models/base-privacy-filter/original/config.json",
                        help="opf config.json with the same architecture (OpenAI's base opf config)")
    parser.add_argument("--expect-opf-dir", help="known opf checkpoint of the same model to compare against bit for bit")
    parser.add_argument("--sinks-units", choices=["ln", "log2"], default="ln",
                        help="units of the attention sinks in the Transformers file: ln (OpenAI's format, "
                             "the default) or log2 (sinks copied from opf unconverted, as in OpenMed v2)")
    args = parser.parse_args()

    plan = _load_plan(args.mapping)
    if args.sinks_units == "log2":
        # The file already holds opf's base-2 values, so the sinks are plain copies.
        plan["mapping"] = {k: dict(s, post=None) if s.get("post") in SCALE_OPS else s
                           for k, s in plan["mapping"].items()}
    head_dim = plan["head_dim"]
    hf_dir = Path(args.hf_dir)
    try:
        hf = SafeTensors(safetensor_files(hf_dir))
    except FileNotFoundError:
        sys.exit(f"No .safetensors files in {hf_dir}. Download the weights first, for example:\n"
                 f"  hf download <repo_id> model.safetensors --local-dir {hf_dir}")
    hf_config = json.loads((hf_dir / "config.json").read_text())
    print(f"Transformers checkpoint: {len(hf.keys())} tensors, {dict(Counter(hf.dtype(k) for k in hf.keys()))}")

    missing = sorted(set(plan["mapping"]) - set(hf.keys()))
    extra = sorted(set(hf.keys()) - set(plan["mapping"]))
    if missing or extra:
        sys.exit(f"Tensor names do not match the mapping. Missing: {missing[:10]}  Unexpected: {extra[:10]}")

    groups, zero_keys = _group_by_source(plan["mapping"])
    nonzero = _check_zero_tensors(hf, zero_keys)
    if nonzero:
        sys.exit(f"These tensors have no opf counterpart and are not all zeros: {nonzero}. "
                 "opf's output layer has no bias, so converting would change the model's predictions.")
    print(f"Tensors with no opf counterpart are all zeros and are dropped: {zero_keys}")

    print(f"Rebuilding {len(groups)} opf tensors and checking each against the forward mapping...")
    tensors, ambiguous = {}, {}
    for opf_name in sorted(groups):
        try:
            dtype, bits, n_ambiguous = _invert_tensor(hf, opf_name, groups[opf_name], head_dim)
        except ValueError as exc:
            hint = ""
            if args.sinks_units == "ln" and opf_name.endswith("attn.sinks"):
                hint = ("\nThe sinks may be stored in opf's base-2 units instead of natural-log units. "
                        "Compare them with OpenAI's base sinks, and if they match the base-2 values, "
                        "rerun with --sinks-units log2.")
            sys.exit(f"FAILED: {exc}{hint}")
        tensors[opf_name] = (dtype, bits)
        if n_ambiguous:
            ambiguous[opf_name] = n_ambiguous
    print(f"Every opf tensor converts forward to the input Transformers tensors bit for bit. "
          f"dtypes: {dict(Counter(d for d, _ in tensors.values()))}")
    if ambiguous:
        print(f"NOTE: {sum(ambiguous.values())} sink values in {len(ambiguous)} tensors had two exact opf values; "
              "the one nearest the exact inverse was kept. Both give identical Transformers weights.")

    template = json.loads(Path(args.opf_config_template).read_text())
    config, problems = _build_opf_config(hf_config, template)
    head_rows = tensors["unembedding.weight"][1].shape[0] if "unembedding.weight" in tensors else None
    if head_rows != config["num_labels"]:
        problems.append(f"unembedding.weight has {head_rows} rows but the label space has {config['num_labels']} labels")
    if problems:
        sys.exit("FAILED: config problems:\n  " + "\n  ".join(problems))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [(name, dtype, tuple(bits.shape), lambda bits=bits: bits) for name, (dtype, bits) in tensors.items()]
    print(f"Writing {len(items)} tensors to {out_dir / 'model.safetensors'}...")
    write_safetensors(out_dir / "model.safetensors", items)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {out_dir / 'config.json'} (category_version={config.get('category_version', 'custom')}, "
          f"{config['num_labels']} BIOES classes)")

    ok = True
    if args.expect_opf_dir:
        ok = _compare_with_expected(
            tensors, config, args.expect_opf_dir,
            lambda name, dtype, bits: _forward_matches(hf, groups[name], bits, dtype, head_dim),
        )
    print()
    print("CONVERTED: all checks passed." if ok else "Finished with problems. Read the messages above before using this checkpoint.")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
