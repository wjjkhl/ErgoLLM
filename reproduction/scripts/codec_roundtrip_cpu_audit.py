#!/usr/bin/env python3
"""Bounded CPU audit of the exact frozen fixed/Rice integer index codecs.

No model files, datasets, GPUs, queues, or pre-existing result files are used.
The tested codec functions are extracted unchanged from the frozen source AST.
Independent scalar little-endian packing checks the wire format as well as
integer round trips. Generated test indices are synthetic, never model weights.
"""
from __future__ import annotations
import ast
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import struct
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "compression_core.py"
OUTPUT = ROOT / "results/codec_roundtrip_cpu_audit.json"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
EXPECTED = "18ff91fdb7982f49d386e5b5cf9c3ebf48321adb20bb5bc480c4ef329b29f18c"
NAMES = (
    "pack_fixed_bits_i32", "unpack_fixed_bits_i32",
    "pack_bool_to_i32", "unpack_i32_to_bool",
    "rice_encode", "rice_decode", "encode_theta_best", "decode_theta_best",
)
U, FIXED_M, SEED = 16384, 14, 3047
MAX_UNARY_BITS = 1 << 20
WALL_LIMIT_SECONDS = 120
MASK = (1 << 32) - 1
torch.set_num_threads(2)
torch.set_grad_enabled(False)
assert not torch.cuda.is_initialized()
assert sys.byteorder == "little", "Wire checks are explicitly little-endian"
if OUTPUT.exists():
    raise RuntimeError("Refusing to overwrite evidence: " + str(OUTPUT))

source_bytes = SOURCE.read_bytes()
source_sha = hashlib.sha256(source_bytes).hexdigest()
assert source_sha == EXPECTED, "Unexpected frozen codec source"
source_text = source_bytes.decode()
tree = ast.parse(source_text)
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
assert {n.name for n in nodes} == set(NAMES)
namespace = {"torch": torch, "math": math}
# Reuse the original function AST nodes and decorators without textual changes.
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
locations = {}
lines = source_text.splitlines(keepends=True)
for node in nodes:
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    segment = "".join(lines[first - 1:node.end_lineno])
    locations[node.name] = dict(first_line=first, last_line=node.end_lineno,
                                source_text_sha256=hashlib.sha256(segment.encode()).hexdigest())


class ScalarBits:
    """Independent scalar bitstream specification, least-significant bit first."""
    def __init__(self):
        self.words, self.word, self.used, self.total = [], 0, 0, 0

    def bits(self, value, width):
        assert width >= 0 and value >= 0 and value < (1 << width) if width else value == 0
        self.total += width
        while width:
            take = min(32 - self.used, width)
            self.word |= (value & ((1 << take) - 1)) << self.used
            self.used += take
            value >>= take
            width -= take
            if self.used == 32:
                self.words.append(self.word)
                self.word, self.used = 0, 0

    def ones(self, count):
        if self.used and count:
            take = min(count, 32 - self.used)
            self.bits((1 << take) - 1, take)
            count -= take
        blocks, remaining = divmod(count, 32)
        if blocks:
            self.words.extend([MASK] * blocks)
            self.total += blocks * 32
        if remaining:
            self.bits((1 << remaining) - 1, remaining)

    def finish(self):
        words = self.words + ([self.word] if self.used else [])
        return struct.pack("<" + str(len(words)) + "I", *words)


def scalar_fixed(values, width):
    writer = ScalarBits()
    for value in values:
        writer.bits(int(value), width)
    return writer.finish()


def scalar_rice(values, k):
    unary, remainders = ScalarBits(), ScalarBits()
    divisor = 1 << k
    for value in values:
        quotient, remainder = divmod(int(value), divisor)
        unary.ones(quotient)
        unary.bits(0, 1)
        if k:
            remainders.bits(remainder, k)
    return unary.finish(), unary.total, remainders.finish()


def tensor_wire(tensor):
    assert tensor.device.type == "cpu" and tensor.dtype == torch.int32
    return tensor.contiguous().numpy().tobytes()


def index_hash(tensor):
    return hashlib.sha256(tensor.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


started = time.monotonic()
cases = []
coverage = []
counts = collections.Counter()
selected_codecs = collections.Counter()
max_observed_unary = 0
negative_word_count = 0
failure = None


def check_budget():
    if time.monotonic() - started > WALL_LIMIT_SECONDS:
        raise RuntimeError("Bounded CPU audit wall-time limit exceeded")
    assert not torch.cuda.is_initialized()


def legal(theta):
    assert theta.device.type == "cpu" and theta.ndim == 1 and theta.numel() > 0
    assert theta.dtype in (torch.int32, torch.int64)
    assert int(theta.min()) >= 0 and int(theta.max()) < U


def fixed_case(theta, name):
    global negative_word_count
    check_budget()
    legal(theta)
    packed = namespace["pack_fixed_bits_i32"](theta, FIXED_M)
    decoded = namespace["unpack_fixed_bits_i32"](packed, FIXED_M, theta.numel())
    reference = scalar_fixed(theta.tolist(), FIXED_M)
    assert tensor_wire(packed) == reference, ("fixed_reference_wire", name)
    assert torch.equal(decoded, theta.to(torch.int64)), ("fixed_roundtrip", name)
    assert len(reference) == 4 * ((theta.numel() * FIXED_M + 31) // 32)
    negative = int((packed < 0).sum())
    negative_word_count += negative
    cases.append(dict(kind="fixed", name=name, n=theta.numel(), input_dtype=str(theta.dtype),
                      input_contiguous=theta.is_contiguous(), m=FIXED_M,
                      index_sha256=index_hash(theta), decoded_sha256=index_hash(decoded),
                      packed_bytes=len(reference), packed_sha256=sha(reference),
                      negative_int32_words=negative, exact_roundtrip=True, scalar_wire_equal=True))
    counts["fixed_cases"] += 1
    counts["integer_symbol_occurrences_compared"] += theta.numel()


def rice_case(theta, k, name):
    global max_observed_unary, negative_word_count
    check_budget()
    legal(theta)
    values = theta.tolist()
    expected_unary = sum((value >> k) + 1 for value in values)
    assert 0 < expected_unary <= MAX_UNARY_BITS
    packed, length, remainder = namespace["rice_encode"](theta, k)
    decoded = namespace["rice_decode"](packed, length, remainder, k, theta.numel())
    ref_unary, ref_length, ref_rem = scalar_rice(values, k)
    assert length == ref_length == expected_unary
    assert tensor_wire(packed) == ref_unary, ("rice_unary_reference", name, k)
    assert tensor_wire(remainder) == ref_rem, ("rice_remainder_reference", name, k)
    assert torch.equal(decoded, theta.to(torch.int64)), ("rice_roundtrip", name, k)
    fixed_packed = namespace["pack_fixed_bits_i32"](theta, FIXED_M)
    fixed_decoded = namespace["unpack_fixed_bits_i32"](fixed_packed, FIXED_M, theta.numel())
    assert tensor_wire(fixed_packed) == scalar_fixed(values, FIXED_M)
    assert torch.equal(decoded, fixed_decoded), ("rice_vs_fixed_indices", name, k)
    assert len(ref_unary) == 4 * ((length + 31) // 32)
    assert len(ref_rem) == 4 * ((theta.numel() * k + 31) // 32)
    negative = int((packed < 0).sum()) + int((remainder < 0).sum())
    negative_word_count += negative
    max_observed_unary = max(max_observed_unary, length)
    cases.append(dict(kind="rice", name=name, n=theta.numel(), input_dtype=str(theta.dtype),
                      input_contiguous=theta.is_contiguous(), k=k, unary_len=length,
                      index_sha256=index_hash(theta), decoded_sha256=index_hash(decoded),
                      unary_bytes=len(ref_unary), remainder_bytes=len(ref_rem),
                      unary_sha256=sha(ref_unary), remainder_sha256=sha(ref_rem),
                      negative_int32_words=negative, exact_roundtrip=True,
                      same_as_fixed_decoded=True, scalar_wire_equal=True))
    counts["rice_cases"] += 1
    counts["integer_symbol_occurrences_compared"] += theta.numel()


def split_rice(theta, k, name):
    values = theta.tolist()
    first, used, chunks = 0, 0, 0
    for position, value in enumerate(values):
        length = (value >> k) + 1
        if used and used + length > MAX_UNARY_BITS:
            rice_case(theta[first:position], k, name + "/chunk" + str(chunks))
            chunks += 1
            first, used = position, 0
        used += length
    if first < len(values):
        rice_case(theta[first:], k, name + "/chunk" + str(chunks))
        chunks += 1
    return chunks


def best_case(theta, name):
    check_budget()
    legal(theta)
    encoded, reported_bytes = namespace["encode_theta_best"](theta, U)
    decoded = namespace["decode_theta_best"](encoded, U, theta.numel(), torch.device("cpu"))
    assert torch.equal(decoded, theta.to(torch.int64)), ("best_roundtrip", name)
    actual_bytes = sum(v.numel() * v.element_size() for v in encoded.values() if torch.is_tensor(v))
    assert actual_bytes == reported_bytes
    fixed_bytes = 4 * ((theta.numel() * FIXED_M + 31) // 32)
    assert reported_bytes <= fixed_bytes
    if encoded["codec"] == "fixed":
        assert tensor_wire(encoded["packed"]) == scalar_fixed(theta.tolist(), FIXED_M)
    else:
        ref, length, rem = scalar_rice(theta.tolist(), encoded["k"])
        assert length <= MAX_UNARY_BITS
        assert tensor_wire(encoded["unary_packed"]) == ref
        assert tensor_wire(encoded["rem_packed"]) == rem
        assert length == encoded["unary_len"]
    selected_codecs[encoded["codec"]] += 1
    cases.append(dict(kind="adaptive_best", name=name, n=theta.numel(),
                      codec=encoded["codec"], k_or_m=encoded.get("k", encoded.get("m")),
                      index_sha256=index_hash(theta), decoded_sha256=index_hash(decoded),
                      reported_bytes=reported_bytes, fixed_counterfactual_bytes=fixed_bytes,
                      exact_roundtrip=True, scalar_wire_equal=True))
    counts["adaptive_cases"] += 1
    counts["integer_symbol_occurrences_compared"] += theta.numel()


try:
    all_values = torch.arange(U, dtype=torch.int64)
    fixed_case(all_values, "all_legal_values_ascending")
    fixed_case(all_values.flip(0), "all_legal_values_descending")
    # Every legal symbol is exercised for every supported Rice parameter. Splitting
    # caps the temporary unary arrays, not the legal-value coverage.
    for k in range(21):
        chunks = split_rice(all_values, k, "all_legal_values_k" + str(k))
        coverage.append(dict(k=k, distinct_legal_values=U, first_value=0,
                             last_value=U-1, chunks=chunks, all_passed=True))
        print(json.dumps(dict(event="RICE_DOMAIN_COMPLETE", k=k, chunks=chunks)), flush=True)

    lengths = [1,2,3,7,8,15,16,17,31,32,33,63,64,65,127,128,129,
               255,256,257,1023,1024,1025,8191,8192,8193,16383,16384,16385]
    edges = torch.tensor([0,1,2,3,15,16,17,31,32,33,63,64,127,128,255,256,
                          511,512,1023,1024,2047,2048,4095,4096,8191,8192,16382,16383],
                         dtype=torch.int64)
    for n in lengths:
        patterns = (
            ("zero", torch.zeros(n, dtype=torch.int64)),
            ("maximum", torch.full((n,), U-1, dtype=torch.int64)),
            ("alternating_extremes", torch.arange(n, dtype=torch.int64).remainder(2) * (U-1)),
            ("edge_cycle", edges.repeat((n+len(edges)-1)//len(edges))[:n]),
        )
        for tag, theta in patterns:
            fixed_case(theta, tag + "_length" + str(n))
        # A distinct strided input exercises non-contiguous input handling.
        stride = torch.arange(n * 2, dtype=torch.int64)[::2].remainder(U)
        buffer = torch.empty(n * 2, dtype=torch.int64)
        buffer[::2] = stride
        fixed_case(buffer[::2], "strided_length" + str(n))
        if n <= 129:
            for k in (0,1,7,8,11,13,14,20):
                for tag, theta in patterns:
                    split_rice(theta.to(torch.int32), k, tag + "_length" + str(n) + "_int32")
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    distributions = {
        "zeros": torch.zeros(65537, dtype=torch.int64),
        "maximum": torch.full((65537,), U-1, dtype=torch.int64),
        "uniform": torch.randint(0, U, (65537,), generator=generator, dtype=torch.int64),
    }
    for mean in (1,16,300,1600,7452):
        uniform = torch.rand(65537, generator=generator, dtype=torch.float64)
        p = 1 / (mean + 1)
        values = torch.floor(torch.log1p(-uniform) / math.log1p(-p)).long().clamp(0, U-1)
        distributions["clamped_geometric_mean" + str(mean)] = values
    long_tail = torch.zeros(65537, dtype=torch.int64)
    mask = torch.rand(65537, generator=generator) < .10
    long_tail[mask] = torch.randint(U//2, U, (int(mask.sum()),), generator=generator)
    distributions["90pct_zero_with_high_tail"] = long_tail
    for name, theta in distributions.items():
        fixed_case(theta, "seed3047_" + name)
        best_case(theta, "seed3047_" + name)
        # Direct Rice checks at observed/common stage widths use bounded subchunks.
        for k in (8,11,13,14):
            split_rice(theta, k, "seed3047_" + name)
    assert set(selected_codecs) == {"rice", "fixed"}, "Both adaptive branches must be exercised"
    assert negative_word_count > 0, "Signed int32 bit patterns were not exercised"
    assert len(coverage) == 21 and all(r["distinct_legal_values"] == U for r in coverage)
except BaseException as exc:
    failure = dict(type=type(exc).__name__, message=str(exc))
finally:
    elapsed = time.monotonic() - started
    source_still_matches = hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_sha
    cuda_initialized = torch.cuda.is_initialized()
    passed = failure is None and source_still_matches and not cuda_initialized
    result = dict(
        status="passed" if passed else "failed", measurement_kind="bounded synthetic CPU integer-codec validation",
        frozen_source=dict(path=str(SOURCE), sha256=source_sha, stable_after_test=source_still_matches,
                           functions=locations),
        test_script=dict(path=str(Path(__file__).resolve()), sha256=sha(Path(__file__).read_bytes())),
        environment=dict(python=platform.python_version(), torch=torch.__version__, system=platform.platform(),
                         byteorder=sys.byteorder, CPU_threads=torch.get_num_threads(),
                         CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"), cuda_initialized=cuda_initialized),
        scope=dict(U=U, fixed_bits=FIXED_M, legal_index_min=0, legal_index_max=U-1,
                   supported_rice_k=list(range(21)), seed=SEED, maximum_unary_bits_per_case=MAX_UNARY_BITS,
                   fixed_boundary_lengths=lengths if "lengths" in globals() else None,
                   index_occurrences_are_repeated_checks_not_independent_model_samples=True),
        counts=dict(counts), adaptive_selected_codecs=dict(selected_codecs),
        exhaustive_symbol_coverage_by_rice_k=coverage,
        maximum_observed_unary_bits=max_observed_unary, negative_int32_word_occurrences=negative_word_count,
        elapsed_seconds=elapsed, process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        all_recorded_cases_exact=all(r.get("exact_roundtrip") and r.get("scalar_wire_equal") for r in cases),
        failure=failure, cases=cases,
        no_model_weights_read=True, no_datasets_read=True, no_GPU_work=True, no_queue_writes=True,
        conclusion=("The tested frozen integer codecs preserve the selected indices and agree with an independent scalar wire specification."
                    if passed else "Validation did not complete successfully; no lossless-codec conclusion is certified."),
        limits=[
            "Synthetic CPU tests do not assert hashes of every full-model encoded payload or independently rerun No-Rice task evaluation.",
            "Every legal integer is covered for every supported Rice k, but all possible sequences and CUDA executions are not exhaustively enumerated.",
            "The valid-input premise is a nonempty one-dimensional integer vector in [0,16383] and correct codec metadata; malformed/corrupt streams are not certified.",
            "rice_encode reads offsets[-1] and does not support empty input; audited model matrices have nonempty groups.",
            "Lossless integer index coding does not remove errors from floating-point candidate construction, stored statistics, patching, or output dtype."
        ])
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(event="CPU_CODEC_AUDIT_COMPLETE", status=result["status"],
                          counts=result["counts"], adaptive_selected_codecs=dict(selected_codecs),
                          elapsed_seconds=elapsed, process_peak_RSS_KiB=result["process_peak_RSS_KiB"],
                          result=str(OUTPUT), cuda_initialized=cuda_initialized, failure=failure)), flush=True)
if not passed:
    raise SystemExit(2)
