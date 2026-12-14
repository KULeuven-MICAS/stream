"""The memory tiles the lowering offers a transfer on AIE2 are ones its code generation lowers."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import yaml
from onnx import TensorProto, helper, save

pytest.importorskip("aie.iron.kernels", reason="the library binds mha.cc through mlir-aie")

from stream.api import SolveOptions, evaluate_mapping  # noqa: E402
from stream.compiler.kernels.library import KernelLibrary  # noqa: E402

ROOT = Path(__file__).parents[2]
ACCELERATOR = str(ROOT / "stream/inputs/aie/hardware/whole_array_strix.yaml")
HEADS, SEQ, D_HEAD, BLOCK = 1, 128, 64, 64
COLUMNS = SEQ // BLOCK


def _library() -> KernelLibrary:
    data = tomllib.loads((ROOT / "stream/inputs/aie/kernels/aie2p.toml").read_text())
    dims = data["kernel"]["matmul_PV"]["dims"]
    data["kernel"]["matmul_PV"]["dims"] = [
        {"name": "n", "blocks": [D_HEAD // 2, D_HEAD]} if d["name"] == "n" else d for d in dims
    ]
    return KernelLibrary.from_dict(data)


def _workload(out: Path) -> str:
    def tensor(name: str, *shape: int):
        return helper.make_tensor_value_info(name, TensorProto.BFLOAT16, (HEADS, *shape))

    nodes = [
        helper.make_node("MatMul", ["q", "k_t"], ["scores"], name="Attn_Scores"),
        helper.make_node("PartialSoftmax", ["scores"], ["probs"], name="Attn_Softmax", domain="com.example"),
        helper.make_node("MatMul", ["probs", "v"], ["output"], name="Attn_Context"),
    ]
    graph = helper.make_graph(
        nodes,
        "flash_attention",
        [tensor("q", SEQ, D_HEAD), tensor("k_t", D_HEAD, SEQ), tensor("v", SEQ, D_HEAD)],
        [tensor("output", SEQ, D_HEAD)],
        value_info=[tensor("scores", SEQ, SEQ), tensor("probs", SEQ, SEQ)],
    )
    opsets = [helper.make_opsetid("", 20), helper.make_opsetid("com.example", 1)]
    save(helper.make_model(graph, opset_imports=opsets), path := str(out / "flash_attention.onnx"))
    return path


def _mapping(out: Path) -> str:
    def layer(name: str, rows: tuple[int, ...], kernel: str, tiling: list[dict], **kwargs):
        cores = [6 * column + row for row in rows for column in range(COLUMNS)]
        return {
            "name": name,
            "core_allocation": [cores],
            "inter_core_tiling": [tiling],
            "kernel": {"name": kernel, "kwargs": kwargs},
        }

    rows = {"dim": "D1", "split": COLUMNS}
    gemm = {"m": BLOCK, "k": D_HEAD, "layout": "default"}
    layers = [
        layer("Attn_Scores", (2,), "gemm", [rows], n=BLOCK, causal=True, **gemm),
        layer("Attn_Softmax", (4,), "partial_softmax", [rows], m=BLOCK, n=BLOCK, layout="contiguous"),
        layer("Attn_Context", (3, 5), "gemm", [{"dim": "D2", "split": 2}, rows], n=D_HEAD // 2, flash=True, **gemm),
    ]
    group = {"name": "Fused_Group_1", "layers": [entry["name"] for entry in layers], "intra_core_tiling": []}
    mapping = {
        "layers": layers,
        "fused_groups": [group],
        "runtime_args": {name: {} for name in ("q", "k_t", "v", "output")},
    }
    (path := out / "mapping.yaml").write_text(yaml.safe_dump(mapping, sort_keys=False))
    return str(path)


@pytest.fixture(scope="module")
def problem(tmp_path_factory):
    out = tmp_path_factory.mktemp("attention")
    options = SolveOptions(nb_cols_to_use=8, kernel_library=_library(), stage_options={"npu": "npu2"})
    estimate = evaluate_mapping(ACCELERATOR, _workload(out), str(out), _mapping(out), options)
    return estimate.context.get("allocation").problem


def _transfer(problem, name: str):
    transfer = next(tr for tr in problem.workload.get_transfer_nodes() if tr.name == name)
    return transfer, problem.mapping.get(transfer)


def test_an_input_no_core_splits_is_offered_one_memory_tile(problem):
    _, keys = _transfer(problem, "Transfer(k_t)")
    assert {len(tiles) for tiles in keys.memory_allocation} == {1}


def test_the_memory_tiles_gather_a_tensor_along_a_split_of_its_own(problem):
    transfer, gathered = _transfer(problem, "Transfer(probs)")
    dims = set(problem.workload.get_dims(transfer))
    assert gathered.inter_core_tiling
    for tiling in gathered.inter_core_tiling:
        assert tiling and all(dim in dims for dim, _ in tiling)
