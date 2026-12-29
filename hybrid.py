# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["rknn-toolkit2==2.3.2", "onnx==1.16.1", "setuptools<81"]
# ///
"""Build a hybrid-quantized RKNN model: int8 backbone, float16 detection head.

The yolo-generic contract is a single (1, 4+nc, N) tensor concatenating box
coordinates (range 0..imgsz) with sigmoid scores (0..1). RKNN forces one shared
quantization scale across a Concat's inputs, so a plain int8 build derives that
scale from the box range and collapses the scores. Keeping the head tensors in
float16 avoids this while the backbone still runs in int8.
"""

import argparse
import pathlib
import re

from rknn.api import RKNN

HEAD_PATTERNS = [
    re.compile(r"^output\d*(-rs)?$"),
    re.compile(r"/Mul_\d+_output_0-rs$"),
    re.compile(r"/Sigmoid_output_0_rs$"),
    re.compile(r"/Concat_\d+_output_0(_sw|-rs)$"),
    re.compile(r"/Reshape_\d+_output_0$"),
]


def configure(rknn: RKNN) -> None:
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3588",
        quantized_algorithm="normal",
        quant_img_RGB2BGR=False,
        optimization_level=3,
    )


def build_hybrid(name: str, dataset: str) -> RKNN:
    """Run both hybrid quantization steps on <name>.onnx and return the built, unreleased model."""
    rknn = RKNN(verbose=False)
    configure(rknn)
    assert rknn.load_onnx(model=f"{name}.onnx") == 0, "load_onnx failed"
    assert rknn.hybrid_quantization_step1(dataset=dataset) == 0, "step1 failed"
    rknn.release()

    cfg_path = pathlib.Path(f"{name}.quantization.cfg")
    cfg = cfg_path.read_text()

    # Only tensors belonging to the last module (the detection head) are eligible.
    indices = [int(m) for m in re.findall(r"^    /model\.(\d+)/", cfg, re.MULTILINE)]
    head_prefix = f"/model.{max(indices)}/"

    names = re.findall(r"^    ([^\s:]+):$", cfg, re.MULTILINE)
    selected = [
        n
        for n in names
        if (n.startswith(head_prefix) or not n.startswith("/model."))
        and any(p.search(n) for p in HEAD_PATTERNS)
    ]
    if not selected:
        raise SystemExit("no head tensors matched")

    block = "custom_quantize_layers:\n" + "".join(f"    {n}: float16\n" for n in selected)
    cfg_path.write_text(cfg.replace("custom_quantize_layers: {}\n", block, 1))
    print(f"float16 head tensors ({head_prefix}):")
    for n in selected:
        print(f"  {n}")

    rknn = RKNN(verbose=False)
    assert (
        rknn.hybrid_quantization_step2(
            model_input=f"{name}.model",
            data_input=f"{name}.data",
            model_quantization_cfg=str(cfg_path),
        )
        == 0
    ), "step2 failed"
    return rknn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="basename of the exported ONNX, e.g. yolo26l")
    parser.add_argument("--out", help="output .rknn path (default <model>_hybrid_rk3588.rknn)")
    parser.add_argument("--dataset", default="calib.txt", help="calibration image list")
    args = parser.parse_args()

    out_path = args.out or f"{args.model}_hybrid_rk3588.rknn"
    rknn = build_hybrid(args.model, args.dataset)
    assert rknn.export_rknn(out_path) == 0, "export failed"
    rknn.release()
    print(f"BUILT {out_path}")


if __name__ == "__main__":
    main()
