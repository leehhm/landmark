"""Convert local TFLite weights, verify raw outputs, then initialize 29 points."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from model import BlazeFace, expand_to_29
from schema import SCHEMA


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=root / "FreqFLD/assets/face_landmarker.task")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "checkpoints/pretrained")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose another --output to preserve checkpoints")
    torch.set_num_threads(2)
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema
    with zipfile.ZipFile(args.task) as archive:
        content = archive.read("face_detector.tflite")
    fb = schema.Model.GetRootAsModel(content, 0)
    graph = fb.Subgraphs(0)
    arrays = {}
    for i in range(graph.TensorsLength()):
        tensor = graph.Tensors(i)
        name = tensor.Name().decode()
        if not (name.endswith("/Kernel") or name.endswith("/Bias")):
            continue
        dtype = {schema.TensorType.FLOAT16: np.float16, schema.TensorType.FLOAT32: np.float32}[tensor.Type()]
        buffer = fb.Buffers(tensor.Buffer()).DataAsNumpy()
        arrays[name] = np.frombuffer(buffer.tobytes(), dtype=dtype).reshape(tensor.ShapeAsNumpy()).astype(np.float32)
    model = BlazeFace(6).eval()

    def assign(layer, name, depthwise=False):
        weight = arrays[name + "/Kernel"]
        weight = weight.transpose(3, 0, 1, 2) if depthwise else weight.transpose(0, 3, 1, 2)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(weight.copy()))
            layer.bias.copy_(torch.from_numpy(arrays[name + "/Bias"]))

    assign(model.stem, "conv2d")
    for i, block in enumerate(model.blocks):
        assign(block.dw, "depthwise_conv2d" + (f"_{i}" if i else ""), True)
        assign(block.pw, f"conv2d_{i + 1}")
    for level, suffix, count in [("fine", "8", 2), ("coarse", "16", 6)]:
        assign(model.heads[level + "_score"], "classificator_" + suffix)
        for kind, sl in [("box", slice(0, 4)), ("points", slice(4, 16))]:
            layer = model.heads[level + "_" + kind]
            weight = arrays[f"regressor_{suffix}/Kernel"].transpose(0, 3, 1, 2)
            bias = arrays[f"regressor_{suffix}/Bias"]
            weight = weight.reshape(count, 16, *weight.shape[1:])[:, sl].reshape(layer.weight.shape)
            bias = bias.reshape(count, 16)[:, sl].reshape(layer.bias.shape)
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(weight.copy()))
                layer.bias.copy_(torch.from_numpy(bias.copy()))
    interpreter = tf.lite.Interpreter(model_content=content, num_threads=2)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    outputs = interpreter.get_output_details()
    rng = np.random.default_rng(29)
    tests = [np.zeros((1, 128, 128, 3), np.float32),
             rng.uniform(-1, 1, (1, 128, 128, 3)).astype(np.float32)]
    # Include a real face, not just synthetic numerical tests.
    selection = root / "mediapipe/data/blazeface_300w_lp_25_selection.json"
    if selection.exists():
        from geometry import read_rgb, preprocess
        for row in json.loads(selection.read_text())["samples"][::5]:
            x, _, _ = preprocess(read_rgb(row["source"]))
            tests.append(x.permute(1, 2, 0).numpy()[None])
    errors = []
    with torch.inference_mode():
        for x in tests:
            interpreter.set_tensor(inp["index"], x)
            interpreter.invoke()
            expected = {int(o["shape"][-1]): interpreter.get_tensor(o["index"]) for o in outputs}
            reg, cls = model(torch.from_numpy(x.transpose(0, 3, 1, 2).copy()))
            delta = dict(regressors_max_abs=float(np.max(np.abs(reg.numpy() - expected[16]))),
                         logits_max_abs=float(np.max(np.abs(cls.numpy() - expected[1]))))
            errors.append(delta)
            np.testing.assert_allclose(reg.numpy(), expected[16], atol=2e-3, rtol=2e-4)
            np.testing.assert_allclose(cls.numpy(), expected[1], atol=2e-3, rtol=2e-4)
    expanded = expand_to_29(model).eval()
    with torch.inference_mode():
        x = torch.from_numpy(tests[-1].transpose(0, 3, 1, 2).copy())
        r6, c6 = model(x)
        r29, c29 = expanded(x)
        torch.testing.assert_close(c6, c29, atol=0, rtol=0)
        torch.testing.assert_close(r6[..., :4], r29[..., :4], atol=0, rtol=0)
        for old, new in [(0, 26), (1, 27), (3, 28)]:
            torch.testing.assert_close(r6[..., 4 + old * 2:6 + old * 2],
                                       r29[..., 4 + new * 2:6 + new * 2], atol=0, rtol=0)
    provenance = {"task": str(args.task.resolve()), "detector_sha256": hashlib.sha256(content).hexdigest(),
                  "conversion_checks": errors, "detector_box_score_preserved": True}
    args.output.mkdir(parents=True)
    for name, m, n in [("original6.pt", model, 6), ("initialized29.pt", expanded, 29)]:
        torch.save({"model": m.state_dict(), "num_points": n, "schema": SCHEMA if n == 29 else None,
                    "provenance": provenance, "trained_steps": 0, "status": "initialized"}, args.output / name)
    (args.output / "conversion_report.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))
    print(f"Saved {args.output}; initialized29.pt is NOT a trained 29-point model.")


if __name__ == "__main__":
    main()
