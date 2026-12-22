import time
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch


def export_and_benchmark(weights_path="best_unetpp_v3.pth", onnx_path="ovascope_unetpp_v3.onnx", img_size=384, n_runs=30):
    model = smp.UnetPlusPlus(encoder_name="efficientnet-b3", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval().cpu()

    dummy_input = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        dynamo=False,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"Exported ONNX model to {onnx_path}")

    # Benchmark PyTorch CPU
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy_input)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(dummy_input)
    pt_ms = (time.perf_counter() - t0) / n_runs * 1000

    # Benchmark ONNX Runtime CPU
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_input = {"input": dummy_input.numpy()}
    for _ in range(5):
        _ = session.run(None, ort_input)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = session.run(None, ort_input)
    ort_ms = (time.perf_counter() - t0) / n_runs * 1000

    print(f"PyTorch CPU:      {pt_ms:.2f} ms/image")
    print(f"ONNX Runtime CPU: {ort_ms:.2f} ms/image")
    print(f"Speedup:          {pt_ms / ort_ms:.2f}x ({(1 - ort_ms / pt_ms) * 100:.1f}% lower latency)")


if __name__ == "__main__":
    export_and_benchmark()
