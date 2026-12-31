"""TensorRT 10, fixed shape, one local stream. Only deserialize local builds."""

import sys
from pathlib import Path

import torch
import tensorrt_bindings as trt

LOGGER = trt.Logger(trt.Logger.WARNING)


def build(graph, plan, half):
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse(graph.read_bytes()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if half:
        config.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("build failed")
    plan.write_bytes(bytes(blob))
    print(plan.name, plan.stat().st_size, flush=True)


class Engine:
    def __init__(self, path):
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if not self.engine:
            raise RuntimeError("load failed")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.current_stream()
        self.buffers = {}
        for name, shape in [("image", (1, 3, 416, 416)), ("dense", (1, 3549, 85))]:
            if tuple(self.engine.get_tensor_shape(name)) != shape:
                raise ValueError(name)
            dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[
                self.engine.get_tensor_dtype(name)
            ]
            self.buffers[name] = torch.empty(shape, device="cuda", dtype=dtype)
            if not self.context.set_tensor_address(name, self.buffers[name].data_ptr()):
                raise RuntimeError("binding failure")

    def __call__(self, x):
        self.buffers["image"].copy_(torch.from_numpy(x))
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("execution failed")
        self.stream.synchronize()
        return self.buffers["dense"].float().cpu().numpy()

    def providers(self):
        return {"TensorRT": trt.__version__, "layers": self.engine.num_layers}


if __name__ == "__main__":
    print(trt.__version__, flush=True)
    out = Path(sys.argv[2])
    out.mkdir()
    for name in ("nano", "tiny"):
        for bits in (32, 16):
            key = name + str(bits)
            plan = out / (key + ".plan")
            prior = Path(sys.argv[3]) / plan.name if len(sys.argv) > 3 else None
            if prior and prior.is_file() and prior.with_suffix(".json").is_file():
                # Explicit local recovery only, paired with the same graph inputs.
                plan.write_bytes(prior.read_bytes())
                print("restoring", plan.name, flush=True)
            else:
                build(Path(sys.argv[1]) / (key + ".onnx"), plan, bits == 16)
            net = Engine(plan)
            inspector = net.engine.create_engine_inspector()
            (out / (key + ".json")).write_text(
                inspector.get_engine_information(trt.LayerInformationFormat.JSON)
            )
            del inspector, net
