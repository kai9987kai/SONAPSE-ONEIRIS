"""Optional local ONNX visual encoder. A fixed graph contract bounds execution."""

import hashlib
import time
from pathlib import Path
import numpy as np
import torch


class OnnxVisualEncoder:
    def __init__(self, path):
        try:
            import onnx
            import onnxruntime as rt
        except ImportError as exc:
            raise ValueError(
                "install onnx and onnxruntime for the local visual adapter"
            ) from exc
        path = Path(path)
        if path.stat().st_size > 2**20:
            raise ValueError("encoder exceeds 1 MiB cap")
        raw = path.read_bytes()
        proto = onnx.load_model_from_string(raw)
        # Validate and rebuild the graph from bounded tensors. Imported metadata,
        # operator attributes and auxiliary graphs never reach the runtime.
        from onnx import numpy_helper

        shapes = {"w1": (256, 48), "b1": (48,), "w2": (48, 2), "b2": (2,)}
        if len(proto.graph.initializer) != 4:
            raise ValueError("requires four encoder tensors")
        arrays = {}
        for tensor in proto.graph.initializer:
            if (
                tensor.name not in shapes
                or tuple(tensor.dims) != shapes[tensor.name]
                or tensor.data_type != onnx.TensorProto.FLOAT
                or tensor.data_location == onnx.TensorProto.EXTERNAL
            ):
                raise ValueError("unsupported local encoder tensor")
            arr = numpy_helper.to_array(tensor)
            if not np.isfinite(arr).all():
                raise ValueError("nonfinite encoder weights")
            arrays[tensor.name] = arr
        if set(arrays) != set(shapes):
            raise ValueError("incomplete encoder tensors")
        rebuilt = encoder_graph(arrays)

        def signature(graph):
            return [
                (n.domain, n.op_type, tuple(n.input), tuple(n.output), len(n.attribute))
                for n in graph.node
            ]

        if signature(proto.graph) != signature(rebuilt.graph):
            raise ValueError("unsupported encoder graph")
        options = rt.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = rt.InferenceSession(
            rebuilt.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        self.digest = hashlib.sha256(raw).hexdigest()
        self.seconds = 0.0
        self.images = 0

    def __call__(self, images):
        if (
            images.ndim != 3
            or tuple(images.shape[1:]) != (16, 16)
            or not 1 <= len(images) <= 512
        ):
            raise ValueError("expected up to 512 native frames")
        x = images.detach().cpu().numpy().astype(np.float32).reshape(-1, 256)
        start = time.perf_counter()
        y = self.session.run(["coordinates"], {"image": x})[0]
        self.seconds += time.perf_counter() - start
        self.images += len(images)
        return torch.from_numpy(y)


def encoder_graph(arrays):
    from onnx import helper as h, numpy_helper as nh, TensorProto

    nodes = [
        h.make_node("MatMul", ["image", "w1"], ["h1"]),
        h.make_node("Add", ["h1", "b1"], ["h2"]),
        h.make_node("Tanh", ["h2"], ["hidden"]),
        h.make_node("MatMul", ["hidden", "w2"], ["p1"]),
        h.make_node("Add", ["p1", "b2"], ["p2"]),
        h.make_node("Tanh", ["p2"], ["coordinates"]),
    ]
    graph = h.make_graph(
        nodes,
        "ONEIRIS-local-visual-encoder",
        [h.make_tensor_value_info("image", TensorProto.FLOAT, [None, 256])],
        [h.make_tensor_value_info("coordinates", TensorProto.FLOAT, [None, 2])],
        [nh.from_array(np.ascontiguousarray(a), k) for k, a in arrays.items()],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    model.ir_version = 8
    return model
