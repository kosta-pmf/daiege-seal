def apply_legacy_symbolic_patches():
    """
    Call once before torch.onnx.export when exporting a scripted model with dynamo=False.
    Registers:
      - aten::relu / relu_ -> ONNX Relu (no dtype probing)
      - aten::__interpolate / interpolate -> ONNX Resize with 'sizes' and Unsqueeze-13
    """
    import torch
    from torch.onnx import register_custom_op_symbolic
    from torch.onnx import symbolic_helper as sym_help

    # ReLU
    def _relu_no_dtype(g, x):
        return g.op("Relu", x)
    for opset in range(9, 22):
        for name in ("aten::relu", "aten::relu_", "aten::relu.default"):
            try:
                register_custom_op_symbolic(name, _relu_no_dtype, opset)
            except Exception: #nosec B110
                pass #nosec B110

    # Helpers
    def _unsq1(g, x, axis=0):
        axes = g.op("Constant", value_t=torch.tensor([axis], dtype=torch.int64))
        return g.op("Unsqueeze", x, axes)

    def _maybe_const(value, descriptors):
        for d in descriptors:
            try:
                return sym_help._maybe_get_const(value, d)
            except Exception: #nosec B110
                pass #nosec B110
        return None

    def _two_ints(obj):
        if isinstance(obj, (int, float)):
            v = int(obj)
            return v, v
        if torch.is_tensor(obj):
            if obj.dim() == 0:
                v = int(obj.item())
                return v, v
            if obj.dim() == 1 and obj.numel() >= 2:
                return int(obj[-2].item()), int(obj[-1].item())
        if isinstance(obj, (list, tuple)) and len(obj) >= 2:
            return int(obj[-2]), int(obj[-1])
        return None

    def _interpolate_as_sizes(g, input, size, scale_factor, mode,
                              align_corners=None, recompute_scale_factor=None, *extra):
        rank = sym_help._get_tensor_rank(input) or 4
        shape = g.op("Shape", input)
        def G(i): return g.op("Gather", shape, g.op("Constant", value_t=torch.tensor(i, dtype=torch.int64)), axis_i=0)
        keep = [_unsq1(g, G(i)) for i in range(0, rank - 2)]
        H, W = G(rank - 2), G(rank - 1)

        sizes = None
        if not sym_help._is_none(size):
            sc = _maybe_const(size, ["is", "fs"])
            hw = _two_ints(sc) if sc is not None else None
            if hw is not None:
                Hc = g.op("Constant", value_t=torch.tensor([hw[0]], dtype=torch.int64))
                Wc = g.op("Constant", value_t=torch.tensor([hw[1]], dtype=torch.int64))
                sizes = g.op("Concat", *(keep + [Hc, Wc]), axis_i=0)
            else:
                size64 = g.op("Cast", size, to_i=sym_help.cast_pytorch_to_onnx["Long"])
                n = g.op("Shape", size64)
                two = g.op("Constant", value_t=torch.tensor([2], dtype=torch.int64))
                zero = g.op("Constant", value_t=torch.tensor([0], dtype=torch.int64))
                one = g.op("Constant", value_t=torch.tensor([1], dtype=torch.int64))
                start = g.op("Sub", n, two)
                HW = g.op("Slice", size64, start, n, zero, one)
                sizes = g.op("Concat", *(keep + [HW]), axis_i=0)

        if sizes is None:
            sf_const = _maybe_const(scale_factor, ["fs", "f"])
            const_scales = False
            if isinstance(sf_const, (int, float)):
                sy = sx = float(sf_const)
                const_scales = True
            elif isinstance(sf_const, (list, tuple)) and len(sf_const) >= 2:
                sy, sx = float(sf_const[-2]), float(sf_const[-1])
                const_scales = True
            elif torch.is_tensor(sf_const):
                if sf_const.dim() == 0:
                    s = float(sf_const.item())
                    sy = sx = s
                    const_scales = True
                elif sf_const.dim()==1 and sf_const.numel()>=2:
                    sy, sx = float(sf_const[-2].item()), float(sf_const[-1].item())
                    const_scales = True

            if const_scales:
                Hf = g.op("Cast", H, to_i=sym_help.cast_pytorch_to_onnx["Float"])
                Wf = g.op("Cast", W, to_i=sym_help.cast_pytorch_to_onnx["Float"])
                sy_t = g.op("Constant", value_t=torch.tensor(sy, dtype=torch.float32))
                sx_t = g.op("Constant", value_t=torch.tensor(sx, dtype=torch.float32))
                Hout = g.op("Cast", g.op("Floor", g.op("Mul", Hf, sy_t)), to_i=sym_help.cast_pytorch_to_onnx["Long"])
                Wout = g.op("Cast", g.op("Floor", g.op("Mul", Wf, sx_t)), to_i=sym_help.cast_pytorch_to_onnx["Long"])
                sizes = g.op("Concat", *(keep + [_unsq1(g, Hout), _unsq1(g, Wout)]), axis_i=0)
            else:
                sf = scale_factor
                try:
                    sf_shape = g.op("Shape", sf)
                    two = g.op("Constant", value_t=torch.tensor([2], dtype=torch.int64))
                    zero = g.op("Constant", value_t=torch.tensor([0], dtype=torch.int64))
                    one = g.op("Constant", value_t=torch.tensor([1], dtype=torch.int64))
                    start = g.op("Sub", sf_shape, two)
                    hw_sf = g.op("Slice", sf, start, sf_shape, zero, one)
                    sy_t = g.op("Gather", hw_sf, g.op("Constant", value_t=torch.tensor(0, dtype=torch.int64)), axis_i=0)
                    sx_t = g.op("Gather", hw_sf, g.op("Constant", value_t=torch.tensor(1, dtype=torch.int64)), axis_i=0)
                except Exception:
                    sy_t = sx_t = sf
                sy_t = g.op("Cast", sy_t, to_i=sym_help.cast_pytorch_to_onnx["Float"])
                sx_t = g.op("Cast", sx_t, to_i=sym_help.cast_pytorch_to_onnx["Float"])
                Hf = g.op("Cast", H, to_i=sym_help.cast_pytorch_to_onnx["Float"])
                Wf = g.op("Cast", W, to_i=sym_help.cast_pytorch_to_onnx["Float"])
                Hout = g.op("Cast", g.op("Floor", g.op("Mul", Hf, sy_t)), to_i=sym_help.cast_pytorch_to_onnx["Long"])
                Wout = g.op("Cast", g.op("Floor", g.op("Mul", Wf, sx_t)), to_i=sym_help.cast_pytorch_to_onnx["Long"])
                sizes = g.op("Concat", *(keep + [_unsq1(g, Hout), _unsq1(g, Wout)]), axis_i=0)

        roi = g.op("Constant", value_t=torch.tensor([], dtype=torch.float32))
        scales = g.op("Constant", value_t=torch.tensor([], dtype=torch.float32))
        mode_s = sym_help._maybe_get_const(mode, "s")
        if mode_s == "bilinear":
            align = bool(_maybe_const(align_corners, ["b"]) or False)
            return g.op("Resize", input, roi, scales, sizes,
                        mode_s="linear",
                        coordinate_transformation_mode_s=("align_corners" if align else "half_pixel"))
        else:
            return g.op("Resize", input, roi, scales, sizes,
                        mode_s="nearest",
                        coordinate_transformation_mode_s="asymmetric",
                        nearest_mode_s="floor")

    for opset in range(13, 22):
        for name in ("aten::__interpolate", "aten::interpolate"):
            try:
                register_custom_op_symbolic(name, _interpolate_as_sizes, opset)
            except Exception: #nosec B110
                pass #nosec B110
        for name in ("aten::upsample_bilinear2d", "aten::upsample_nearest2d"):
            def _shim(g, input, output_size, *rest):
                if "bilinear" in name:
                    align = rest[0] if len(rest) >= 1 else False
                    return _interpolate_as_sizes(g, input, output_size, None, "bilinear", align, False)
                else:
                    return _interpolate_as_sizes(g, input, output_size, None, "nearest", False, False)
            try:
                register_custom_op_symbolic(name, _shim, opset)
            except Exception: #nosec B110
                pass #nosec B110
