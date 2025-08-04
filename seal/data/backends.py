import warnings


def check_backend(backend_name: str, check_fn) -> bool:
    try:
        check_fn()
        return True
    except ImportError:
        return False
    except Exception as e:
        warnings.warn(f"Backend '{backend_name}' failed due to: {e}")
        return False

def _check_torchcodec():
    import torchcodec.decoders  # noqa: F401
    import torchvision.transforms.v2.functional  # noqa: F401

def _check_torchvision():
    import torchvision.transforms.v2.functional  # noqa: F401
    from torchvision.io import VideoReader  # noqa: F401

def _check_decord():
    import decord
    decord.bridge.set_bridge('torch')

def _check_opencv():
    import cv2  # noqa: F401

BACKEND_CHECKS = {
    "torchcodec": _check_torchcodec,
    "decord": _check_decord,
    "opencv": _check_opencv,
    "torchvision": _check_torchvision,
}

available_backends = {
    name: check_backend(name, check_fn)
    for name, check_fn in BACKEND_CHECKS.items()
}
