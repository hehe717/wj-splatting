"""Load the ABI-matched local gsplat binary without importing other projects."""
import importlib.util
from pathlib import Path
import sys
import types


def prepare():
    binary = (Path.home() / 'AppData/Local/torch_extensions/torch_extensions/Cache'
              / 'py313_cu128/gsplat_cuda/gsplat_cuda.pyd')
    if sys.platform != 'win32' or not binary.is_file():
        return None
    spec = importlib.util.spec_from_file_location('gsplat_cuda', str(binary))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if 'arg10:' not in (module.intersect_tile.__doc__ or ''):
        original = module.intersect_tile

        def intersect_tile(*args):
            if len(args) == 11:
                if args[-1]:
                    raise ValueError('Local CUDA binary has no segmented sort')
                args = args[:-1]
            return original(*args)

        module.intersect_tile = intersect_tile
    sys.modules['gsplat_cuda'] = module
    shim = types.ModuleType('gsplat.cuda._backend')
    shim._C = module
    sys.modules['gsplat.cuda._backend'] = shim
    return str(binary)
