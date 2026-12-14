"""Small ctypes bridge to the existing PyTorch NVRTC and CUDA Driver libraries.

No compiler/package installation. CUDA C kernels execute on PyTorch's current
stream. Modules remain alive for graph lifetime. API errors are never ignored.
"""

import ctypes as C
import hashlib
from pathlib import Path
import torch


class Compiler:
    def __init__(self):
        torch.cuda.init()
        # Force the runtime to make PyTorch's primary context current before
        # loading a Driver API module (device-property queries do not do this).
        torch.empty(1, device="cuda")
        lib = Path(torch.__file__).parent / "lib"
        self.rtc = C.CDLL(str(lib / "nvrtc64_120_0.dll"))
        self.driver = C.WinDLL("nvcuda.dll")
        p = C.c_void_p
        self.rtc.nvrtcCreateProgram.argtypes = [
            C.POINTER(p),
            C.c_char_p,
            C.c_char_p,
            C.c_int,
            p,
            p,
        ]
        self.rtc.nvrtcCompileProgram.argtypes = [p, C.c_int, C.POINTER(C.c_char_p)]
        for kind in ["PTX", "ProgramLog", "CUBIN"]:
            getattr(self.rtc, "nvrtcGet" + kind + "Size").argtypes = [
                p,
                C.POINTER(C.c_size_t),
            ]
            getattr(self.rtc, "nvrtcGet" + kind).argtypes = [p, p]
        self.rtc.nvrtcDestroyProgram.argtypes = [C.POINTER(p)]
        self.driver.cuModuleLoadData.argtypes = [C.POINTER(p), p]
        self.driver.cuModuleGetFunction.argtypes = [C.POINTER(p), p, C.c_char_p]
        self.driver.cuLaunchKernel.argtypes = (
            [p] + [C.c_uint] * 7 + [p, C.POINTER(p), p]
        )
        self.modules = []

    @staticmethod
    def check(result, operation):
        if result:
            raise RuntimeError(f"{operation}: CUDA/NVRTC error {result}")

    def compile(self, source, names, artifact=None):
        prog = C.c_void_p()
        self.check(
            self.rtc.nvrtcCreateProgram(
                C.byref(prog), source.encode(), b"active_kv.cu", 0, None, None
            ),
            "create",
        )
        arch = "".join(map(str, torch.cuda.get_device_capability()))
        options = [
            f"--gpu-architecture=sm_{arch}".encode(),
            b"--std=c++17",
            b"--fmad=false",
        ]
        result = self.rtc.nvrtcCompileProgram(
            prog, len(options), (C.c_char_p * len(options))(*options)
        )
        size = C.c_size_t()
        self.rtc.nvrtcGetProgramLogSize(prog, C.byref(size))
        log = C.create_string_buffer(size.value)
        self.rtc.nvrtcGetProgramLog(prog, log)
        if result:
            self.rtc.nvrtcDestroyProgram(C.byref(prog))
            raise RuntimeError(log.value.decode())
        self.check(self.rtc.nvrtcGetCUBINSize(prog, C.byref(size)), "cubin_size")
        cubin = C.create_string_buffer(size.value)
        self.check(self.rtc.nvrtcGetCUBIN(prog, cubin), "cubin")
        self.rtc.nvrtcDestroyProgram(C.byref(prog))
        if artifact:
            Path(artifact).write_bytes(cubin.raw)
        module = C.c_void_p()
        self.check(self.driver.cuModuleLoadData(C.byref(module), cubin), "module_load")
        self.modules.append(module)
        result = {}
        for name in names:
            function = C.c_void_p()
            self.check(
                self.driver.cuModuleGetFunction(
                    C.byref(function), module, name.encode()
                ),
                name,
            )
            result[name] = function
        return result

    def launch(self, function, grid, block, args, shared=0):
        values = [
            C.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args
        ]
        pointers = (C.c_void_p * len(values))(
            *[C.cast(C.byref(v), C.c_void_p) for v in values]
        )
        self.check(
            self.driver.cuLaunchKernel(
                function,
                *grid,
                *block,
                shared,
                C.c_void_p(torch.cuda.current_stream().cuda_stream),
                pointers,
                None,
            ),
            "launch",
        )
