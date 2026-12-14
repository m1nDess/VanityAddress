"""Minimal ctypes bindings for the CUDA driver API (nvcuda.dll) and NVRTC.

No CUDA toolkit or C++ compiler is needed: kernels are compiled at runtime by
NVRTC (pip package nvidia-cuda-nvrtc) straight to SASS for the installed GPU.
"""
import ctypes
import glob
import os
import sys
from ctypes import byref, c_char_p, c_int, c_size_t, c_uint, c_void_p, c_float

CUdeviceptr = ctypes.c_uint64


class CudaError(RuntimeError):
    pass


def _find_nvrtc():
    roots = [os.path.join(p, "nvidia") for p in sys.path if p and os.path.isdir(os.path.join(p, "nvidia"))]
    for root in roots:
        for dll in glob.glob(os.path.join(root, "**", "nvrtc64_*.dll"), recursive=True):
            return dll
    raise CudaError("NVRTC not found. Run: pip install nvidia-cuda-nvrtc")


_drv = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
_nvrtc_path = _find_nvrtc()
if os.name == "nt":
    _nvrtc_dir = os.path.dirname(_nvrtc_path)
    os.add_dll_directory(_nvrtc_dir)
    os.environ["PATH"] = _nvrtc_dir + os.pathsep + os.environ.get("PATH", "")
    # nvrtc loads its builtins DLL by bare name; preload it so the lookup succeeds.
    for _b in glob.glob(os.path.join(_nvrtc_dir, "nvrtc-builtins64_*.dll")):
        ctypes.CDLL(_b)
_nvrtc = ctypes.CDLL(_nvrtc_path)


def _check(res, what):
    if res != 0:
        msg = c_char_p()
        _drv.cuGetErrorString(res, byref(msg))
        raise CudaError(f"{what} failed: {res} {msg.value.decode() if msg.value else ''}")


def _nvcheck(res, what):
    if res != 0:
        _nvrtc.nvrtcGetErrorString.restype = c_char_p
        raise CudaError(f"{what} failed: {_nvrtc.nvrtcGetErrorString(res).decode()}")


# CUdevice_attribute values
ATTR_MAX_THREADS_PER_BLOCK = 1
ATTR_MULTIPROCESSOR_COUNT = 16
ATTR_CLOCK_RATE = 13
ATTR_CC_MAJOR = 75
ATTR_CC_MINOR = 76
ATTR_MAX_REGS_PER_SM = 82
ATTR_MAX_THREADS_PER_SM = 39

# CUfunction_attribute values
FATTR_NUM_REGS = 4
FATTR_LOCAL_SIZE = 3
FATTR_MAX_THREADS = 0


class Device:
    def __init__(self, ordinal=0):
        _check(_drv.cuInit(0), "cuInit")
        self.dev = c_int()
        _check(_drv.cuDeviceGet(byref(self.dev), ordinal), "cuDeviceGet")
        name = ctypes.create_string_buffer(256)
        _check(_drv.cuDeviceGetName(name, 256, self.dev), "cuDeviceGetName")
        self.name = name.value.decode()
        self.cc = (self.attr(ATTR_CC_MAJOR), self.attr(ATTR_CC_MINOR))
        self.sm_count = self.attr(ATTR_MULTIPROCESSOR_COUNT)
        self.max_threads_per_sm = self.attr(ATTR_MAX_THREADS_PER_SM)
        self.ctx = c_void_p()
        _check(_drv.cuDevicePrimaryCtxRetain(byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        self.make_current()

    def make_current(self):
        _check(_drv.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def attr(self, a):
        v = c_int()
        _check(_drv.cuDeviceGetAttribute(byref(v), a, self.dev), "cuDeviceGetAttribute")
        return v.value

    @property
    def arch(self):
        return f"sm_{self.cc[0]}{self.cc[1]}"

    def synchronize(self):
        _check(_drv.cuCtxSynchronize(), "cuCtxSynchronize")


def nvrtc_version():
    major, minor = c_int(), c_int()
    _nvcheck(_nvrtc.nvrtcVersion(byref(major), byref(minor)), "nvrtcVersion")
    return major.value, minor.value


def compile_cubin(source: str, arch: str, options=(), name="kernel.cu", headers=None):
    """Compile CUDA C++ source to a CUBIN for `arch` (e.g. sm_120). Returns (cubin, log)."""
    prog = c_void_p()
    headers = headers or {}
    hnames = (c_char_p * len(headers))(*[k.encode() for k in headers])
    hsrcs = (c_char_p * len(headers))(*[v.encode() for v in headers.values()])
    _nvcheck(_nvrtc.nvrtcCreateProgram(byref(prog), source.encode(), name.encode(),
                                       len(headers), hsrcs, hnames), "nvrtcCreateProgram")
    try:
        opts = [f"--gpu-architecture={arch}", "--std=c++17"] + list(options)
        copts = (c_char_p * len(opts))(*[o.encode() for o in opts])
        res = _nvrtc.nvrtcCompileProgram(prog, len(opts), copts)
        logsize = c_size_t()
        _nvrtc.nvrtcGetProgramLogSize(prog, byref(logsize))
        log = ctypes.create_string_buffer(logsize.value)
        _nvrtc.nvrtcGetProgramLog(prog, log)
        log = log.value.decode(errors="replace")
        if res != 0:
            raise CudaError(f"NVRTC compile error:\n{log}")
        size = c_size_t()
        _nvcheck(_nvrtc.nvrtcGetCUBINSize(prog, byref(size)), "nvrtcGetCUBINSize")
        cubin = ctypes.create_string_buffer(size.value)
        _nvcheck(_nvrtc.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
        return cubin.raw, log
    finally:
        _nvrtc.nvrtcDestroyProgram(byref(prog))


class Module:
    def __init__(self, cubin: bytes):
        self.mod = c_void_p()
        self._img = ctypes.create_string_buffer(cubin, len(cubin))
        _check(_drv.cuModuleLoadData(byref(self.mod), self._img), "cuModuleLoadData")

    def function(self, name):
        f = c_void_p()
        _check(_drv.cuModuleGetFunction(byref(f), self.mod, name.encode()), f"cuModuleGetFunction({name})")
        return Function(f, name)

    def global_ptr(self, name):
        ptr, size = CUdeviceptr(), c_size_t()
        _check(_drv.cuModuleGetGlobal_v2(byref(ptr), byref(size), self.mod, name.encode()), f"cuModuleGetGlobal({name})")
        return ptr.value, size.value

    def unload(self):
        if self.mod:
            _drv.cuModuleUnload(self.mod)
            self.mod = None


class Function:
    def __init__(self, handle, name):
        self.h = handle
        self.name = name

    def attr(self, a):
        v = c_int()
        _check(_drv.cuFuncGetAttribute(byref(v), a, self.h), "cuFuncGetAttribute")
        return v.value

    @property
    def num_regs(self):
        return self.attr(FATTR_NUM_REGS)

    @property
    def local_bytes(self):
        return self.attr(FATTR_LOCAL_SIZE)

    def occupancy_blocks(self, block):
        n = c_int()
        _check(_drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(byref(n), self.h, block, c_size_t(0)),
               "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        return n.value

    def launch(self, grid, block, args, stream=None, shared=0):
        """args: list of ctypes values (c_uint64 for pointers, c_uint32 for ints...)."""
        ptrs = (c_void_p * len(args))(*[ctypes.cast(byref(a), c_void_p) for a in args])
        g = grid if isinstance(grid, tuple) else (grid, 1, 1)
        b = block if isinstance(block, tuple) else (block, 1, 1)
        _check(_drv.cuLaunchKernel(self.h, g[0], g[1], g[2], b[0], b[1], b[2], shared,
                                   stream.h if stream else None, ptrs, None), f"cuLaunchKernel({self.name})")


class Buffer:
    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.ptr = CUdeviceptr()
        _check(_drv.cuMemAlloc_v2(byref(self.ptr), c_size_t(nbytes)), f"cuMemAlloc({nbytes})")

    @property
    def arg(self):
        return ctypes.c_uint64(self.ptr.value)

    def upload(self, data, offset=0, stream=None):
        n = len(data)
        # c_char_p retains the immutable bytes object. The driver receives
        # an explicit length, including any embedded NULs. Keep that owner
        # alive until stream synchronization. Still snapshot mutable buffers.
        if type(data) is bytes:
            src = c_char_p(data)
        elif isinstance(data, ctypes.Array):
            src = data
        else:
            src = (ctypes.c_char * n).from_buffer_copy(data)
        if stream:
            _check(_drv.cuMemcpyHtoDAsync_v2(CUdeviceptr(self.ptr.value + offset), src, c_size_t(n), stream.h), "cuMemcpyHtoDAsync")
            stream.keepalive.append(src)
        else:
            _check(_drv.cuMemcpyHtoD_v2(CUdeviceptr(self.ptr.value + offset), src, c_size_t(n)), "cuMemcpyHtoD")

    def download(self, nbytes=None, offset=0) -> bytes:
        n = self.nbytes - offset if nbytes is None else nbytes
        dst = ctypes.create_string_buffer(n)
        _check(_drv.cuMemcpyDtoH_v2(dst, CUdeviceptr(self.ptr.value + offset), c_size_t(n)), "cuMemcpyDtoH")
        return dst.raw

    def zero(self, nbytes=None, offset=0, stream=None):
        n = self.nbytes - offset if nbytes is None else nbytes
        if stream:
            _check(_drv.cuMemsetD8Async(CUdeviceptr(self.ptr.value + offset), 0, c_size_t(n), stream.h), "cuMemsetD8Async")
        else:
            _check(_drv.cuMemsetD8_v2(CUdeviceptr(self.ptr.value + offset), 0, c_size_t(n)), "cuMemsetD8")

    def free(self):
        if self.ptr.value:
            _drv.cuMemFree_v2(self.ptr)
            self.ptr = CUdeviceptr()

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class Stream:
    def __init__(self):
        self.h = c_void_p()
        _check(_drv.cuStreamCreate(byref(self.h), 1), "cuStreamCreate")  # CU_STREAM_NON_BLOCKING
        self.keepalive = []

    def synchronize(self):
        _check(_drv.cuStreamSynchronize(self.h), "cuStreamSynchronize")
        self.keepalive.clear()

    def query(self):
        """True if all work in the stream has completed."""
        r = _drv.cuStreamQuery(self.h)
        if r == 0:
            return True
        if r == 600:  # CUDA_ERROR_NOT_READY
            return False
        _check(r, "cuStreamQuery")


class Event:
    def __init__(self):
        self.h = c_void_p()
        _check(_drv.cuEventCreate(byref(self.h), 0), "cuEventCreate")

    def record(self, stream=None):
        _check(_drv.cuEventRecord(self.h, stream.h if stream else None), "cuEventRecord")

    def synchronize(self):
        _check(_drv.cuEventSynchronize(self.h), "cuEventSynchronize")

    def elapsed_ms(self, start):
        ms = c_float()
        _check(_drv.cuEventElapsedTime(byref(ms), start.h, self.h), "cuEventElapsedTime")
        return ms.value
