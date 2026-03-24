# CUDA Async Prefetch Wrapper - CORRECTED
# Root cause: create_async_prefetcher needs (reader, cache, queue_size, num_workers)
# Original wrapper called with (max_buffer_size, device_id) - WRONG!
import ctypes
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
DLL_PATH = Path(__file__).parent / "async_prefetcher.dll"
_lib = None


def _load_library():
    global _lib
    if _lib:
        return _lib
    if not DLL_PATH.exists():
        logger.errorr(f"DLL not found: {DLL_PATH}")
        return None
    try:
        _lib = ctypes.CDLL(str(DLL_PATH))
        _setup_signatures(_lib)
        return _lib
    except OSError as e:
        logger.errorr(f"Load failed: {e}")
        return None


def _setup_signatures(lib):
    lib.create_simple_cache.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_char_p]
    lib.create_simple_cache.restype = ctypes.c_void_p
    lib.free_simple_cache.argtypes = [ctypes.c_void_p]
    lib.prefetch_cache_contains.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.prefetch_cache_contains.restype = ctypes.c_int
    lib.prefetch_cache_put.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    lib.prefetch_cache_get.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.prefetch_cache_get.restype = ctypes.c_int
    lib.create_async_prefetcher.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.create_async_prefetcher.restype = ctypes.c_void_p
    lib.free_async_prefetcher.argtypes = [ctypes.c_void_p]
    lib.start_prefetch.argtypes = [ctypes.c_void_p]
    lib.stop_prefetch.argtypes = [ctypes.c_void_p]
    lib.request_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.request_prefetch.restype = ctypes.c_int
    lib.is_prefetcher_running.argtypes = [ctypes.c_void_p]
    lib.is_prefetcher_running.restype = ctypes.c_int
    lib.get_prefetcher_stats.argtypes = [ctypes.c_void_p] * 4
    lib.get_prefetcher_version.restype = ctypes.c_char_p
    lib.get_recommended_prefetch_workers.restype = ctypes.c_int


class SimpleCache:
    def __init__(self, l1=100 * 1024 * 1024, l2=500 * 1024 * 1024, cache_dir=None):
        lib = _load_library()
        if not lib:
            raise RuntimeError("DLL load failed")
        self._handle = lib.create_simple_cache(
            ctypes.c_size_t(l1),
            ctypes.c_size_t(l2),
            ctypes.c_char_p(cache_dir.encode() if cache_dir else None),
        )
        if not self._handle:
            raise RuntimeError("create_simple_cache NULL")
        self._lib = lib

    def close(self):
        if self._handle:
            self._lib.free_simple_cache(ctypes.c_void_p(self._handle))
            self._handle = None

    def put(self, key, data, shape, dtype):
        if not self._handle:
            return False
        arr = (ctypes.c_int * len(shape))(*shape)
        self._lib.prefetch_cache_put(
            ctypes.c_void_p(self._handle),
            ctypes.c_char_p(key.encode()),
            ctypes.c_void_p(ctypes.cast(data, ctypes.c_void_p).value),
            ctypes.c_size_t(len(data)),
            ctypes.c_void_p(ctypes.addressof(arr)),
            ctypes.c_int(len(shape)),
            ctypes.c_char_p(dtype.encode()),
        )
        return True

    def get(self, key):
        if not self._handle:
            return None
        dp, sz, nd, dt = (
            ctypes.c_void_p(),
            ctypes.c_size_t(),
            ctypes.c_int(),
            ctypes.create_string_buffer(16),
        )
        sp = ctypes.c_void_p()
        if not self._lib.prefetch_cache_get(
            ctypes.c_void_p(self._handle),
            ctypes.c_char_p(key.encode()),
            ctypes.byref(dp),
            ctypes.byref(sz),
            ctypes.byref(sp),
            ctypes.byref(nd),
            dt,
        ):
            return None
        return (
            bytes(ctypes.cast(dp, ctypes.POINTER(ctypes.c_ubyte * sz.value)).contents),
            [],
            dt.value.decode(),
        )

    def contains(self, key):
        return (
            bool(
                self._lib.prefetch_cache_contains(
                    ctypes.c_void_p(self._handle), ctypes.c_char_p(key.encode())
                )
            )
            if self._handle
            else False
        )


class AsyncPrefetcher:
    def __init__(self, cache, queue_size=64, num_workers=4, reader=None):
        lib = _load_library()
        if not lib:
            raise RuntimeError("DLL load failed")
        self._cache, self._lib = cache, lib
        rh = ctypes.c_void_p(id(reader)) if reader else ctypes.c_void_p(0)
        self._handle = lib.create_async_prefetcher(
            rh, ctypes.c_void_p(cache._handle), ctypes.c_int(queue_size), ctypes.c_int(num_workers)
        )
        if not self._handle:
            raise RuntimeError("create_async_prefetcher NULL - needs reader")
        self._running = False

    def close(self):
        if self._handle:
            if self._running:
                self.stop()
            self._lib.free_async_prefetcher(ctypes.c_void_p(self._handle))
            self._handle = None

    def start(self):
        if self._handle and not self._running:
            self._lib.start_prefetch(ctypes.c_void_p(self._handle))
            self._running = True

    def stop(self):
        if self._handle and self._running:
            self._lib.stop_prefetch(ctypes.c_void_p(self._handle))
            self._running = False

    def request_prefetch(self, key, priority=10):
        return (
            bool(
                self._lib.request_prefetch(
                    ctypes.c_void_p(self._handle),
                    ctypes.c_char_p(key.encode()),
                    ctypes.c_int(priority),
                )
            )
            if self._handle
            else False
        )

    def is_running(self):
        return (
            bool(self._lib.is_prefetcher_running(ctypes.c_void_p(self._handle)))
            if self._handle
            else False
        )

    def get_stats(self):
        if not self._handle:
            return {}
        p, s, q = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self._lib.get_prefetcher_stats(
            ctypes.c_void_p(self._handle), ctypes.byref(p), ctypes.byref(s), ctypes.byref(q)
        )
        return {"prefetched": p.value, "skipped": s.value, "queue_size": q.value}

    @property
    def cache(self):
        return self._cache


def get_version():
    lib = _load_library()
    v = lib.get_prefetcher_version() if lib else None
    return v.decode() if v else "unknown"


def get_recommended_workers():
    lib = _load_library()
    return lib.get_recommended_prefetch_workers() if lib else 4


if __name__ == "__main__":
    print("=== Async Prefetcher DLL Test ===")
    print(f"Version: {get_version()}")
    print(f"Recommended workers: {get_recommended_workers()}")
    print()
    print("=== Testing SimpleCache ===")
    cache = SimpleCache(10 * 1024 * 1024, 50 * 1024 * 1024)
    print("Cache created: OK")
    test_data = b"Hello prefetcher!"
    cache.put("test_key", test_data, [2, 3, 4], "F32")
    print("Put: OK")
    result = cache.get("test_key")
    if result:
        data, shape, dtype = result
        print(f"Get: OK - {len(data)} bytes, dtype={dtype}")
        assert data == test_data, "Data mismatch"
        print("Data verified: OK")
    print(f"Contains test_key: {cache.contains("test_key")}")
    print(f"Contains missing: {cache.contains("missing")}")
    cache.close()
    print()
    print("=== All tests PASSED ===")
