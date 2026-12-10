"""List EGL devices (EGL_EXT_device_enumeration) and their CUDA device ids; no context is created."""
import ctypes

egl = ctypes.CDLL("libEGL.so.1")
egl.eglQueryString.restype = ctypes.c_char_p
egl.eglGetProcAddress.restype = ctypes.c_void_p
egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
client_ext = egl.eglQueryString(None, 0x3055)  # EGL_EXTENSIONS on EGL_NO_DISPLAY
print("client extensions:", client_ext.decode() if client_ext else None)

QD = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))
QDA = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))
QDS = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
query_devices = QD(egl.eglGetProcAddress(b"eglQueryDevicesEXT"))
query_attrib = QDA(egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT"))
query_string = QDS(egl.eglGetProcAddress(b"eglQueryDeviceStringEXT"))
n = ctypes.c_int(0)
devs = (ctypes.c_void_p * 32)()
ok = query_devices(32, devs, ctypes.byref(n))
print("eglQueryDevicesEXT ok:", ok, "num devices:", n.value)
for i in range(n.value):
    cuda = ctypes.c_long(-1)
    r = query_attrib(devs[i], 0x323A, ctypes.byref(cuda))  # EGL_CUDA_DEVICE_NV
    exts = query_string(devs[i], 0x3055)
    drm = query_string(devs[i], 0x3233)  # EGL_DRM_DEVICE_FILE_EXT
    print(i, "cuda_dev:", cuda.value if r else None, "drm:", drm.decode() if drm else None,
          "exts:", (exts.decode()[:80] if exts else None))
