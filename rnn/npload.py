"""Read a torch.save file (output/rnn/read/*.pt) with numpy only, so the networks can be read on a machine without
torch. Tensors come back as numpy arrays; everything else as saved."""
import pickle
import zipfile

import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64, "IntStorage": np.int32,
           "BoolStorage": np.bool_, "HalfStorage": np.float16, "ByteStorage": np.uint8}


def load(path):
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    def rebuild(storage, offset, size, stride, *rest):
        if len(size) == 0:
            return storage[offset].copy()
        item = storage.itemsize
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                               strides=tuple(s * item for s in stride)).copy()

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch" and name in _DTYPES:
                return _DTYPES[name]
            if module == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, requires_grad, hooks: data
            return super().find_class(module, name)

        def persistent_load(self, pid):
            _, dtype, key, _, numel = pid
            raw = z.read(f"{root}/data/{key}")
            return np.frombuffer(raw, dtype=dtype)[:numel]

    with z.open(f"{root}/data.pkl") as fh:
        return U(fh).load()
