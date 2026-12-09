"""Real MNIST federated training (numpy only, no torch needed).

Model: softmax regression, the same as Part A's LogisticRegressionMNIST
(nn.Linear(784, 10)): parameters are flattened as W (10 x 784, row-major)
followed by b (10), so d = 7850.
"""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",       # torchvision's mirror
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {   # official MD5s (same as torchvision)
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MEAN, STD = 0.1307, 0.3081


def _download(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = root / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == md5:
            continue
        for mirror in MIRRORS:
            try:
                urllib.request.urlretrieve(mirror + name, path)
            except Exception as e:      # try the next mirror
                print(f"  download from {mirror} failed: {e}")
                continue
            if hashlib.md5(path.read_bytes()).hexdigest() == md5:
                break
        else:
            raise RuntimeError(f"could not download {name}; place it in {root} manually")


def _idx(path: Path):
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(root, pool=1):
    """Returns (Xtr, ytr, Xte, yte), normalised like torchvision ((x/255 - 0.1307) / 0.3081).

    pool > 1 average-pools the 28x28 image (pool=2 -> 14x14) to shrink the model.
    """
    root = Path(root)
    _download(root)
    out = []
    for img, lab in (("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
                     ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")):
        X = _idx(root / img).astype(np.float64) / 255.0
        if pool > 1:
            s = 28 // pool
            X = X[:, :s * pool, :s * pool].reshape(-1, s, pool, s, pool).mean(axis=(2, 4))
        X = ((X - MEAN) / STD).reshape(len(X), -1)
        out += [X, _idx(root / lab).astype(np.int64)]
    return tuple(out)


def split_iid(n_samples, n_clients, seed):
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n_samples), n_clients)


class SoftmaxRegression:
    def __init__(self, n_features, n_classes=10, seed=0):
        self.f, self.c = n_features, n_classes
        rng = np.random.default_rng(seed)
        bound = 1.0 / np.sqrt(n_features)          # torch nn.Linear default init
        W = rng.uniform(-bound, bound, size=(n_classes, n_features))
        b = rng.uniform(-bound, bound, size=n_classes)
        self.params = np.concatenate([W.ravel(), b])

    @property
    def dim(self):
        return self.params.size

    def _unpack(self, flat):
        return flat[: self.c * self.f].reshape(self.c, self.f), flat[self.c * self.f:]

    def logits(self, flat, X):
        W, b = self._unpack(flat)
        return X @ W.T + b

    def local_train(self, X, y, lr, batch_size, epochs, rng):
        """SGD on one client's data starting from the global model; returns the update delta."""
        flat = self.params.copy()
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                xb, yb = X[idx], y[idx]
                z = self.logits(flat, xb)
                z -= z.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                p[np.arange(len(yb)), yb] -= 1.0          # dLoss/dz for cross-entropy
                p /= len(yb)
                gW = p.T @ xb
                gb = p.sum(axis=0)
                flat -= lr * np.concatenate([gW.ravel(), gb])
        return flat - self.params

    def evaluate(self, X, y):
        z = self.logits(self.params, X)
        acc = float((z.argmax(axis=1) == y).mean())
        z = z - z.max(axis=1, keepdims=True)
        loss = float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]))
        return acc, loss
