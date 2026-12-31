import numpy as np
from invariants import traces

# Trace features
if __name__ == "__main__":
    A0 = np.array([[[[0., 1.], [0., 0.]], [[0., 0.], [1., 0.]]]])
    z0 = [-1, -1, -1, -0.5, -1, -0.5, -1, -0.5]
    np.testing.assert_allclose(traces(A0), [z0])
    print("Trace checks passed")

# Shapes and range of the labels
from data import samples

if __name__ == "__main__":
    a, train, valid, test = samples(2, 2, 256)
    A, Z, y = train
    print(A.shape, Z.shape, y.shape, y[:3])
    assert np.all((0.1 <= y) & (y <= 0.9))

# Models A and B, and an affine fit of the labels
from models import mlp, tensors
import torch

if __name__ == "__main__":
    for name in ("A", "B"):
        U, labels = tensors(train, name)
        torch.manual_seed(11)
        net = mlp(U.shape[1])
        assert net(U).squeeze(-1).shape == labels.shape
        print(name, tuple(U.shape), sum(p.numel() for p in net.parameters()))
    D = np.column_stack([np.ones(len(Z)), Z])
    c, _, rank, _ = np.linalg.lstsq(D, y, rcond=None)
    assert rank == D.shape[1]
    pred = c[0] + valid[1] @ c[1:]
    print(rank, np.max(np.abs(pred - valid[2])))

# Model C
from models import MatrixNet

if __name__ == "__main__":
    U, labels = tensors(train, "C")
    net = MatrixNet(m=2, H=2)
    assert net(U).squeeze(-1).shape == labels.shape
    print("C", tuple(U.shape), sum(p.numel() for p in net.parameters()))

from targets import values


# Conjugate each test tuple by a random permutation and a random orthogonal matrix
def transformed(test, a, seed):
    A, Z, y = test
    B, _, n, _ = A.shape
    rng = np.random.default_rng(seed)
    P = np.stack([np.eye(n)[rng.permutation(n)] for _ in range(B)])
    Q, R = np.linalg.qr(rng.normal(size=(B, n, n)))
    signs = np.where(R.diagonal(axis1=1, axis2=2) < 0, -1., 1.)
    out = {}
    for kind, G in [("perm", P), ("orth", Q * signs[:, None, :])]:
        g = G[:, None, :, :]
        Ag = g @ A @ g.swapaxes(-1, -2)
        Zg = traces(Ag)
        np.testing.assert_allclose(Zg, Z, rtol=0, atol=1e-10)
        np.testing.assert_allclose(values(Zg, a), y, rtol=0, atol=1e-10)
        out[kind] = (Ag, Zg, y)
    return out


@torch.no_grad()
def predict(net, data, name):
    U, _ = tensors(data, name)
    return net(U).squeeze(-1).numpy()


def changes(net, name, base, moved):
    scores = {}
    for kind, data in moved.items():
        diff = np.abs(predict(net, data, name) - base)
        scores[kind] = float(diff.mean())
        if name in ("B", "C"):
            assert diff.max() < 1e-5
    return scores
