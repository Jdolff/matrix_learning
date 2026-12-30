import numpy as np
from invariants import traces

# Passo 2
if __name__ == "__main__":
    A0 = np.array([[[[0., 1.], [0., 0.]], [[0., 0.], [1., 0.]]]])
    z0 = [-1, -1, -1, -0.5, -1, -0.5, -1, -0.5]
    np.testing.assert_allclose(traces(A0), [z0])
    print("Trace checks passed")

# Passo 4
from data import samples
if __name__ == "__main__":
    a, train, valid, test = samples(2, 2, 256)
    A, Z, y = train
    print(A.shape, Z.shape, y.shape, y[:3])
    assert np.all((0.1 <= y) & (y <= 0.9))

# Passo 5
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

from models import MatrixNet
if __name__ == "__main__":
 U, labels = tensors(train, "C")
 net = MatrixNet(m=2, H=2)
 assert net(U).squeeze(-1).shape == labels.shape
 print("C", tuple(U.shape), sum(p.numel() for p in net.parameters()))