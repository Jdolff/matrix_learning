import numpy as np
import torch
from models import MatrixNet
from data import samples


def symmetric(b, m):
    i, j = np.triu_indices(m)
    M = np.zeros((m, m))
    M[i, j] = b / 2

    return M + M.T


# The weights are set by hand here, so PyTorch does not need to track gradients
@torch.no_grad()
def exact_net(a, m):
    b = 0.8 * a / np.abs(a).sum()

    u, v = np.split(b[m:], 2)
    r, U = np.linalg.eigh(symmetric(u + v, m))
    q, W = np.linalg.eigh(symmetric(v - u, m))

    net = MatrixNet(m, m).double()
    net.U.copy_(torch.from_numpy(U.T))
    net.W.copy_(torch.from_numpy(W.T))

    w = np.concatenate([b[:m], r, q])
    net.out.weight.copy_(torch.from_numpy(w[None, :]))
    net.out.bias.fill_(0.5 - b.sum() / 2)

    return net

if __name__ == "__main__":
    for n, m in [(2, 2), (3, 2), (3, 3)]:
        a, _, valid, _ = samples(n, m, 256)
        A, Z, y = valid
        p = exact_net(a, m)(torch.from_numpy(A)).detach().numpy()[:, 0]
        print(n, m, np.max(np.abs(p - y)))
        np.testing.assert_allclose(p, y, rtol=0, atol=1e-10)
