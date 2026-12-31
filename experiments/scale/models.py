import torch
from torch import nn


def mlp(d):
    # nn.Sequential feeds the output of each layer into the next one
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def tensors(data, name):
    A, Z, y = data

    # Select the input format for each model
    U = {"A": 2 * A.reshape(len(A), -1) - 1, "B": Z, "C": A}[name]

    # Convert the NumPy arrays to single-precision tensors
    return tuple(torch.as_tensor(x, dtype=torch.float32) for x in (U, y))


class MatrixNet(nn.Module):
    def __init__(self, m, H):
        super().__init__()

        # nn.Parameter marks these matrices as trainable
        self.U = nn.Parameter(torch.randn(H, m) / m**0.5)
        self.W = nn.Parameter(torch.randn(H, m) / m**0.5)

        self.out = nn.Linear(m + 2 * H, 1)

    def forward(self, A):
        AT = A.transpose(-1, -2)
        S, L = (A + AT) / 2, (A - AT) / 2

        def pool(weights, parts):
            M = torch.einsum("hi,birs->bhrs", weights, parts)
            return M.square().mean(dim=(-2, -1))

        t = A.diagonal(dim1=-2, dim2=-1).mean(dim=-1)

        # Traces and squared norms are the inputs of the output layer
        x = torch.cat([t, pool(self.U, S), pool(self.W, L)], dim=1)

        return self.out(x)
