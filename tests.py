import numpy as np
from data import samples

if __name__ == "__main__":
 a, train, valid, test = samples(2, 2, 256)
 A, Z, y = train
 print(A.shape, Z.shape, y.shape, y[:3])
 assert np.all((0.1 <= y) & (y <= 0.9))
