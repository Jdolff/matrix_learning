import numpy as np
from invariants import traces

if __name__ == "__main__":
    A0 = np.array([[[[0., 1.], [0., 0.]], [[0., 0.], [1., 0.]]]])
    z0 = [-1, -1, -1, -0.5, -1, -0.5, -1, -0.5]

    np.testing.assert_allclose(traces(A0), [z0])
    
    print("Trace checks passed")