from copy import deepcopy
import torch
def fit(net, train, valid, batch_seed):
    X, y = train
    Xv, yv = valid
    stream = torch.Generator().manual_seed(batch_seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    best, history = float("inf"), []
    for step in range(1, 10001):
        net.train()
        ids = torch.randint(len(y), (64,), generator=stream)
        pred = net(X[ids]).squeeze(-1)
        loss = (pred - y[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            net.eval()
            with torch.no_grad():
                tr = (net(X).squeeze(-1) - y).square().mean().item()
                va = (net(Xv).squeeze(-1) - yv).square().mean().item()
            history.append((step, tr, va))
            if va < best:
                best, at, state = va, step, deepcopy(net.state_dict())
    net.load_state_dict(state)
    
    return net.eval(), at, history
