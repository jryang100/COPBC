"""Training for Base and CFair (Zhao et al.) in the paper's CPU configuration."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def batches(seed, size, *tensors):
    def gather(indices):
        ids = torch.as_tensor(indices, dtype=torch.long)
        return tuple(t.index_select(0, ids) for t in tensors)

    return torch.utils.data.DataLoader(
        range(len(tensors[0])), batch_size=size, shuffle=True, collate_fn=gather,
        generator=torch.Generator().manual_seed(seed))


def encode(x, y, test, seed):
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(x.shape[1], 50), nn.ReLU())
    model = nn.Sequential(encoder, nn.Linear(50, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train = torch.from_numpy(x)
    loader = batches(seed, 256, train, torch.from_numpy(y))
    for _ in range(30):
        for xb, yb in loader:
            optimizer.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return (encoder(train).numpy(), encoder(torch.from_numpy(test)).numpy(),
                model(train).numpy())


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -grad


def inverse_frequency(values):
    counts = np.bincount(values, minlength=2).astype(float)
    if np.any(counts == 0):
        raise ValueError("CFair requires nonempty group-label cells.")
    return torch.tensor(1.0 / (counts / counts.sum()), dtype=torch.float32)


def cfair_predict(x, y, group, test, seed):
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(x.shape[1], 50), nn.ReLU())
    task = nn.Linear(50, 2)
    # Initialize both hidden layers before either output layer.
    hidden = nn.ModuleList([nn.Linear(50, 50) for _ in range(2)])
    output = nn.ModuleList([nn.Linear(50, 2) for _ in range(2)])
    network = nn.ModuleList([encoder, task, hidden, output])
    optimizer = torch.optim.Adadelta(network.parameters(), lr=1.0)
    loader = batches(seed, 512, torch.from_numpy(x), torch.from_numpy(y),
                     torch.from_numpy(group))
    target_weight = inverse_frequency(y)
    weights = [inverse_frequency(group[y == k]) for k in (0, 1)]
    for _ in range(50):
        for xb, yb, gb in loader:
            optimizer.zero_grad()
            z = encoder(xb)
            logits = F.log_softmax(task(z), dim=1)
            adversary = Reverse.apply(z)
            losses = []
            for k in (0, 1):
                mask = yb == k
                if mask.any():
                    scores = output[k](F.relu(hidden[k](adversary[mask])))
                    losses.append(F.nll_loss(F.log_softmax(scores, dim=1),
                                             gb[mask], weight=weights[k]))
            loss = F.nll_loss(logits, yb, weight=target_weight) + torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
    network.eval()
    with torch.no_grad():
        logits = task(encoder(torch.from_numpy(test)))
        return F.log_softmax(logits, dim=1).exp().argmax(dim=1).numpy()
