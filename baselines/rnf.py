"""RNF with same-label, opposite-group pairs and frozen teacher logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def pair_indices(labels, attrs, generator):
    pairs = torch.arange(len(labels))
    valid = torch.zeros(len(labels), dtype=torch.bool)
    for label in (0, 1):
        for attr in (0, 1):
            source = torch.where((labels == label) & (attrs == attr))[0]
            target = torch.where((labels == label) & (attrs != attr))[0]
            if len(source) and len(target):
                chosen = torch.randint(len(target), (len(source),), generator=generator)
                pairs[source] = target[chosen]
                valid[source] = True
    return pairs, valid


def rnf_predict(z, y, a, teacher_logits, test, seed):
    generator = torch.Generator().manual_seed(seed + 17)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(z).float(),
            torch.from_numpy(y).long(),
            torch.from_numpy(a).long(),
            torch.from_numpy(teacher_logits).float(),
        ),
        batch_size=64,
        shuffle=True,
        generator=generator,
    )
    torch.manual_seed(seed + 101)
    head = nn.Linear(z.shape[1], 2)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    for epoch in range(4):
        head.train()
        for features, labels, attrs, logits in loader:
            pairs, valid = pair_indices(labels, attrs, generator)
            if not torch.any(valid):
                continue
            teacher_prob = F.softmax(logits / 5.0, dim=1)
            midpoint = 0.5 * (features + features[pairs])
            soft_target = 0.5 * (teacher_prob + teacher_prob[pairs])
            midpoint_prob = F.softmax(head(midpoint) / 5.0, dim=1)
            neutralization = F.mse_loss(midpoint_prob[valid], soft_target[valid])
            consistency = midpoint_prob.new_zeros(())
            for interpolation in (0.6, 0.7, 0.8, 0.9):
                augmented = interpolation * features + (1.0 - interpolation) * features[pairs]
                augmented_prob = F.softmax(head(augmented) / 5.0, dim=1)
                # The official implementation uses a sum, not a mean, here.
                consistency = consistency + torch.abs(
                    augmented_prob[valid] - midpoint_prob[valid]
                ).sum()
            loss = neutralization + 0.035 * consistency
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    head.eval()
    with torch.no_grad():
        return head(torch.from_numpy(test)).argmax(dim=1).numpy()
