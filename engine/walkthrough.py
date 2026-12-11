"""One inspectable CPU update using the real model and an in-memory example."""

import torch

from .model import Config, GPT
from .train import loss_on


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    data = torch.tensor([list(b"KING")])
    x, y = data[:, :-1], data[:, 1:]
    model = GPT(Config(width=32, heads=2, layers=1, context=8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print("1. Bytes    KING -> inputs", x.tolist(), "targets", y.tolist())
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    print("2. Scores  ", list(logits.shape), "batch x positions x possible next bytes")
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
    print(f"3. Loss     {loss.item():.6f} nats per byte")
    loss.backward()
    print(
        f"4. Gradient {model.head.weight.grad.norm().item():.6f} output weight gradient norm"
    )
    optimizer.step()
    with torch.no_grad():
        after = loss_on(model, (x, y)).item()
    print(
        f"5. Update   {after:.6f} loss on the same three targets after one AdamW step"
    )
    print(
        "This checks learning on one example. Generalization needs separate validation text."
    )


if __name__ == "__main__":
    main()
