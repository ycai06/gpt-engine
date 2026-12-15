"""One optimizer update, optionally replayed as a fixed-shape CUDA graph."""

import torch
from torch.nn import functional as F


class TrainingStep:
    def __init__(self, model, optimizer, backend, graph=False):
        self.model = model
        self.optimizer = optimizer
        self.backend = backend
        self.enabled = graph
        self.graph = None
        self.warmups = 0

    def update(self, pairs):
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        for inputs, targets in pairs:
            logits = self.model(inputs, backend=self.backend)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))
            (loss / len(pairs)).backward()
            losses.append(loss.detach())
        self.optimizer.step()
        return torch.stack(losses).mean()

    def __call__(self, pairs):
        # Warm up on actual training iterations. Each invocation commits one
        # update, including the first replay immediately after graph capture.
        if not self.enabled:
            return self.update(pairs)
        if self.warmups == 0:
            self.buffers = [(x.clone(), y.clone()) for x, y in pairs]
            self.capture_stream = torch.cuda.Stream(device=self.buffers[0][0].device)
        else:
            if len(pairs) != len(self.buffers):
                raise ValueError("CUDA graph microbatch count changed")
            for (x, y), (saved_x, saved_y) in zip(pairs, self.buffers):
                if x.shape != saved_x.shape or y.shape != saved_y.shape:
                    raise ValueError("CUDA graph batch shape changed")
                saved_x.copy_(x)
                saved_y.copy_(y)
        if self.warmups < 3:
            # PyTorch requires side-stream warmup. Order the input copies before
            # the update and the next caller-side use of the model after it.
            caller = torch.cuda.current_stream(self.capture_stream.device)
            self.capture_stream.wait_stream(caller)
            try:
                with torch.cuda.stream(self.capture_stream):
                    loss = self.update(self.buffers)
            finally:
                caller.wait_stream(self.capture_stream)
            loss.record_stream(caller)
            self.warmups += 1
            return loss
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.capture_stream):
                self.static_loss = self.update(self.buffers)
            self.graph = graph
        self.graph.replay()
        return self.static_loss
