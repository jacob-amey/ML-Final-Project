"""Deterministic prediction policies shared by validation, testing and the app."""

import math

import torch


class PredictionScores(torch.nn.Module):
    """Convert a CNN's raw outputs to the selected classification scores.

    The output can be used by cross-entropy and softmax. For the D4 policy it
    contains log probabilities from one network scored across eight views.
    """

    def __init__(self, network, policy=None):
        super().__init__()
        self.network = network
        self.policy = policy or {"name": "single_view"}
        name = self.policy["name"]
        self.temperature = float(self.policy.get("temperature", 1.0))
        self.batch_views = self.policy.get("batch_views", False)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Prediction temperature must be positive and finite")
        self.views = ()
        if name == "d4_probability_mean":
            self.views = tuple(range(8))
        elif name == "d4_subset_probability_mean":
            self.views = tuple(self.policy["views"])
            if (not self.views or any(type(index) is not int or index not in range(8) for index in self.views)
                    or len(set(self.views)) != len(self.views)):
                raise ValueError("Inference views must be distinct indices from 0 through 7")
        bias = None
        if name == "train_prior_quarter":
            counts = self.policy["training_counts"]
            if len(counts) != 177 or any(type(n) is not int or n < 1 for n in counts) or sum(counts) != 59008:
                raise ValueError("The prior policy requires the frozen training counts in class order")
            bias = -.25 * (torch.tensor(counts, dtype=torch.float32) / sum(counts)).log()
        elif name not in {"single_view", "d4_probability_mean", "d4_subset_probability_mean"}:
            raise ValueError(f"Unknown inference policy: {name}")
        if type(self.batch_views) is not bool or (self.batch_views and not self.views):
            raise ValueError("Batching is available only for a multi-view inference policy")
        self.register_buffer("class_bias", bias)

    def forward(self, x):
        if self.views:
            flipped = x.flip(-1) if any(index >= 4 for index in self.views) else None
            transformed = (
                torch.rot90(flipped if index >= 4 else x, index % 4, (-2, -1))
                for index in self.views
            )
            if self.batch_views and x.device.type == 'cpu' and len(x) == 1 and not self.network.training:
                batch = torch.cat(tuple(transformed)).contiguous(memory_format=torch.channels_last)
                views = iter(self.network(batch).log_softmax(1).split(1))
            else:
                views = (self.network(view.contiguous(memory_format=torch.channels_last)).log_softmax(1)
                         for view in transformed)
            aggregate = next(views)
            for scores in views:
                aggregate = torch.logaddexp(aggregate, scores)
            return (aggregate - math.log(len(self.views))) / self.temperature
        scores = self.network(x)
        if self.class_bias is not None:
            scores = scores + self.class_bias
        return scores / self.temperature
