"""Make a single training batch with equal quotas from each dataset."""
import math
from collections import defaultdict

import torch
from torch.utils.data import Sampler


class BalancedDatasetBatchSampler(Sampler):
    def __init__(self, rows, batch_size, seed=29):
        self.groups = defaultdict(list)
        for i, row in enumerate(rows):
            self.groups[row.get('dataset', '300W-LP')].append(i)
        if not self.groups or batch_size < 1 or batch_size % len(self.groups):
            raise ValueError('For balanced-batch, batch size must be a positive multiple of dataset count')
        self.batch_size = batch_size
        self.quota = batch_size // len(self.groups)
        self.steps = math.ceil(len(rows) / batch_size)
        self.seed, self.cycle = seed, 0

    def __len__(self):
        return self.steps

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.cycle)
        self.cycle += 1
        pools = {name: [] for name in self.groups}
        for _ in range(self.steps):
            batch = []
            for name in sorted(self.groups):
                indices = self.groups[name]
                for _ in range(self.quota):
                    if not pools[name]:
                        pools[name] = [indices[i] for i in torch.randperm(len(indices), generator=generator).tolist()]
                    batch.append(pools[name].pop())
            # Avoid a fixed within-batch dataset order.
            yield [batch[i] for i in torch.randperm(len(batch), generator=generator).tolist()]
