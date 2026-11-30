"""Fixed pool of 16-token KV slots for batch-one page eviction experiments."""
import torch


class BudgetCache:
    page_size = 16

    def __init__(self, cfg, capacity, slots, policy, events=None, fact_page=None):
        if policy not in ("full", "recent", "past", "pinned_recent", "pinned_past", "pinned_novelty") or slots < 1:
            raise ValueError("Invalid cache configuration")
        if policy.startswith("pinned_") and slots < 2:
            raise ValueError("Pinning the opening page requires two slots")
        self.protected = {0} if policy.startswith("pinned_") else set()
        if fact_page is not None:
            if policy != "pinned_recent" or slots < 3 or fact_page <= 0:
                raise ValueError("Fact-page diagnostic needs protected recency and three slots")
            self.protected.add(fact_page)
        self.capacity = capacity
        self.policy = policy
        self.uses_history = policy in ("past", "pinned_past")
        if policy == "pinned_novelty":
            self.opening_ids = set()
        self.events = events
        self.length = 0
        self.data = torch.empty(cfg.num_hidden_layers, 2, slots, cfg.num_key_value_heads,
                                self.page_size, cfg.head_dim)
        self.page_ids = torch.full((slots,), -1, dtype=torch.int64)
        self.scores = torch.zeros(slots, dtype=torch.float64)
        self.gather_peak = 0

    def eviction_score(self, slot):
        return float(self.scores[slot]) if self.uses_history or self.policy == "pinned_novelty" else 0

    def prepare(self, start, end):
        page = start // self.page_size
        if page != (end - 1) // self.page_size:
            raise ValueError("Split input at a page boundary before appending")
        if start % self.page_size == 0:
            free = (self.page_ids < 0).nonzero()
            if len(free):
                self.slot = int(free[0].item())
            else:
                if self.policy == "full":
                    raise ValueError("Full cache exhausted")
                eligible = [i for i in range(len(self.page_ids))
                            if int(self.page_ids[i]) not in self.protected]
                self.slot = min(eligible, key=lambda i: (
                    self.eviction_score(i), int(self.page_ids[i])))
                if self.events is not None:
                    event = dict(step=start, evicted=int(self.page_ids[self.slot]), admitted=page)
                    if self.policy == "pinned_novelty":
                        event["eligible_scores"] = {int(self.page_ids[i]): int(self.scores[i]) for i in eligible}
                    self.events.append(event)
            self.page_ids[self.slot] = page
            self.scores[self.slot] = 0
        self.order = sorted((i for i in range(len(self.page_ids)) if self.page_ids[i] >= 0),
                            key=lambda i: int(self.page_ids[i]))
        self.widths = [min(self.page_size, end - int(self.page_ids[i])*self.page_size) for i in self.order]
        if self.uses_history:
            self.scores *= 0.9
        return torch.cat([torch.arange(int(self.page_ids[i])*self.page_size,
                                       int(self.page_ids[i])*self.page_size + width)
                          for i, width in zip(self.order, self.widths)])

    def record_novelty(self, start, ids):
        tokens = ids.tolist()
        if start < self.page_size:
            self.opening_ids.update(tokens)
        else:
            self.scores[self.slot] += sum(token not in self.opening_ids for token in tokens)

    def append_layer(self, layer, start, k, v):
        offset = start % self.page_size
        dst = self.data[layer, :, self.slot, :, offset:offset+k.shape[1]]
        dst[0].copy_(k)
        dst[1].copy_(v)
        gathered = torch.cat([self.data[layer, :, i, :, :width]
                              for i, width in zip(self.order, self.widths)], dim=2)
        self.gather_peak = max(self.gather_peak, gathered.numel()*gathered.element_size())
        return gathered.unbind(0)

    def observe(self, probabilities):
        mass = probabilities[:, -1, :].mean(0)
        for slot, block in zip(self.order, mass.split(self.widths)):
            self.scores[slot] += block.sum().item() / self.data.shape[0]
