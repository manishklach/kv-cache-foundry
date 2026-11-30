"""A stale slot or physical-order gather changes attention after page reuse."""
import unittest
from types import SimpleNamespace

import torch

from budget_cache import BudgetCache


class BudgetCacheTest(unittest.TestCase):
    def test_reused_slots_preserve_logical_order(self):
        cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
        for policy, victim in (("recent", 0), ("past", 1), ("pinned_recent", 1)):
            with self.subTest(policy=policy):
                events = []
                cache = BudgetCache(cfg, 48, 2, policy, events)
                for start in (0, 16, 32):
                    positions = cache.prepare(start, start + 16)
                    values = torch.arange(start, start+16).view(1, 16, 1).expand(-1, -1, 2)
                    k, v = cache.append_layer(0, start, values, -values)
                    self.assertTrue(torch.equal(k[0, :, 0], positions))
                    self.assertTrue(torch.equal(v, -k))
                    if policy == "past":
                        probabilities = torch.zeros(1, 1, len(positions))
                        probabilities[0, 0, 0] = 1
                        cache.observe(probabilities)
                    cache.length += 16
                self.assertEqual(events, [dict(step=32, evicted=victim, admitted=2)])


if __name__ == "__main__":
    unittest.main()
