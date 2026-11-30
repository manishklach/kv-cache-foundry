"""A stale slot or physical-order gather changes attention after page reuse."""
import unittest
from types import SimpleNamespace

import torch

from budget_cache import BudgetCache


class BudgetCacheTest(unittest.TestCase):
    def test_protected_history_can_keep_an_older_unpinned_page(self):
        cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
        for policy, victim in (("pinned_recent", 1), ("pinned_past", 2)):
            cache = BudgetCache(cfg, 64, 3, policy, [])
            for start in (0, 16, 32):
                keys = cache.prepare(start, start + 16)
                if cache.uses_history:
                    probabilities = torch.zeros(1, 1, len(keys))
                    probabilities[0, 0, min(16, len(keys)-1)] = 1
                    cache.observe(probabilities)
            cache.prepare(48, 64)
            self.assertEqual(cache.events, [dict(step=48, evicted=victim, admitted=3)])
            self.assertIn(0, cache.page_ids.tolist())

    def test_fact_pin_starts_at_admission_and_survives_reuse(self):
        cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
        for fact in (2, 3):
            cache = BudgetCache(cfg, 96, 3, "pinned_recent", [], fact_page=fact)
            for page in range(6):
                cache.prepare(page*16, (page+1)*16)
                resident = cache.page_ids.tolist()
                self.assertEqual(fact in resident, page >= fact)
                self.assertIn(0, resident)
            self.assertEqual(sorted(resident), [0, fact, 5])

    def test_novelty_uses_only_prior_tokens_at_eviction(self):
        cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
        cache = BudgetCache(cfg, 80, 3, "pinned_novelty", [])
        for page, token in enumerate([7, 7, 8, 9, 7]):
            start = page * 16
            cache.prepare(start, start + 16)
            if page == 3:
                self.assertEqual(cache.events[-1]["eligible_scores"], {1: 0, 2: 16})
            cache.record_novelty(start, torch.full((16,), token))
        self.assertEqual([e["evicted"] for e in cache.events], [1, 2])
        self.assertEqual(cache.opening_ids, {7})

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
