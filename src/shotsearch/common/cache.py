"""A least-recently-used cache. Each frontend keeps its thumbnails in one."""
from __future__ import annotations

from collections import OrderedDict


class LruCache:
    """Least-recently-used cache with a budget in bytes (each entry states its cost)."""

    def __init__(self, max_cost: int):
        self.max_cost = max_cost
        self.cost = 0
        self._items: OrderedDict[str, tuple[object, int]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def get(self, key: str):
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[0]

    def put(self, key: str, value, cost: int):
        if key in self._items:
            self.cost -= self._items.pop(key)[1]
        self._items[key] = (value, cost)
        self.cost += cost
        while self.cost > self.max_cost and len(self._items) > 1:
            _, (_, old_cost) = self._items.popitem(last=False)
            self.cost -= old_cost

    def clear(self):
        self._items.clear()
        self.cost = 0
