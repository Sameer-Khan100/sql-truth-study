"""An attention cache with fixed memory.

The library's own cache builds a new, slightly longer tensor for every token. On a Mac each of
these sizes stays reserved, until the computer runs out of memory. Here the room for the whole
answer is reserved once and then filled.
"""

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer


class ReservedLayer(DynamicLayer):
    def __init__(self, keys: torch.Tensor, values: torch.Tensor, rows: int, room: int) -> None:
        super().__init__()
        self.length = keys.shape[-2]
        self.key_store, self.value_store = (self._reserve(t, rows, room) for t in (keys, values))
        self.device = keys.device
        self.is_initialized = True
        self._show()

    def _reserve(self, start: torch.Tensor, rows: int, room: int) -> torch.Tensor:
        _, heads, length, size = start.shape
        store = start.new_empty((rows, heads, length + room, size))
        store[:, :, :length] = start  # one prompt, repeated for every row
        return store

    def _show(self) -> None:
        self.keys = self.key_store[:, :, : self.length]
        self.values = self.value_store[:, :, : self.length]

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = self.length + key_states.shape[-2]
        self.key_store[:, :, self.length : end] = key_states
        self.value_store[:, :, self.length : end] = value_states
        self.length = end
        self._show()
        return self.keys, self.values


def same_content(cache: DynamicCache) -> DynamicCache:
    """A second cache that starts with the same tensors. Adding to it leaves the first one alone."""
    copy = DynamicCache()
    for index, layer in enumerate(cache.layers):
        copy.update(layer.keys, layer.values, index)
    return copy


def with_room(cache: DynamicCache, rows: int, room: int) -> DynamicCache:
    reserved = DynamicCache()
    reserved.layers = [ReservedLayer(la.keys, la.values, rows, room) for la in cache.layers]
    return reserved
