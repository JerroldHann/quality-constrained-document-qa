from contextlib import contextmanager
from copy import copy
from unittest.mock import patch
import time


def storage_bytes(output):
    tensors = [
        output.last_hidden_state,
        output.pooler_output,
        *output.deepstack_features,
    ]
    return sum(tensor.nbytes for tensor in tensors if tensor is not None)


class VisionReuse:
    """Cache a single frozen vision forward for the current PDF page and cap."""

    def __init__(self, model, enabled, checkpoint_hash):
        self.visual = model.model.visual
        self.original = self.visual.forward
        self.enabled = enabled
        self.entry = None
        self.checkpoint_hash = checkpoint_hash
        self.hits = self.misses = 0
        self.kept_bytes = 0
        self.seconds = 0.0

    @contextmanager
    def bind(self, image_identity, size):
        def forward(pixels, *, grid_thw, **kwargs):
            start = time.perf_counter()
            key = (
                image_identity,
                size,
                self.checkpoint_hash,
                tuple(map(tuple, grid_thw.tolist())),
                pixels.device,
                pixels.dtype,
                self.visual.training,
            )
            if self.enabled and self.entry is not None and self.entry[0] == key:
                self.hits += 1
                self.seconds += time.perf_counter() - start
                return copy(self.entry[1])
            self.misses += 1
            result = self.original(pixels, grid_thw=grid_thw, **kwargs)
            if self.enabled:
                # The outer Qwen forward replaces pooler_output with a split
                # tuple. Cache a separate wrapper around the same tensors.
                self.entry = (key, copy(result))
                self.kept_bytes = storage_bytes(result)
            self.seconds += time.perf_counter() - start
            return result

        if self.enabled:
            with patch.object(self.visual, "forward", forward):
                yield
        else:
            yield
