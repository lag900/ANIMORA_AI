"""GPU resource manager: VRAM budget, sequential model loading, bounded OOM recovery."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

class InsufficientVRAM(Exception): pass
class OutOfMemoryError(Exception): pass
class OOMRecoveryFailed(Exception): pass

def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, OutOfMemoryError) or "out of memory" in str(exc).lower()

@dataclass
class Loaded:
    name: str
    vram_mb: int
    handle: Any
    unloader: Callable[[Any], None] | None

class GPUResourceManager:
    """Keeps at most what fits in (total - reserve). Loads sequentially, evicting LRU models first."""
    def __init__(self, total_vram_mb: int, reserve_mb: int = 1024, max_oom_retries: int = 2):
        self.budget = max(0, total_vram_mb - reserve_mb)
        self.max_oom_retries = max_oom_retries
        self.loaded: "OrderedDict[str, Loaded]" = OrderedDict()
        self.events: list[str] = []

    @property
    def used_mb(self) -> int:
        return sum(m.vram_mb for m in self.loaded.values())

    def unload(self, name: str) -> None:
        m = self.loaded.pop(name, None)
        if m and m.unloader:
            m.unloader(m.handle)
        if m: self.events.append(f"unload:{name}")

    def unload_all(self) -> None:
        for n in list(self.loaded): self.unload(n)

    def acquire(self, name: str, vram_mb: int, loader: Callable[[], Any],
                unloader: Callable[[Any], None] | None = None) -> Any:
        if name in self.loaded:
            self.loaded.move_to_end(name)
            return self.loaded[name].handle
        if vram_mb > self.budget:
            raise InsufficientVRAM(f"{name} needs {vram_mb} MB, budget is {self.budget} MB")
        while self.used_mb + vram_mb > self.budget:
            self.unload(next(iter(self.loaded)))
        attempts = 0
        while True:
            try:
                handle = loader()
                break
            except Exception as e:
                if not is_oom(e):
                    raise
                attempts += 1
                self.events.append(f"oom:{name}:{attempts}")
                self.unload_all()  # free everything, then retry (bounded)
                if attempts > self.max_oom_retries:
                    raise OOMRecoveryFailed(f"{name}: OOM after {attempts} attempts") from e
        self.loaded[name] = Loaded(name, vram_mb, handle, unloader)
        self.events.append(f"load:{name}")
        return handle
