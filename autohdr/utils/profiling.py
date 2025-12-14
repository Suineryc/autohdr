import time
from contextlib import contextmanager


@contextmanager
def Timer(name: str):
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"[TIMER] {name}: {elapsed:.3f}s")



