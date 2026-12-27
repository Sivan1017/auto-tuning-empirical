import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def evaluate_until(paths, evaluate, workers, deadline):
    def expired():
        return deadline is not None and time.monotonic() >= deadline

    def measure(path):
        if expired():
            return None
        value = evaluate(path)
        finished = time.monotonic()
        if deadline is not None and finished > deadline:
            return None
        return finished, path, value

    if workers <= 1:
        for path in paths:
            result = measure(path)
            if result is None:
                break
            yield result
        return

    paths = iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        while True:
            while len(pending) < workers and not expired():
                try:
                    path = next(paths)
                except StopIteration:
                    break
                pending.add(pool.submit(measure, path))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            results = [future.result() for future in done]
            yield from sorted((row for row in results if row is not None),
                              key=lambda row: row[0])
