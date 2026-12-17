"""Worker processes of the scripts: Ctrl-C in the main process stops them all."""
import signal


def ignore_interrupt():
    """Worker initializer: Ctrl-C is handled by the main process, which stops them all."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def stop_workers(pool):
    """Terminate the worker processes of `pool` at once and drop the tasks not started."""
    if hasattr(pool, "terminate_workers"):  # Python >= 3.14
        pool.terminate_workers()
        return
    processes = list((pool._processes or {}).values())  # Python 3.12-3.13
    for process in processes:
        process.terminate()
    pool.shutdown(wait=False, cancel_futures=True)
