"""Compatibility entry point for :mod:`scripts.benchmark_time`."""

if __name__ == "__main__":
    import runpy
    runpy.run_module("scripts.benchmark_time", run_name="__main__")
