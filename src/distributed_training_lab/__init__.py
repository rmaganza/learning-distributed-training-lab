def main() -> None:
    """Entry point for the distributed-training-lab CLI."""
    from .benchmarks.compare import main as benchmark_main

    benchmark_main()
