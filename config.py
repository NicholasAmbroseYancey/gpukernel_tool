"""Runtime tuning defaults for benchmarking and autotune."""

DEFAULT_N = 1 << 20
VERIFY_N = 1024
DEFAULT_BLOCK_SIZE = 256
BLOCK_SIZE_CANDIDATES = [64, 128, 256, 512, 1024]

BENCHMARK_WARMUP = 5
BENCHMARK_REPEATS = 25

# Input sizes every kernel is verified at before it is benchmarked or accepted:
# a single element, sizes that leave a partial last block, and large inputs.
VERIFY_SIZES = [1, 7, 1000, 4097, 65_537, 1 << 20, 1 << 24]
# The Triton interpreter runs on the CPU, where the largest sizes take minutes.
VERIFY_SIZES_INTERPRETER = [1, 7, 1000, 4097, 65_537]
