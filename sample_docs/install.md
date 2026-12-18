# Installation

tinyqueue is a small Redis-backed job queue for Python. This is a demo project used to try the triage agent: replace this folder with your own docs.

## Requirements

- Python 3.10 or newer
- Redis 6 or newer, reachable from the machine that runs workers

## Install from PyPI

```bash
pip install tinyqueue
```

For faster serialization, install the optional C speedups:

```bash
pip install "tinyqueue[fast]"
```

The `fast` extra needs a C compiler. If you see `ModuleNotFoundError: No module named '_tinyqueue_speedups'`, either install build tools (on Debian/Ubuntu: `apt install build-essential`) or force the pure-Python version with `TINYQUEUE_PURE=1`.

## Windows

Redis does not run natively on Windows. Use WSL2, or run Redis in Docker:

```bash
docker run -d -p 6379:6379 redis:7
```

Workers on Windows always use the `spawn` start method.

## Verify the install

```bash
python -c "import tinyqueue; print(tinyqueue.__version__)"
tinyqueue ping
```

`tinyqueue ping` prints `PONG` when it can reach Redis.
