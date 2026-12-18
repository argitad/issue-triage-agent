# Configuration

All settings are environment variables. They can also be passed to `Queue(...)` as keyword arguments.

## Connection

| Variable | Default | Meaning |
|---|---|---|
| `TINYQUEUE_REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL. Use `rediss://` for TLS. |
| `TINYQUEUE_NAMESPACE` | `tq` | Prefix for all Redis keys, so several apps can share one Redis. |

## Workers

| Variable | Default | Meaning |
|---|---|---|
| `TINYQUEUE_CONCURRENCY` | number of CPU cores | Jobs processed in parallel by one worker. |
| `TINYQUEUE_START_METHOD` | `fork` (Linux/macOS) | Multiprocessing start method: `fork` or `spawn`. |
| `TINYQUEUE_VISIBILITY_TIMEOUT` | `30` seconds | How long a job stays reserved before another worker may pick it up again. |

## Retries

| Variable | Default | Meaning |
|---|---|---|
| `TINYQUEUE_MAX_RETRIES` | `3` | Attempts before a job goes to the dead-letter queue. |
| `TINYQUEUE_RETRY_BACKOFF` | `exponential` | `exponential` or `fixed`. |

Failed jobs that exhaust their retries are moved to the `dead` queue. Inspect them with `tinyqueue dead list` and requeue with `tinyqueue dead retry <job-id>`.

## Scheduling

Use `queue.enqueue_in(seconds, func, *args)` or `queue.enqueue_at(datetime, func, *args)`. Scheduled jobs require at least one worker started with `--scheduler`.
