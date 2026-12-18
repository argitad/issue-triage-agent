# Troubleshooting

## Jobs run twice

A job is handed to another worker when it runs longer than `TINYQUEUE_VISIBILITY_TIMEOUT` (30 seconds by default). Raise the timeout above your slowest job, or call `job.heartbeat()` inside long jobs to extend the reservation. Make jobs idempotent where you can.

## ConnectionRefusedError on startup

The worker can't reach Redis. Check that Redis is running (`redis-cli ping`) and that `TINYQUEUE_REDIS_URL` points to the right host and port. Inside Docker, `localhost` is the container itself: use the service name (e.g. `redis://redis:6379/0`).

## Worker hangs on macOS

Some macOS system libraries are not fork-safe. Set `TINYQUEUE_START_METHOD=spawn`.

## Scheduled jobs never run

Scheduled jobs need a worker started with `tinyqueue worker --scheduler`. Without it, jobs stay in the `scheduled` set.

## Memory keeps growing

Results are kept for 24 hours by default. Lower `result_ttl` when enqueuing, or pass `result_ttl=0` if you don't need results.

## Reporting a bug

Please include: tinyqueue version, Python version, OS, Redis version, a minimal snippet that reproduces the problem, and the full traceback.
