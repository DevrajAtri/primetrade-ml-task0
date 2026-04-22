# Primetrade ML Task 0

Minimal MLOps-style batch job for the Primetrade.ai ML Engineering Internship assessment.

## Files

- `run.py` - CLI entrypoint for config loading, validation, processing, logging, and metrics output
- `config.yaml` - deterministic run configuration
- `data.csv` - dataset used by the batch job
- `requirements.txt` - Python dependencies for the Docker image
- `Dockerfile` - one-command container build and run
- `metrics.json` - sample metrics output from a successful run
- `run.log` - sample structured log output from a successful run

## Local run

Use Python 3.9+.

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

The command writes `metrics.json`, writes `run.log`, and prints the final metrics JSON to stdout.

## Docker

Build:

```bash
docker build -t mlops-task .
```

Run:

```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, writes `output/metrics.json` and `output/run.log`, prints the final metrics JSON to stdout, and exits with `0` on success or non-zero on failure.

To persist the generated artifacts on the host after the container exits, mount the current directory into `/app/output`:

```bash
docker run --rm -v "$(pwd)":/app/output mlops-task
```

After that run, the host directory contains `metrics.json` and `run.log`.

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 126,
  "seed": 42,
  "status": "success"
}
```

## Notes

The current `data.csv` was downloaded from the Google Sheets link embedded in the assessment PDF. If you replace the dataset, rerun the job so `metrics.json` and `run.log` reflect the final file.
