# MLOps Batch Pipeline

A production-ready, minimal MLOps-style batch pipeline that processes OHLCV market data,
computes rolling-mean-based trading signals, and emits structured metrics.

---

## Project Structure

```
mlops-pipeline/
├── run.py            # Main pipeline script
├── config.yaml       # Pipeline configuration
├── data.csv          # OHLCV input data (10 000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample success output
├── run.log           # Sample log output
└── README.md         # This file
```

---

## How to Run Locally

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

After a successful run you will find:

| File           | Contents                              |
|----------------|---------------------------------------|
| `metrics.json` | Structured pipeline metrics (JSON)    |
| `run.log`      | Detailed timestamped execution log    |

---

## How to Build the Docker Image

```bash
docker build -t mlops-task .
```

---

## How to Run the Docker Container

```bash
docker run --rm mlops-task
```

The container:
- Bundles `run.py`, `config.yaml`, and `data.csv` at build time.
- Prints the final `metrics.json` payload to **stdout**.
- Exits with code **0** on success, **non-zero** on failure.

To retrieve output files from the container, mount a host directory:

```bash
docker run --rm \
  -v "$(pwd)/output:/app/output" \
  mlops-task \
  python run.py \
    --input    data.csv \
    --config   config.yaml \
    --output   output/metrics.json \
    --log-file output/run.log
```

---

## Configuration Reference (`config.yaml`)

| Key       | Type    | Description                              |
|-----------|---------|------------------------------------------|
| `seed`    | integer | NumPy random seed for reproducibility    |
| `window`  | integer | Rolling-mean window size (rows)          |
| `version` | string  | Pipeline version label in output metrics |

Example:

```yaml
seed: 42
window: 20
version: "v1"
```

---

## Example Output

### `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.495,
  "latency_ms": 22,
  "seed": 42,
  "status": "success"
}
```

| Field            | Meaning                                                  |
|------------------|----------------------------------------------------------|
| `version`        | Value from `config.yaml`                                 |
| `rows_processed` | Total rows read from the CSV                             |
| `metric`         | Name of the computed metric                              |
| `value`          | Fraction of rows where `close > rolling_mean`            |
| `latency_ms`     | Wall-clock execution time in milliseconds                |
| `seed`           | Seed used (guarantees deterministic runs)                |
| `status`         | `"success"` or `"error"`                                 |

### `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "'close' column not found. Available columns: ['open', 'high']"
}
```

### `run.log` (excerpt)

```
2026-05-09T08:34:42 | INFO     | ========== MLOps Batch Pipeline START ==========
2026-05-09T08:34:42 | INFO     | Config loaded and validated: seed=42, window=20, version=v1
2026-05-09T08:34:42 | INFO     | NumPy random seed set to 42.
2026-05-09T08:34:42 | INFO     | Data loaded: 10000 rows, 6 columns.
2026-05-09T08:34:42 | INFO     | Rolling mean computed (window=20). NaN rows for warm-up: 19.
2026-05-09T08:34:42 | INFO     | Signals generated. Valid signals: 9981.
2026-05-09T08:34:42 | INFO     | Metrics summary: rows=10000, signal_rate=0.4950, latency_ms=22
2026-05-09T08:34:42 | INFO     | Metrics written to: metrics.json
2026-05-09T08:34:42 | INFO     | ========== MLOps Batch Pipeline COMPLETE (success) ==========
```

---

## Error Handling

The pipeline handles all failure modes gracefully:

| Error Condition              | Behaviour                                     |
|------------------------------|-----------------------------------------------|
| Config file missing          | Logs error, writes `error` metrics.json, exits 1 |
| Missing config keys          | Logs error, writes `error` metrics.json, exits 1 |
| CSV file missing             | Logs error, writes `error` metrics.json, exits 1 |
| Empty CSV                    | Logs error, writes `error` metrics.json, exits 1 |
| `close` column absent        | Logs error, writes `error` metrics.json, exits 1 |
| Non-numeric `close` values   | Warns, continues with NaN-coerced rows        |

`metrics.json` is **always written**, even when the pipeline errors.

---

## Reproducibility

Setting `seed` in `config.yaml` and passing it to `numpy.random.seed()` ensures fully
deterministic outputs for the same input data and configuration.
