"""
MLOps Batch Pipeline
Usage: python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps Batch Pipeline")
    parser.add_argument("--input",    required=True, help="Path to OHLCV CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")

    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(f"'version' must be a non-empty string, got: {cfg['version']!r}")

    logger.info("Config loaded and validated: seed=%d, window=%d, version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV file is empty (no rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"'close' column not found. Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; non-numeric → NaN
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    invalid_rows = df["close"].isna().sum()
    if invalid_rows == len(df):
        raise ValueError("All values in 'close' column are non-numeric.")
    if invalid_rows > 0:
        logger.warning("%d non-numeric value(s) in 'close' column set to NaN.", invalid_rows)

    logger.info("Data loaded: %d rows, %d columns.", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# PROCESSING
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    logger.info("Rolling mean computed (window=%d). NaN rows for warm-up: %d.",
                window, rolling_mean.isna().sum())
    return rolling_mean


def generate_signals(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    # Only generate signal where rolling_mean is available
    signal = (close > rolling_mean).astype(float)
    signal[rolling_mean.isna()] = np.nan          # warm-up rows → NaN (excluded from rate)
    logger.info("Signals generated. Valid signals: %d.", signal.notna().sum())
    return signal


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------

def compute_metrics(df: pd.DataFrame, signal: pd.Series,
                    version: str, seed: int, latency_ms: float) -> dict:
    valid_signals = signal.dropna()
    signal_rate = float(valid_signals.mean()) if len(valid_signals) > 0 else 0.0
    return {
        "version": version,
        "rows_processed": len(df),
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": int(latency_ms),
        "seed": seed,
        "status": "success",
    }


# ---------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------

def write_output(output_path: str, payload: dict, logger: logging.Logger) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to: %s", output_path)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    logger.info("========== MLOps Batch Pipeline START ==========")
    logger.info("Input:  %s", args.input)
    logger.info("Config: %s", args.config)
    logger.info("Output: %s", args.output)
    logger.info("Log:    %s", args.log_file)

    t_start = time.perf_counter()
    version = "unknown"

    try:
        # 1. Config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]

        # Enforce determinism
        np.random.seed(seed)
        logger.info("NumPy random seed set to %d.", seed)

        # 2. Data
        df = load_data(args.input, logger)

        # 3. Rolling mean
        rolling_mean = compute_rolling_mean(df, window, logger)

        # 4. Signals
        signal = generate_signals(df["close"], rolling_mean, logger)

        # 5. Metrics
        latency_ms = (time.perf_counter() - t_start) * 1000
        metrics = compute_metrics(df, signal, version, seed, latency_ms)

        logger.info("Metrics summary: rows=%d, signal_rate=%.4f, latency_ms=%d",
                    metrics["rows_processed"], metrics["value"], metrics["latency_ms"])

        # 6. Write output
        write_output(args.output, metrics, logger)
        logger.info("========== MLOps Batch Pipeline COMPLETE (success) ==========")

        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        latency_ms = (time.perf_counter() - t_start) * 1000
        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        logger.info("========== MLOps Batch Pipeline COMPLETE (error) ==========")

        # Always write metrics.json even on failure
        try:
            write_output(args.output, error_payload, logger)
        except Exception as write_exc:
            logger.error("Could not write error metrics: %s", write_exc)

        print(json.dumps(error_payload, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
