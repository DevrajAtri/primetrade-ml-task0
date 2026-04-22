import argparse
import csv
import io
import json
import logging
import random
import sys
import time
from collections import deque
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional runtime dependency
    np = None

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional runtime dependency
    pd = None

try:
    import yaml
except ImportError:  # pragma: no cover - optional runtime dependency
    yaml = None


LOGGER_NAME = "primetrade_ml"


class JobError(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Primetrade ML batch signal job.")
    parser.add_argument("--input", required=True, help="Path to the input CSV file.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument("--output", required=True, help="Path to the output metrics JSON file.")
    parser.add_argument("--log-file", required=True, help="Path to the log file.")
    return parser.parse_args()


def configure_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def parse_scalar(value: str):
    raw = strip_quotes(value.strip())
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def load_yaml_with_fallback(config_path: Path) -> dict:
    raw_text = config_path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(raw_text)
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise JobError("Invalid config structure: expected a YAML mapping.")
        return loaded

    loaded = {}
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in line:
            raise JobError("Invalid config structure: expected key:value pairs.")
        key, value = line.split(":", 1)
        key = key.strip()
        if not key:
            raise JobError("Invalid config structure: found an empty key.")
        loaded[key] = parse_scalar(value)
    return loaded


def validate_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise JobError(f"Config file not found: {config_path}")
    if not config_path.is_file():
        raise JobError(f"Config path is not a file: {config_path}")

    try:
        config = load_yaml_with_fallback(config_path)
    except JobError:
        raise
    except Exception as exc:
        raise JobError(f"Failed to parse config YAML: {exc}") from exc

    required_fields = {"seed", "window", "version"}
    missing = required_fields.difference(config)
    if missing:
        raise JobError(f"Invalid config structure: missing required fields: {sorted(missing)}")

    if not isinstance(config["window"], int) or config["window"] <= 0:
        raise JobError("Invalid config structure: window must be a positive integer.")

    if not isinstance(config["seed"], int):
        raise JobError("Invalid config structure: seed must be an integer.")

    config["version"] = str(config["version"])
    return config


def safe_extract_version(config_path: Path) -> str:
    try:
        config = load_yaml_with_fallback(config_path)
        version = config.get("version", "unknown")
        return str(version)
    except Exception:
        return "unknown"


def seed_random(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)


def load_dataset(input_path: Path):
    if not input_path.exists():
        raise JobError(f"Input file not found: {input_path}")
    if not input_path.is_file():
        raise JobError(f"Input path is not a file: {input_path}")
    if input_path.stat().st_size == 0:
        raise JobError("Input CSV is empty.")

    if pd is not None:
        try:
            frame = pd.read_csv(input_path, on_bad_lines="error")
        except pd.errors.EmptyDataError as exc:
            raise JobError("Input CSV is empty.") from exc
        except pd.errors.ParserError as exc:
            raise JobError(f"Invalid CSV format: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise JobError(f"Invalid CSV encoding: {exc}") from exc
        except Exception as exc:
            raise JobError(f"Failed to read input CSV: {exc}") from exc

        if frame.empty:
            raise JobError("Input CSV is empty.")
        if "close" not in frame.columns:
            frame = rebuild_wrapped_csv_as_dataframe(frame, input_path)
        if "close" not in frame.columns:
            raise JobError("Missing required column: close")
        try:
            frame["close"] = pd.to_numeric(frame["close"])
        except Exception as exc:
            raise JobError(f"Invalid close value: {exc}") from exc
        return frame

    try:
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            if not fieldnames:
                raise JobError("Input CSV is empty.")
            rows = list(reader)
    except JobError:
        raise
    except csv.Error as exc:
        raise JobError(f"Invalid CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise JobError(f"Invalid CSV encoding: {exc}") from exc
    except Exception as exc:
        raise JobError(f"Failed to read input CSV: {exc}") from exc

    if not rows:
        raise JobError("Input CSV is empty.")
    if "close" not in fieldnames:
        rows = rebuild_wrapped_csv_as_rows(fieldnames, input_path)
        if "close" not in rows[0]:
            raise JobError("Missing required column: close")
    return rows


def normalize_wrapped_csv_text(raw_text: str) -> str:
    normalized_lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.startswith('"') and stripped.endswith('"') and stripped.count('"') == 2:
            normalized_lines.append(stripped[1:-1])
        else:
            normalized_lines.append(line)
    return "\n".join(normalized_lines)


def parse_rows_from_normalized_csv(input_path: Path) -> list[dict]:
    raw_text = input_path.read_text(encoding="utf-8-sig")
    normalized_text = normalize_wrapped_csv_text(raw_text)
    reader = csv.DictReader(io.StringIO(normalized_text))
    rows = list(reader)
    if not rows:
        raise JobError("Input CSV is empty.")
    return rows


def rebuild_wrapped_csv_as_dataframe(frame, input_path: Path):
    if len(frame.columns) != 1:
        raise JobError("Missing required column: close")
    only_column = frame.columns[0]
    if not isinstance(only_column, str) or "," not in only_column:
        raise JobError("Missing required column: close")
    rows = parse_rows_from_normalized_csv(input_path)
    return pd.DataFrame(rows)


def rebuild_wrapped_csv_as_rows(fieldnames, input_path: Path):
    if len(fieldnames) != 1:
        raise JobError("Missing required column: close")
    only_column = fieldnames[0]
    if not isinstance(only_column, str) or "," not in only_column:
        raise JobError("Missing required column: close")
    return parse_rows_from_normalized_csv(input_path)


def process_with_pandas(frame, window: int):
    working = frame.copy()
    working["rolling_mean"] = working["close"].rolling(window=window, min_periods=window).mean()
    working["signal"] = ((working["rolling_mean"].notna()) & (working["close"] > working["rolling_mean"])).astype(int)
    signal_rate = float(working["signal"].mean())
    return len(working), signal_rate


def process_with_fallback(rows, window: int):
    recent = deque(maxlen=window)
    signals = []
    for row in rows:
        try:
            close_value = float(row["close"])
        except (KeyError, TypeError, ValueError) as exc:
            raise JobError(f"Invalid close value: {row.get('close')}") from exc

        recent.append(close_value)
        rolling_mean = None
        if len(recent) == window:
            rolling_mean = sum(recent) / window

        signal = 1 if rolling_mean is not None and close_value > rolling_mean else 0
        signals.append(signal)

    signal_rate = sum(signals) / len(signals)
    return len(rows), float(signal_rate)


def compute_metrics(dataset, config: dict) -> dict:
    if pd is not None and hasattr(dataset, "columns"):
        rows_processed, signal_rate = process_with_pandas(dataset, config["window"])
    else:
        rows_processed, signal_rate = process_with_fallback(dataset, config["window"])

    return {
        "version": config["version"],
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "seed": config["seed"],
        "status": "success",
    }


def write_metrics(output_path: Path, metrics: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    start_time = time.perf_counter()
    logger = configure_logging(Path(args.log_file))
    input_path = Path(args.input)
    config_path = Path(args.config)
    output_path = Path(args.output)

    logger.info("Job start")
    version_for_error = "unknown"

    try:
        config = validate_config(config_path)
        version_for_error = config["version"]
        logger.info(
            "Config loaded and validated: seed=%s window=%s version=%s",
            config["seed"],
            config["window"],
            config["version"],
        )

        seed_random(config["seed"])

        dataset = load_dataset(input_path)
        rows_loaded = len(dataset) if not hasattr(dataset, "shape") else int(dataset.shape[0])
        logger.info("Rows loaded: %s", rows_loaded)
        logger.info("Processing rolling mean")
        logger.info("Generating binary signal")

        metrics = compute_metrics(dataset, config)
        latency_ms = int(round((time.perf_counter() - start_time) * 1000))
        metrics["latency_ms"] = latency_ms
        logger.info("Metrics summary: %s", json.dumps(metrics, sort_keys=True))
        logger.info("Job end: status=success")
        write_metrics(output_path, metrics)
        print(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        if version_for_error == "unknown":
            version_for_error = safe_extract_version(config_path)
        error_metrics = {
            "version": version_for_error,
            "status": "error",
            "error_message": str(exc),
        }
        logger.exception("Job failed: %s", exc)
        logger.info("Job end: status=error")
        write_metrics(output_path, error_metrics)
        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
