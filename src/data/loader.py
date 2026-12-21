import json
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import DATASET_ID, DEFAULT_PARQUET_PATH
from src.data.preprocess import COLUMNS_TO_DROP, normalize_dtypes, validate_raw_columns

log = logging.getLogger(__name__)

BUDGET_CUTS_KEY = b"budget_cuts"


def load_raw() -> pd.DataFrame:
    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, split="train")
    validate_raw_columns(dataset.column_names)

    # Shed reviews_list/menu_item in Arrow, before pandas materializes them —
    # they are most of the 574 MB and nothing downstream reads them.
    droppable = [c for c in COLUMNS_TO_DROP if c in dataset.column_names]
    log.info("Dropping %s before materializing to pandas", droppable)
    return dataset.remove_columns(droppable).to_pandas()


def write_parquet(
    df: pd.DataFrame, cuts: dict[str, float], path: Path = DEFAULT_PARQUET_PATH
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    metadata = {**(table.schema.metadata or {}), BUDGET_CUTS_KEY: json.dumps(cuts).encode()}
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="snappy")


def get_restaurants(path: Path = DEFAULT_PARQUET_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first with: python scripts/ingest.py"
        )
    # Parquet hands back numpy arrays for list columns and nan for null strings;
    # callers are promised Python lists and None.
    return normalize_dtypes(pd.read_parquet(path))


def get_budget_cuts(path: Path = DEFAULT_PARQUET_PATH) -> dict[str, float]:
    metadata = pq.read_schema(path).metadata or {}
    return json.loads(metadata[BUDGET_CUTS_KEY]) if BUDGET_CUTS_KEY in metadata else {}
