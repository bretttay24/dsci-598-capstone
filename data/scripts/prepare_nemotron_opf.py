from __future__ import annotations

import ast
import argparse
import json
from collections.abc import Iterable, Iterator, Mapping
from numbers import Integral
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "nvidia-nemotron-pii"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "opf-jsonl"
REQUIRED_COLUMNS = {"text", "spans"}


def _parquet_records(paths: Iterable[Path]) -> Iterator[Mapping[str, object]]:
    """Yield text and span records from Parquet files.

    Inputs:
        paths: Parquet files to read.

    Outputs:
        Records containing the `text` and `spans` columns.

    Example:
        records = _parquet_records([Path("train-00000.parquet")])
    """
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        missing_columns = REQUIRED_COLUMNS - set(parquet_file.schema_arrow.names)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path} is missing required columns: {missing}")

        for batch in parquet_file.iter_batches(
            columns=["text", "spans"], batch_size=1000
        ):
            yield from batch.to_pylist()


def _parse_spans(
    raw_spans: object, *, source: Path, record_number: int
) -> list[object]:
    """Parse a Nemotron spans value into a list of annotations.

    Inputs:
        raw_spans: Span list or its string representation from Parquet.
        source: Parquet path used in validation error messages.
        record_number: One-based record number used in validation errors.

    Outputs:
        A list of span annotation objects.

    Example:
        spans = _parse_spans(
            "[{'start': 0, 'end': 4, 'label': 'name'}]",
            source=Path("train.parquet"),
            record_number=1,
        )
    """
    if raw_spans is None:
        return []
    if isinstance(raw_spans, str):
        try:
            raw_spans = ast.literal_eval(raw_spans)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                f"{source} record {record_number} spans are not a valid list literal"
            ) from exc
    if not isinstance(raw_spans, list):
        raise ValueError(f"{source} record {record_number} spans must be a list")
    return raw_spans


def _convert_record(
    record: Mapping[str, object], *, source: Path, record_number: int
) -> tuple[dict[str, object], set[str]]:
    """Convert one Nemotron record to the OPF labeled-span schema.

    Inputs:
        record: Source record with text and span annotations.
        source: Parquet path used in validation error messages.
        record_number: One-based record number used in validation errors.

    Outputs:
        The converted record and its set of entity categories.

    Example:
        converted, categories = _convert_record(
            record, source=Path("train.parquet"), record_number=1
        )
    """
    text = record.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{source} record {record_number} has no text string")

    spans = _parse_spans(
        record.get("spans"), source=source, record_number=record_number
    )

    labels: list[dict[str, object]] = []
    categories: set[str] = set()
    for span_number, span in enumerate(spans, start=1):
        context = f"{source} record {record_number} span {span_number}"
        if not isinstance(span, Mapping):
            raise ValueError(f"{context} must be an object")

        category = span.get("label")
        start = span.get("start")
        end = span.get("end")
        if not isinstance(category, str) or not category:
            raise ValueError(f"{context} has no label")
        if (
            isinstance(start, bool)
            or not isinstance(start, Integral)
            or isinstance(end, bool)
            or not isinstance(end, Integral)
        ):
            raise ValueError(f"{context} start and end must be integers")
        if start < 0 or end <= start or end > len(text):
            raise ValueError(f"{context} has invalid offsets [{start}, {end})")

        annotated_text = span.get("text")
        if (
            isinstance(annotated_text, str)
            and text[start:end].casefold() != annotated_text.casefold()
        ):
            raise ValueError(
                f"{context} text does not match source text at [{start}, {end})"
            )

        labels.append(
            {"category": category, "start": int(start), "end": int(end)}
        )
        categories.add(category)

    return {"text": text, "label": labels}, categories


def _convert_split(
    split: str, *, input_dir: Path, output_dir: Path
) -> tuple[int, set[str]]:
    """Convert one Parquet split and write its OPF JSONL file.

    Inputs:
        split: Dataset split name, such as `train` or `test`.
        input_dir: Directory containing the split's Parquet files.
        output_dir: Directory where the JSONL file will be written.

    Outputs:
        The number of converted records and their entity categories.

    Example:
        count, categories = _convert_split(
            "train", input_dir=Path("data"), output_dir=Path("prepared")
        )
    """
    parquet_paths = sorted(input_dir.glob(f"{split}-*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No {split}-*.parquet files found in {input_dir}")

    output_path = output_dir / f"{split}.jsonl"
    temporary_path = output_path.with_suffix(".jsonl.tmp")
    categories: set[str] = set()
    count = 0

    try:
        with temporary_path.open("w", encoding="utf-8") as output_file:
            for count, record in enumerate(_parquet_records(parquet_paths), start=1):
                converted, record_categories = _convert_record(
                    record,
                    source=parquet_paths[0],
                    record_number=count,
                )
                categories.update(record_categories)
                output_file.write(
                    json.dumps(converted, ensure_ascii=False) + "\n"
                )
        if count == 0:
            raise ValueError(f"No records found in {input_dir} for split {split}")
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return count, categories


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Inputs:
        None.

    Outputs:
        An argument parser with input and output directory options.

    Example:
        args = _build_parser().parse_args([])
    """
    parser = argparse.ArgumentParser(
        description=(
            "Convert Nemotron-PII Parquet spans into OpenAI Privacy Filter JSONL "
            "and a matching custom label-space file."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing train-*.parquet and test-*.parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for train.jsonl, test.jsonl, and label_space.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Convert Nemotron Parquet splits and write the OPF label space.

    Inputs:
        argv: Optional command-line arguments. Defaults to the process arguments.

    Outputs:
        Exit status zero after writing train, test, and label-space files.

    Example:
        main(["--input-dir", "data/nvidia-nemotron-pii"])
    """
    args = _build_parser().parse_args(argv)
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_count, train_categories = _convert_split(
        "train", input_dir=input_dir, output_dir=output_dir
    )
    test_count, test_categories = _convert_split(
        "test", input_dir=input_dir, output_dir=output_dir
    )

    categories = sorted(train_categories | test_categories)
    label_space = {
        "category_version": "nemotron_v1",
        "span_class_names": ["O", *categories],
    }
    label_space_path = output_dir / "label_space.json"
    label_space_path.write_text(
        json.dumps(label_space, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {train_count} training records to {output_dir / 'train.jsonl'}")
    print(f"Wrote {test_count} test records to {output_dir / 'test.jsonl'}")
    print(f"Wrote {len(categories)} entity labels to {label_space_path}")
    test_only_categories = sorted(test_categories - train_categories)
    if test_only_categories:
        print(
            "Warning: labels appear in the test split but not the training split: "
            + ", ".join(test_only_categories)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())