import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd


DEFAULT_EXCEL_FILE = "NUST Bank-Product-Knowledge.xlsx"
DEFAULT_OUTPUT_JSON = "structured_bank_faq.json"


def normalize_whitespace(text: object) -> str:
    if text is None:
        return ""
    cleaned = str(text).replace("\xa0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def clean_filename_component(text: str) -> str:
    cleaned = normalize_whitespace(text)
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def extract_short_name(sheet_name: str) -> str:
    sheet_name = normalize_whitespace(sheet_name)
    if "_" in sheet_name:
        return normalize_whitespace(sheet_name.split("_")[-1])
    return sheet_name


def _looks_like_title_candidate(value: str) -> bool:
    cleaned = normalize_whitespace(value)
    if not cleaned or len(cleaned) < 4:
        return False
    if cleaned.endswith("?"):
        return False

    lowered = cleaned.lower()
    if lowered.startswith(("yes ", "no ", "it ", "this ", "that ", "the ", "we ", "you ", "one ", "i ")):
        return False

    if lowered.startswith(("what ", "how ", "when ", "where ", "why ", "who ", "is ", "are ", "do ", "does ", "can ")):
        return False

    if "click on any product below" in lowered:
        return False

    if cleaned.count(".") > 1:
        return False

    words = cleaned.split()
    if len(words) > 14:
        return False

    return True


def _candidate_score(value: str, row_idx: int, col_idx: int) -> int:
    lowered = value.lower()
    score = 0

    if row_idx == 0:
        score += 40
    elif row_idx == 1:
        score += 30
    elif row_idx == 2:
        score += 20
    elif row_idx == 3:
        score += 10
    else:
        score += 5

    if col_idx == 0:
        score += 8
    elif col_idx == 1:
        score += 7
    elif col_idx == 2:
        score += 6
    else:
        score += 4

    keywords = [
        "account",
        "accounts",
        "card",
        "cards",
        "finance",
        "remittance",
        "deposit",
        "saving",
        "savings",
        "loan",
        "life",
        "wallet",
        "term",
    ]
    if any(keyword in lowered for keyword in keywords):
        score += 20

    if "(" in value and ")" in value:
        score += 4

    if 2 <= len(value.split()) <= 8:
        score += 6
    elif len(value.split()) > 8:
        score -= 4

    if re.fullmatch(r"[A-Z0-9\-\s()&]+", value):
        score += 2

    if value.endswith("."):
        score -= 4
    if value.endswith("?"):
        score -= 20

    return score


def _clean_full_name(value: str) -> str:
    cleaned = normalize_whitespace(value)
    cleaned = re.sub(r"\s*\((?:[A-Za-z0-9\-\s]+)\)\s*$", "", cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned


def _is_noise_sheet(sheet_name: str) -> bool:
    lowered = normalize_whitespace(sheet_name).lower()
    return lowered in {"main", "index"} or lowered.startswith("rate sheet")


def _load_sheet_dataframe(excel_path: str, sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(
        excel_path,
        sheet_name=sheet_name,
        header=None,
        dtype=object,
        na_filter=False,
        engine="openpyxl",
    )


def _extract_full_name_from_sheet(df: pd.DataFrame, sheet_name: str) -> Optional[str]:
    best_value = ""
    best_score = -10**9

    max_rows = min(len(df.index), 5)
    max_cols = min(len(df.columns), 8)

    for row_idx in range(max_rows):
        for col_idx in range(max_cols):
            value = normalize_whitespace(df.iat[row_idx, col_idx])
            if not value:
                continue
            if not _looks_like_title_candidate(value):
                continue
            score = _candidate_score(value, row_idx, col_idx)
            if _is_noise_sheet(sheet_name):
                score -= 3
            if score > best_score:
                best_score = score
                best_value = value

    if not best_value:
        return None

    cleaned = _clean_full_name(best_value)
    return cleaned or None


def extract_sheet_metadata(excel_path: str) -> Dict[str, Dict[str, str]]:
    if not os.path.isfile(excel_path):
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    workbook = pd.ExcelFile(excel_path, engine="openpyxl")
    metadata: Dict[str, Dict[str, str]] = {}

    for sheet_name in workbook.sheet_names:
        try:
            df = _load_sheet_dataframe(excel_path, sheet_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to read sheet '{sheet_name}': {exc}") from exc

        short_name = extract_short_name(sheet_name)
        full_name = _extract_full_name_from_sheet(df, sheet_name)
        if not full_name:
            continue

        metadata[sheet_name] = {
            "short_name": short_name,
            "full_name": full_name,
        }

    return metadata


def _file_match_score(file_name: str, sheet_name: str, short_name: str) -> int:
    stem = os.path.splitext(os.path.basename(file_name))[0]
    normalized_stem = stem.lower()
    normalized_sheet = normalize_whitespace(sheet_name).lower()
    normalized_short = normalize_whitespace(short_name).lower()
    compact_stem = re.sub(r"[^a-z0-9]+", "", normalized_stem)
    compact_sheet = re.sub(r"[^a-z0-9]+", "", normalized_sheet)
    compact_short = re.sub(r"[^a-z0-9]+", "", normalized_short)

    score = -1

    if normalized_stem == normalized_sheet or normalized_stem == normalized_short:
        score = max(score, 120)

    if compact_stem == compact_sheet or compact_stem == compact_short:
        score = max(score, 110)

    if compact_short and compact_short in compact_stem:
        score = max(score, 40)
    if compact_sheet and compact_sheet in compact_stem:
        score = max(score, 35)

    if normalized_stem.endswith(f"_{normalized_short}"):
        score = max(score, 90)

    if re.search(rf"(^|[_\-\s]){re.escape(normalized_short)}($|[_\-\s])", normalized_stem):
        score = max(score, 80)

    if re.search(rf"(^|[_\-\s]){re.escape(normalized_sheet)}($|[_\-\s])", normalized_stem):
        score = max(score, 70)

    return score


def _unique_target_path(directory: str, file_name: str, source_path: Optional[str] = None) -> str:
    candidate = os.path.join(directory, file_name)
    if source_path and os.path.abspath(candidate) == os.path.abspath(source_path):
        return candidate

    if not os.path.exists(candidate):
        return candidate

    base, ext = os.path.splitext(file_name)
    counter = 2
    while True:
        alternate = os.path.join(directory, f"{base}_{counter}{ext}")
        if not os.path.exists(alternate):
            return alternate
        counter += 1


def rename_md_files(
    md_dir: str,
    metadata: Dict[str, Dict[str, str]],
    dry_run: bool = False,
) -> Dict[str, str]:
    if not os.path.isdir(md_dir):
        raise NotADirectoryError(f"Markdown directory not found: {md_dir}")

    md_files = [
        os.path.join(md_dir, file_name)
        for file_name in os.listdir(md_dir)
        if file_name.lower().endswith(".md")
    ]

    rename_map: Dict[str, str] = {}
    used_sources = set()

    for sheet_name, meta in metadata.items():
        short_name = meta["short_name"]
        full_name = meta["full_name"]
        short_name_for_file = clean_filename_component(short_name)
        full_name_for_file = clean_filename_component(full_name)
        target_name = f"{short_name_for_file}_{full_name_for_file}.md"

        matched_source = None
        best_score = -1
        for file_path in md_files:
            if file_path in used_sources:
                continue
            score = _file_match_score(os.path.basename(file_path), sheet_name, short_name)
            if score > best_score:
                best_score = score
                matched_source = file_path

        if matched_source is None or best_score < 0:
            continue

        target_path = _unique_target_path(md_dir, target_name, matched_source)
        if os.path.abspath(matched_source) != os.path.abspath(target_path) and not dry_run:
            os.rename(matched_source, target_path)

        rename_map[matched_source] = target_path
        used_sources.add(matched_source)

    return rename_map


def _is_question_line(line: str) -> bool:
    stripped = normalize_whitespace(line)
    if not stripped:
        return False
    if stripped.startswith(("-", "*", "•")):
        return False
    if stripped.startswith(("#", ">", "|")):
        return False
    return _is_question_text(stripped)


def _is_question_text(text: str) -> bool:
    cleaned = normalize_whitespace(text)
    if not cleaned or len(cleaned) > 300:
        return False

    lowered = cleaned.lower()
    question_starters = (
        "what ",
        "how ",
        "when ",
        "where ",
        "why ",
        "who ",
        "is ",
        "are ",
        "do ",
        "does ",
        "can ",
        "will ",
        "should ",
        "i would like",
        "may i",
        "could i",
        "would i",
        "is there",
        "are there",
        "do you",
        "does your",
        "can i",
    )

    if not lowered.startswith(question_starters):
        return False

    if cleaned.endswith(("?", ".")):
        return True

    words = cleaned.split()
    return len(words) >= 4


def _normalize_answer_block(lines: List[str]) -> str:
    cleaned_lines: List[str] = []
    previous_blank = False

    for raw_line in lines:
        line = raw_line.replace("\xa0", " ").rstrip()
        line = re.sub(r"[\t ]+", " ", line).strip()
        if not line:
            if cleaned_lines and not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
            continue

        previous_blank = False
        cleaned_lines.append(line)

    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return "\n".join(cleaned_lines).strip()


def extract_qa_pairs(md_path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(md_path):
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    if os.path.getsize(md_path) == 0:
        return []

    pairs: List[Dict[str, str]] = []
    current_question: Optional[str] = None
    current_answer_lines: List[str] = []

    def flush_pair() -> None:
        nonlocal current_question, current_answer_lines
        if current_question is None:
            return

        question = normalize_whitespace(current_question)
        answer = _normalize_answer_block(current_answer_lines)
        if question and answer:
            pairs.append({"question": question, "answer": answer})

        current_question = None
        current_answer_lines = []

    with open(md_path, encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            stripped = raw_line.strip()

            if not stripped:
                if current_question is not None:
                    current_answer_lines.append("")
                continue

            heading_match = re.match(r"^#{1,6}\s+(.*)$", stripped)
            if heading_match:
                heading_text = normalize_whitespace(heading_match.group(1))
                if heading_text:
                    flush_pair()
                    current_question = heading_text
                continue

            if _is_question_line(stripped):
                flush_pair()
                current_question = normalize_whitespace(stripped)
                continue

            if current_question is not None:
                current_answer_lines.append(raw_line.rstrip("\n"))

    flush_pair()

    deduped: List[Dict[str, str]] = []
    seen = set()
    for pair in pairs:
        question = normalize_whitespace(pair.get("question", ""))
        answer = _normalize_answer_block([pair.get("answer", "")])
        if not question or not answer:
            continue

        fingerprint = (question.lower(), answer.lower())
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        deduped.append({"question": question, "answer": answer})

    return deduped


def _category_from_md_filename(md_path: str) -> Dict[str, str]:
    stem = os.path.splitext(os.path.basename(md_path))[0]
    parts = [p for p in stem.split("_") if p]

    if len(parts) >= 2:
        short_name = normalize_whitespace(parts[0])
        full_name = normalize_whitespace(" ".join(parts[1:]))
    else:
        short_name = normalize_whitespace(stem)
        full_name = normalize_whitespace(stem)

    return {"short_name": short_name, "full_name": full_name}


def build_dataset_from_md_files(
    md_dir: str,
    output_json: str = DEFAULT_OUTPUT_JSON,
    dry_run: bool = False,
) -> List[Dict[str, object]]:
    if not os.path.isdir(md_dir):
        raise NotADirectoryError(f"Markdown directory not found: {md_dir}")

    md_files = sorted(
        os.path.join(md_dir, file_name)
        for file_name in os.listdir(md_dir)
        if file_name.lower().endswith(".md") and not file_name.startswith("~$")
    )

    dataset: List[Dict[str, object]] = []
    seen_categories = set()

    for md_file in md_files:
        try:
            faqs = extract_qa_pairs(md_file)
        except Exception as exc:
            raise RuntimeError(f"Failed to parse Q&A from '{md_file}': {exc}") from exc

        if not faqs:
            continue

        category = _category_from_md_filename(md_file)
        fingerprint = (category["short_name"].lower(), category["full_name"].lower())
        if fingerprint in seen_categories:
            continue
        seen_categories.add(fingerprint)

        dataset.append({
            "category": category,
            "faqs": faqs,
        })

    if not dry_run:
        with open(output_json, "w", encoding="utf-8") as output_handle:
            json.dump(dataset, output_handle, indent=2, ensure_ascii=False)

    return dataset


def build_dataset(
    excel_path: str,
    md_dir: str,
    output_json: str = DEFAULT_OUTPUT_JSON,
    dry_run: bool = False,
) -> List[Dict[str, object]]:
    metadata = extract_sheet_metadata(excel_path)
    rename_map = rename_md_files(md_dir, metadata, dry_run=dry_run)

    dataset: List[Dict[str, object]] = []

    for sheet_name in pd.ExcelFile(excel_path, engine="openpyxl").sheet_names:
        meta = metadata.get(sheet_name)
        if not meta:
            continue

        short_name = meta["short_name"]
        full_name = meta["full_name"]

        source_path = None
        best_source_score = -1
        for candidate_source, candidate_target in rename_map.items():
            score = _file_match_score(os.path.basename(candidate_source), sheet_name, short_name)
            if score > best_source_score:
                best_source_score = score
                source_path = candidate_target if not dry_run else candidate_source

        if source_path is None:
            expected_name = f"{clean_filename_component(short_name)}_{clean_filename_component(full_name)}.md"
            expected_path = os.path.join(md_dir, expected_name)
            if os.path.isfile(expected_path):
                source_path = expected_path

        if source_path is None or not os.path.isfile(source_path):
            continue

        try:
            faqs = extract_qa_pairs(source_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to parse Q&A from '{source_path}': {exc}") from exc

        if not faqs:
            continue

        dataset.append(
            {
                "category": {
                    "short_name": short_name,
                    "full_name": full_name,
                },
                "faqs": faqs,
            }
        )

    if not dry_run:
        with open(output_json, "w", encoding="utf-8") as output_handle:
            json.dump(dataset, output_handle, indent=2, ensure_ascii=False)

    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Excel-derived markdown files into a structured FAQ JSON dataset."
    )
    parser.add_argument(
        "--excel",
        default=DEFAULT_EXCEL_FILE,
        help="Path to the source Excel workbook.",
    )
    parser.add_argument(
        "--md-dir",
        default=".",
        help="Directory containing markdown files.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_JSON,
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not rename files or write the output JSON.",
    )
    parser.add_argument(
        "--mode",
        choices=["md-only", "excel-md"],
        default="md-only",
        help="md-only parses all markdown files; excel-md uses Excel metadata plus markdown matching.",
    )

    args = parser.parse_args()

    if args.mode == "md-only":
        dataset = build_dataset_from_md_files(
            md_dir=args.md_dir,
            output_json=args.output,
            dry_run=args.dry_run,
        )
    else:
        dataset = build_dataset(
            excel_path=args.excel,
            md_dir=args.md_dir,
            output_json=args.output,
            dry_run=args.dry_run,
        )

    print(f"Built {len(dataset)} category records")
    if args.dry_run:
        print("Dry run enabled: no files were renamed and no JSON was written.")
    else:
        print(f"Wrote structured dataset to {args.output}")


if __name__ == "__main__":
    main()