"""Audit source label conventions and write a separate corrected manifest."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

FIELDS = [
    "image_path",
    "dataset",
    "split",
    "is_forgery",
    "signer_id",
    "target_signer_id",
    "target_mapping_status",
    "label_source",
    "mapping_evidence",
]
REQUIRED_INPUT_FIELDS = {"image_path", "dataset", "split", "is_forgery", "signer_id"}
VALID_SPLITS = {"train", "val", "validation", "test"}
VALID_MAPPING_STATUSES = {"verified", "unverified", "unknown"}
VERIFIED_TARGET_PROTOCOLS = {
    "BHSig260": (
        "SigNet, section 3.1.4, states that BHSig260 followed the GPDS300 protocol "
        "and has 24 genuine and 30 forged signatures per signer "
        "(https://ar5iv.labs.arxiv.org/html/1707.02131)."
    ),
    "CEDAR": (
        "SigNet, section 3.1.1, states that forgers imitated three CEDAR signers "
        "eight times each, producing 24 forged signatures per target signer; it "
        "links the CEDAR archive (https://ar5iv.labs.arxiv.org/html/1707.02131; "
        "https://cedar.buffalo.edu/NIJ/data/signatures.rar)."
    ),
}
RAW_SOURCE_MANIFESTS = {
    "BHSig260": Path("dataset/manifests/bhsig260.csv"),
    "CEDAR": Path("dataset/manifests/cedar.csv"),
    "SigResize": Path("dataset/manifests/sigresize.csv"),
}
CLEANING_REPORT = Path("cleaning_report.json")
AVAILABLE_PREPROCESSED_MANIFEST = Path("preprocessed_newdataset_grayscale/manifest.csv")


@dataclass(frozen=True)
class SourceIdentity:
    writer_id: str
    legacy_signer_id: str
    group: str
    path_is_forgery: bool
    convention_consistent: bool
    evidence: str


@dataclass
class AuditedRow:
    source: dict[str, str]
    corrected: dict[str, str]
    group: str
    source_identity: SourceIdentity | None
    consistent: bool
    source_error: str
    image_exists: bool


@dataclass
class SourceCoverage:
    datasets: dict[str, dict[str, object]]
    cleaning_report: dict[str, object] | None
    available_preprocessed_rows: int | None
    cedar_id7_files: int | None


def _parse_bool(value: str, row_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"row {row_number}: invalid is_forgery value {value!r}")


def _relative_parts(image_path: str, root: Path) -> tuple[str, ...] | None:
    path = Path(image_path).expanduser()
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not resolved.is_relative_to(root):
        return None
    return resolved.relative_to(root).parts


def _source_identity(dataset: str, parts: tuple[str, ...]) -> SourceIdentity | None:
    if dataset == "BHSig260" and len(parts) >= 4 and parts[0] == "BHSig260":
        class_dir, folder, filename = parts[1], parts[2], parts[-1]
        match = re.fullmatch(r"([BH])-S-(\d+)-([GF])-\d+\.(?:png|tif)", filename, re.I)
        if match is None:
            return None
        language_code, number_text, class_code = match.groups()
        language = "bn" if language_code.upper() == "B" else "hi"
        number = int(number_text)
        expected_folder = f"{language}_{number:03d}"
        path_is_forgery = class_dir.lower() in {"forgery", "forged"}
        if class_dir.lower() not in {"genuine", "forgery", "forged"}:
            return None
        return SourceIdentity(
            writer_id=f"BHSig260-{'Bengali' if language == 'bn' else 'Hindi'}-{number:03d}",
            legacy_signer_id=f"BHSig260_{language}_{number:03d}",
            group=f"BHSig260-{'Bengali' if language == 'bn' else 'Hindi'}",
            path_is_forgery=path_is_forgery,
            convention_consistent=(
                folder == expected_folder
                and (class_code.upper() == "F") == path_is_forgery
            ),
            evidence=(
                f"folder {folder!r} and filename {filename!r} encode "
                f"{language.upper()} signer {number:03d}"
            )
            if folder == expected_folder and (
                class_code.upper() == "F"
            ) == path_is_forgery
            else (
                f"expected folder {expected_folder!r} and a filename class token "
                f"matching directory {class_dir!r}; found {folder!r}/{filename!r}"
            ),
        )

    if dataset == "CEDAR" and len(parts) >= 4 and parts[0].lower() == "cedar":
        class_dir, folder, filename = parts[1], parts[2], parts[-1]
        match = re.fullmatch(r"(original|forgeries)_(\d+)_\d+\.png", filename, re.I)
        if match is None:
            return None
        prefix, number = match.groups()
        path_is_forgery = class_dir.lower() == "forgery"
        if class_dir.lower() not in {"genuine", "forgery"}:
            return None
        prefix_is_forgery = prefix.lower() == "forgeries"
        return SourceIdentity(
            writer_id=f"CEDAR-{number}",
            legacy_signer_id=f"CEDAR_{number}",
            group="CEDAR",
            path_is_forgery=path_is_forgery,
            convention_consistent=(
                folder == number and prefix_is_forgery == path_is_forgery
            ),
            evidence=(
                f"directory {class_dir!r}/{folder!r} and filename {filename!r} "
                f"encode CEDAR ID {number}"
            )
            if folder == number and prefix_is_forgery == path_is_forgery
            else (
                f"expected matching class directory, numeric folder, and filename "
                f"prefix; found {class_dir!r}/{folder!r}/{filename!r}"
            ),
        )

    if dataset == "SigResize" and len(parts) >= 4 and parts[0] == "SigResize":
        class_dir, folder = parts[1], parts[2]
        if class_dir.lower() not in {"genuine", "forgery"}:
            return None
        path_is_forgery = class_dir.lower() == "forgery"
        if not folder:
            return None
        return SourceIdentity(
            writer_id=f"SigResize-{folder}",
            legacy_signer_id=f"SigResize_{folder}",
            group="SigResize",
            path_is_forgery=path_is_forgery,
            convention_consistent=True,
            evidence=f"directory {class_dir!r}/{folder!r} encodes SigResize ID {folder}",
        )

    return None


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_INPUT_FIELDS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"input manifest missing columns: {sorted(missing)}")
        return [
            {name: (value or "").strip() for name, value in row.items()}
            for row in reader
        ]


def _canonical_writer_id(dataset: str, signer_id: str) -> str | None:
    if dataset == "BHSig260":
        match = re.fullmatch(
            r"(?:bhsig(?:260)?[_-])?(bn|hi)[_-](\d+)", signer_id, re.I
        )
        if match is not None:
            language, number = match.groups()
            label = "Bengali" if language.lower() == "bn" else "Hindi"
            return f"BHSig260-{label}-{int(number):03d}"
        match = re.fullmatch(r"BHSig260-(Bengali|Hindi)-(\d+)", signer_id, re.I)
        if match is not None:
            label, number = match.groups()
            return f"BHSig260-{label.title()}-{int(number):03d}"
        return None

    if dataset == "CEDAR":
        match = re.fullmatch(r"CEDAR[-_](\d+)", signer_id, re.I)
        return f"CEDAR-{int(match.group(1))}" if match is not None else None

    if dataset == "SigResize":
        match = re.fullmatch(r"SigResize[-_](.+)", signer_id, re.I)
        return f"SigResize-{match.group(1)}" if match is not None else None

    return None


def _source_coverage(
    repo_root: Path, audited: list[AuditedRow]
) -> SourceCoverage:
    corrected_by_dataset: dict[str, list[AuditedRow]] = defaultdict(list)
    for row in audited:
        corrected_by_dataset[row.corrected["dataset"]].append(row)

    cleaning_report_path = repo_root / CLEANING_REPORT
    cleaning_report: dict[str, object] | None = None
    cleaning_removed_by_dataset: dict[str, set[str]] = defaultdict(set)
    if cleaning_report_path.is_file():
        with cleaning_report_path.open(encoding="utf-8") as handle:
            loaded_report = json.load(handle)
        if not isinstance(loaded_report, dict):
            raise ValueError(f"invalid cleaning report object: {cleaning_report_path}")
        cleaning_report = loaded_report
        removed = loaded_report.get("signers_removed", [])
        if not isinstance(removed, list):
            raise ValueError(f"invalid signers_removed field: {cleaning_report_path}")
        for dataset in RAW_SOURCE_MANIFESTS:
            for signer_id in removed:
                if isinstance(signer_id, str):
                    writer_id = _canonical_writer_id(dataset, signer_id)
                    if writer_id:
                        cleaning_removed_by_dataset[dataset].add(writer_id)

    preprocessed_manifest_path = repo_root / AVAILABLE_PREPROCESSED_MANIFEST
    preprocessed_rows_by_writer: dict[str, Counter[str]] = defaultdict(Counter)
    available_preprocessed_rows: int | None = None
    if preprocessed_manifest_path.is_file():
        preprocessed_rows = _read_manifest(preprocessed_manifest_path)
        available_preprocessed_rows = len(preprocessed_rows)
        for row_number, row in enumerate(preprocessed_rows, start=2):
            dataset = row["dataset"]
            writer_id = _canonical_writer_id(dataset, row["signer_id"])
            if writer_id:
                class_name = (
                    "forgery"
                    if _parse_bool(row["is_forgery"], row_number)
                    else "genuine"
                )
                preprocessed_rows_by_writer[writer_id][class_name] += 1

    summary: dict[str, dict[str, object]] = {}
    for dataset, relative_path in RAW_SOURCE_MANIFESTS.items():
        path = repo_root / relative_path
        if not path.is_file():
            continue
        raw_rows = _read_manifest(path)
        raw_genuine = 0
        raw_forgery = 0
        raw_counts_by_writer: dict[str, Counter[str]] = defaultdict(Counter)
        raw_files_by_writer: Counter[str] = Counter()
        dataset_root = repo_root / "dataset"
        for row_number, row in enumerate(raw_rows, start=2):
            is_forgery = _parse_bool(row["is_forgery"], row_number)
            raw_forgery += is_forgery
            raw_genuine += not is_forgery
            writer_id = _canonical_writer_id(dataset, row["signer_id"])
            if writer_id is not None:
                raw_counts_by_writer[writer_id]["forgery" if is_forgery else "genuine"] += 1
                source_path = (dataset_root / row["image_path"]).resolve()
                if source_path.is_relative_to(dataset_root.resolve()) and source_path.is_file():
                    raw_files_by_writer[writer_id] += 1

        clean_rows = corrected_by_dataset.get(dataset, [])
        clean_writer_ids = {
            row.corrected["signer_id"]
            for row in clean_rows
            if row.corrected["is_forgery"] == "false" and row.corrected["signer_id"]
        }
        raw_writer_ids = set(raw_counts_by_writer)
        source_signers_not_clean = sorted(raw_writer_ids - clean_writer_ids)
        excluded_writers = []
        for writer_id in source_signers_not_clean:
            counts = raw_counts_by_writer[writer_id]
            excluded_writers.append(
                {
                    "writer_id": writer_id,
                    "raw_genuine": counts["genuine"],
                    "raw_forgery": counts["forgery"],
                    "raw_files_found": raw_files_by_writer[writer_id],
                    "preprocessed_rows": sum(
                        preprocessed_rows_by_writer[writer_id].values()
                    ),
                    "listed_in_minimum_count_removals": (
                        writer_id in cleaning_removed_by_dataset[dataset]
                    ),
                }
            )
        published_missing: list[str] = []
        if dataset == "CEDAR":
            expected_writer_ids = {f"CEDAR-{number}" for number in range(1, 56)}
            published_missing = sorted(expected_writer_ids - raw_writer_ids)

        summary[dataset] = {
            "raw_rows": len(raw_rows),
            "raw_genuine": raw_genuine,
            "raw_forgery": raw_forgery,
            "raw_signers": len(raw_writer_ids),
            "clean_rows": len(clean_rows),
            "clean_genuine": sum(
                row.corrected["is_forgery"] == "false" for row in clean_rows
            ),
            "clean_forgery": sum(
                row.corrected["is_forgery"] == "true" for row in clean_rows
            ),
            "clean_signers": len(clean_writer_ids),
            "source_signers_not_clean": source_signers_not_clean,
            "excluded_writers": excluded_writers,
            "published_missing": published_missing,
        }

    cedar_root = repo_root / "dataset" / "cedar"
    cedar_id7_files = None
    if cedar_root.is_dir():
        cedar_id7_files = sum(
            path.is_file()
            and re.fullmatch(r"(?:original|forgeries)_0?7_\d+\.png", path.name, re.I)
            is not None
            for path in cedar_root.rglob("*")
        )

    return SourceCoverage(
        datasets=summary,
        cleaning_report=cleaning_report,
        available_preprocessed_rows=available_preprocessed_rows,
        cedar_id7_files=cedar_id7_files,
    )


def _build_rows(
    source_rows: list[dict[str, str]], root: Path
) -> tuple[list[AuditedRow], set[str]]:
    staged: list[dict[str, object]] = []
    genuine_writer_ids: set[str] = set()
    errors: set[str] = set()

    for row_number, row in enumerate(source_rows, start=2):
        try:
            is_forgery = _parse_bool(row["is_forgery"], row_number)
        except ValueError as error:
            errors.add(str(error))
            is_forgery = row["is_forgery"].strip().lower() in {"true", "1", "yes"}
        split = row["split"].strip().lower()
        if split not in VALID_SPLITS:
            errors.add(f"row {row_number}: invalid split {row['split']!r}")

        parts = _relative_parts(row["image_path"], root)
        path_is_safe = parts is not None
        source = _source_identity(row["dataset"], parts) if parts is not None else None
        image_path = Path(row["image_path"]).expanduser()
        resolved = image_path.resolve() if image_path.is_absolute() else (root / image_path).resolve()
        image_exists = path_is_safe and resolved.is_file()
        if not path_is_safe:
            errors.add(f"row {row_number}: image path escapes image root")

        legacy_id = row["signer_id"].strip()
        consistent = (
            source is not None
            and source.convention_consistent
            and source.legacy_signer_id == legacy_id
            and source.path_is_forgery == is_forgery
        )
        if not image_exists:
            errors.add(f"row {row_number}: missing or unsafe image {row['image_path']!r}")
        if source is None:
            errors.add(f"row {row_number}: no recognized source identity convention")
        elif not consistent:
            errors.add(
                f"row {row_number}: manifest ID/class conflicts with source path "
                f"({legacy_id!r}; {source.evidence})"
            )

        group = source.group if source is not None else row["dataset"]
        if not is_forgery and consistent and source is not None:
            genuine_writer_ids.add(source.writer_id)

        staged.append(
            {
                "row": row,
                "is_forgery": is_forgery,
                "split": split,
                "source": source,
                "consistent": consistent,
                "group": group,
                "image_exists": image_exists,
                "row_number": row_number,
            }
        )

    audited: list[AuditedRow] = []
    for item in staged:
        row = item["row"]
        source = item["source"]
        consistent = bool(item["consistent"])
        is_forgery = bool(item["is_forgery"])
        group = str(item["group"])
        row_number = int(item["row_number"])
        target_signer_id = ""
        status = ""
        signer_id = ""

        if source is not None and consistent:
            if is_forgery:
                if source.writer_id in genuine_writer_ids:
                    target_signer_id = source.writer_id
                    status = (
                        "verified"
                        if row["dataset"] in VERIFIED_TARGET_PROTOCOLS
                        else "unverified"
                    )
                else:
                    status = "unknown"
            else:
                signer_id = source.writer_id

        if source is None:
            source_evidence = "Source path did not match a recognized dataset convention."
            label_source = "training_clean/manifest_clean.csv; source convention unavailable"
        else:
            source_evidence = source.evidence
            label_source = (
                f"training_clean/manifest_clean.csv; {source.group} source "
                "folder/filename convention"
            )
            if is_forgery and row["dataset"] in VERIFIED_TARGET_PROTOCOLS:
                label_source += "; published protocol evidence, not per-image provenance"

        if not is_forgery:
            mapping_evidence = (
                f"{source_evidence}; agrees with legacy signer_id "
                f"{row['signer_id']!r}. This supports the dataset identity convention, "
                "not independent per-image provenance or proof of physical authorship."
                if signer_id
                else (
                    f"{source_evidence}; legacy ID or class does not consistently "
                    "identify this genuine sample, so no writer ID was assigned."
                )
            )
        elif target_signer_id:
            if status == "verified":
                mapping_evidence = (
                    f"{source_evidence}; target agrees with legacy signer_id "
                    f"{row['signer_id']!r} and has a corresponding genuine identity. "
                    "Evidence tier: published protocol-level evidence, not original "
                    "per-image provenance. "
                    f"{VERIFIED_TARGET_PROTOCOLS[row['dataset']]} The local "
                    "folder/filename match is a separate consistency check."
                )
            else:
                mapping_evidence = (
                    f"{source_evidence}; candidate target agrees with legacy signer_id "
                    f"{row['signer_id']!r} and has a corresponding genuine identity. "
                    "Evidence tier: local path/manifest convention only. No published "
                    "target protocol or original per-image provenance is available; "
                    "candidate remains unverified."
                )
        else:
            mapping_evidence = (
                f"{source_evidence}; target could not be consistently resolved from "
                "the source convention and manifest, so target_signer_id is blank. "
                "No original per-image provenance is available."
            )

        corrected = {
            "image_path": row["image_path"],
            "dataset": row["dataset"],
            "split": row["split"],
            "is_forgery": "true" if is_forgery else "false",
            "signer_id": signer_id,
            "target_signer_id": target_signer_id,
            "target_mapping_status": status,
            "label_source": label_source,
            "mapping_evidence": mapping_evidence,
        }
        audited.append(
            AuditedRow(
                source=row,
                corrected=corrected,
                group=group,
                source_identity=source,
                consistent=consistent,
                source_error="" if consistent else f"row {row_number}: inconsistent source mapping",
                image_exists=bool(item["image_exists"]),
            )
        )

    return audited, genuine_writer_ids


def _validate(
    audited: list[AuditedRow], original_rows: list[dict[str, str]]
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    notes: list[str] = []
    paths = [row.corrected["image_path"] for row in audited]
    duplicate_paths = sorted(path for path, count in Counter(paths).items() if count > 1)
    if duplicate_paths:
        failures.append(f"duplicate image paths: {len(duplicate_paths)}")
    else:
        notes.append("image paths are unique")

    if any(not row.image_exists for row in audited):
        failures.append(
            f"missing/unsafe images: {sum(not row.image_exists for row in audited)}"
        )
    else:
        notes.append("all referenced image files exist under the image root")

    genuine_rows = [row for row in audited if row.corrected["is_forgery"] == "false"]
    forged_rows = [row for row in audited if row.corrected["is_forgery"] == "true"]
    missing_genuine_ids = sum(not row.corrected["signer_id"] for row in genuine_rows)
    if missing_genuine_ids:
        failures.append(f"genuine rows missing verified-by-convention writer IDs: {missing_genuine_ids}")
    else:
        notes.append("every genuine row has a globally namespaced writer ID")

    forged_with_signer_id = sum(bool(row.corrected["signer_id"]) for row in forged_rows)
    if forged_with_signer_id:
        failures.append(f"forgeries incorrectly placed in signer_id: {forged_with_signer_id}")
    else:
        notes.append("forgery target candidates are separate from signer_id")

    invalid_statuses = sum(
        row.corrected["target_mapping_status"] not in VALID_MAPPING_STATUSES
        for row in forged_rows
    )
    if invalid_statuses:
        failures.append(f"forgeries with invalid/missing mapping status: {invalid_statuses}")
    else:
        notes.append("every forgery has a valid mapping status")

    writer_ids = {row.corrected["signer_id"] for row in genuine_rows}
    bad_targets = sum(
        bool(row.corrected["target_signer_id"])
        and row.corrected["target_signer_id"] not in writer_ids
        for row in forged_rows
    )
    if bad_targets:
        failures.append(f"candidate target IDs without a genuine writer record: {bad_targets}")
    else:
        notes.append("every nonblank candidate target refers to a genuine writer ID")

    if any(not row.consistent for row in audited):
        failures.append(f"source path/manifest class or ID inconsistencies: {sum(not row.consistent for row in audited)}")
    else:
        notes.append("source path class/identity conventions agree with the input manifest")

    if len(audited) != len(original_rows):
        failures.append("row count changed")
    elif any(
        row.corrected["image_path"] != old["image_path"]
        or row.corrected["dataset"] != old["dataset"]
        or row.corrected["split"] != old["split"]
        for row, old in zip(audited, original_rows)
    ):
        failures.append("image_path, dataset, or split values changed")
    else:
        notes.append("row count, image_path, dataset, and split are preserved")

    split_by_writer: dict[str, set[str]] = defaultdict(set)
    target_splits: dict[str, set[str]] = defaultdict(set)
    for row in genuine_rows:
        split_by_writer[row.corrected["signer_id"]].add(row.corrected["split"].lower())
    for row in forged_rows:
        target = row.corrected["target_signer_id"]
        if target:
            target_splits[target].add(row.corrected["split"].lower())
    target_split_mismatches = sum(
        row.corrected["split"].lower()
        not in split_by_writer.get(row.corrected["target_signer_id"], set())
        for row in forged_rows
        if row.corrected["target_signer_id"]
    )
    split_conflicts = sum(len(splits) > 1 for splits in split_by_writer.values())
    split_conflicts += sum(len(splits) > 1 for splits in target_splits.values())
    if split_conflicts:
        failures.append(f"writer or candidate-target IDs cross splits: {split_conflicts}")
    else:
        notes.append("genuine writer and candidate-target identities remain split-disjoint")
    if target_split_mismatches:
        failures.append(
            "forged samples assigned to a different split than their genuine target writer: "
            f"{target_split_mismatches}"
        )
    else:
        notes.append(
            "every forged sample split matches the split assigned to its genuine target writer"
        )

    return failures, notes


def _report(
    audited: list[AuditedRow],
    input_path: Path,
    output_path: Path,
    failures: list[str],
    validation_notes: list[str],
    source_coverage: SourceCoverage,
) -> str:
    grouped: dict[str, list[AuditedRow]] = defaultdict(list)
    for row in audited:
        grouped[row.group].append(row)

    lines = [
        "# Dataset label and target-mapping audit",
        "",
        "## Scope",
        "",
        f"- Input manifest: `{input_path}`",
        f"- Corrected manifest: `{output_path}`",
        f"- Rows inspected: {len(audited):,}",
        "- Original manifest and training pipeline were not modified.",
        "- No model changes or training were performed.",
        "- `signer_id` is populated only for genuine samples. Forged samples have a separate candidate `target_signer_id`.",
        "- Target-mapping status applies to forged samples; it is blank for genuine samples.",
        "- `verified` means supported by published protocol evidence; it does not mean original per-image provenance was obtained or checked.",
        "",
        "## Dataset results",
        "",
        "| Dataset/group | Genuine | Forged | Verified target | Unverified candidate | Unknown target | Genuine writer ID missing/inconsistent | Forgery target missing/inconsistent |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    totals = Counter()
    for group in sorted(grouped):
        records = grouped[group]
        genuine = [row for row in records if row.corrected["is_forgery"] == "false"]
        forged = [row for row in records if row.corrected["is_forgery"] == "true"]
        verified = sum(row.corrected["target_mapping_status"] == "verified" for row in forged)
        unverified = sum(row.corrected["target_mapping_status"] == "unverified" for row in forged)
        unknown = sum(row.corrected["target_mapping_status"] == "unknown" for row in forged)
        genuine_bad = sum(not row.corrected["signer_id"] for row in genuine)
        forgery_bad = sum(
            row.corrected["target_mapping_status"] == "unknown"
            or not row.corrected["target_signer_id"]
            for row in forged
        )
        lines.append(
            f"| {group} | {len(genuine)} | {len(forged)} | {verified} | {unverified} | "
            f"{unknown} | {genuine_bad} | {forgery_bad} |"
        )
        totals.update(
            genuine=len(genuine),
            forged=len(forged),
            verified=verified,
            unverified=unverified,
            unknown=unknown,
            genuine_bad=genuine_bad,
            forgery_bad=forgery_bad,
        )
    lines.extend(
        [
            f"| **Total** | **{totals['genuine']}** | **{totals['forged']}** | "
            f"**{totals['verified']}** | **{totals['unverified']}** | "
            f"**{totals['unknown']}** | **{totals['genuine_bad']}** | "
            f"**{totals['forgery_bad']}** |",
            "",
            "## Mapping decisions and evidence",
            "",
            "- **CEDAR — verified at protocol level:** SigNet, section 3.1.1, describes imitations of CEDAR signers and 24 forged samples per genuine signer, and links the CEDAR archive. This supports the dataset target convention when combined with matching local IDs. It is not original per-image provenance.",
            "- **BHSig260 Bengali/Hindi — verified at protocol level:** SigNet, section 3.1.4, reports the GPDS300 protocol with 24 genuine and 30 forged signatures per signer. Combined with matching source IDs, this supports the target convention. It is not original per-image provenance.",
            "- **SigResize — unverified:** only folder/manifest agreement is available; neither published target-protocol evidence nor original per-image provenance was found.",
            "- Status values are unchanged from the prior corrected manifest. Published protocol evidence and local path consistency are recorded separately from original per-image provenance, which was not available or inspected.",
            "- No visual inspection or model score was used to infer labels. Genuine IDs are source-convention IDs, not independent proof of physical authorship.",
            "",
            "## Raw-source coverage versus corrected manifest",
            "",
            "The corrected manifest is derived from the existing cleaned manifest, not from every image in the raw-source manifests. Counts below make that scope explicit.",
            "",
            "| Dataset | Raw source rows (genuine / forged) | Raw signers | Corrected rows (genuine / forged) | Corrected signers | Raw signer IDs absent from corrected manifest |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for dataset, summary in sorted(source_coverage.datasets.items()):
        absent = summary["source_signers_not_clean"]
        absent_text = ", ".join(str(value) for value in absent) if absent else "none"
        lines.append(
            f"| {dataset} | {summary['raw_rows']} "
            f"({summary['raw_genuine']} / {summary['raw_forgery']}) | "
            f"{summary['raw_signers']} | {summary['clean_rows']} "
            f"({summary['clean_genuine']} / {summary['clean_forgery']}) | "
            f"{summary['clean_signers']} | {absent_text} |"
        )
    cedar_summary = source_coverage.datasets.get("CEDAR")
    if cedar_summary and cedar_summary["published_missing"]:
        missing = ", ".join(str(value) for value in cedar_summary["published_missing"])
        lines.append(
            f"\nThe published CEDAR protocol describes 55 signers, but the raw local source manifest lacks: {missing}. "
            f"Matching filenames found in the extracted `dataset/cedar` tree: "
            f"{source_coverage.cedar_id7_files if source_coverage.cedar_id7_files is not None else 'not checked'}."
        )
    lines.extend(["", "## Missing-writer investigation", ""])
    lines.extend(
        [
            "| Dataset | Writer | Raw rows (genuine / forged) | Raw files found | Available preprocessed rows | Finding |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for dataset, summary in sorted(source_coverage.datasets.items()):
        for writer in summary["excluded_writers"]:
            if writer["listed_in_minimum_count_removals"]:
                finding = (
                    "Listed in cleaning_report.json as removed by the minimum-sample "
                    "count filter after deduplication; exact post-dedup class counts "
                    "were not recorded."
                )
            else:
                finding = (
                    "Present in raw sources but absent from corrected manifest; not "
                    "listed in the minimum-count removal list, so the exact removal "
                    "stage is unresolved."
                )
            lines.append(
                f"| {dataset} | {writer['writer_id']} | "
                f"{writer['raw_genuine']} / {writer['raw_forgery']} | "
                f"{writer['raw_files_found']} | {writer['preprocessed_rows']} | {finding} |"
            )
    if source_coverage.cleaning_report is not None:
        cleaning_report = source_coverage.cleaning_report
        removed = cleaning_report.get("signers_removed", [])
        removed_names = ", ".join(sorted(map(str, removed)))
        before_rows = cleaning_report.get("rows", {})
        before_count = before_rows.get("before") if isinstance(before_rows, dict) else None
        lines.extend(
            [
                "",
                f"The available cleaning report records {cleaning_report.get('exact_duplicates_removed', 'unknown')} exact-pixel duplicate rows removed and lists {len(removed)} signers removed by the minimum-sample-count filter: {removed_names or 'none'}.",
            ]
        )
        if before_count is not None and source_coverage.available_preprocessed_rows is not None:
            lines.append(
                f"The cleaning report records {before_count} input rows, while the currently available grayscale preprocessing manifest has {source_coverage.available_preprocessed_rows} rows and does not document itself as that exact input. Therefore it cannot establish the row-level removal mechanism for CEDAR-44."
            )
    else:
        lines.append("\nNo cleaning_report.json was available to identify cleaning-stage exclusions.")
    if cedar_summary and cedar_summary["published_missing"]:
        lines.append(
            "CEDAR-7 has no row in the raw source manifest and no matching filename in the extracted local source tree. It is missing from locally available source data; the repository does not establish whether the original archive omitted it or local extraction was incomplete."
        )
    lines.extend(
        [
            "",
            "## Validation",
            "",
        ]
    )
    lines.extend(f"- PASS: {note}" for note in validation_notes)
    if failures:
        lines.extend(["", "### Failed checks", ""])
        lines.extend(f"- FAIL: {failure}" for failure in failures)
    else:
        lines.extend(["", "**Overall: PASS**", ""])

    lines.extend(
        [
            "## Unresolved issues",
            "",
            "1. Obtain original per-image provenance for CEDAR/BHSig260 if per-image verification, rather than protocol-level mapping support, is required.",
            "2. Obtain SigResize provider documentation or per-image provenance stating whether `Forgery/<id>` is the imitated target; keep its mappings unverified until then.",
            "3. Recover the exact historical cleaner input and per-row deduplication log to determine why CEDAR-44 is absent; the available cleaning report does not list it among minimum-count removals.",
            "4. Establish whether CEDAR-7 was absent from the original archive or lost during local extraction; do not synthesize its samples or ID.",
            "5. The current training loader requires a nonempty `signer_id` for every row and does not understand these new fields. This corrected manifest is an audit artifact and is intentionally not wired into the training pipeline.",
            "",
            "## Provenance",
            "",
            f"- Input source: `{input_path}`",
            "- Local manifest-generation rules: `preprocessing/build_manifests.py`",
            "- Prior local evidence: `docs/dataset_verification_audit.json`",
            "- Dataset image-root validation from the prior audit: `training_clean/validate_report.json`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo_root / "training_clean" / "manifest_clean.csv",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=repo_root / "training_clean",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=repo_root / "training_clean" / "manifest_labels_corrected_v2.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=repo_root
        / "reports"
        / "dataset_label_audit"
        / "report_evidence_reviewed_v2.md",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    image_root = args.image_root.expanduser().resolve()
    output_manifest = args.output_manifest.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    if output_manifest.exists() or report_path.exists():
        parser.error(
            "refusing to overwrite an existing output; choose new output paths"
        )

    source_rows = _read_manifest(manifest_path)
    audited, _ = _build_rows(source_rows, image_root)
    failures, validation_notes = _validate(audited, source_rows)
    source_coverage = _source_coverage(repo_root, audited)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = _report(
        audited,
        manifest_path,
        output_manifest,
        failures,
        validation_notes,
        source_coverage,
    )

    with output_manifest.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(row.corrected for row in audited)
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write(report)

    print(f"corrected manifest: {output_manifest}")
    print(f"audit report:       {report_path}")
    print(f"rows:               {len(audited):,}")
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("validation:         PASS")
    for note in validation_notes:
        print(f"  PASS: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
