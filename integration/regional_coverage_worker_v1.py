"""Offline regional evidence audit worker. No Llama generation."""

import json
import os
import sys
from pathlib import Path

from integration.regional_knowledge_v1 import (
    load_staged_records,
    audit_knowledge_coverage,
)

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_ROOT = Path(
    os.environ.get("AGRIVISION_EXECUTORCH_ROOT", str(Path.home() / "agrivision-executorch"))
).expanduser().absolute()
STAGING = EVIDENCE_ROOT / "knowledge_registry/staging"
SCHEMA = EVIDENCE_ROOT / "knowledge_registry/evidence_schema_v1.json"


def main():
    output_path = Path(sys.argv[1])
    payload = json.loads(sys.stdin.read())

    labels = payload["labels"]
    region = payload["region"]
    class_name = payload["class_name"]

    staging = Path(payload.get("staging_root", str(STAGING)))
    records, rejected = load_staged_records(staging, SCHEMA)

    report = audit_knowledge_coverage(
        class_labels=labels,
        records=records,
        region=region,
        rejected_records=rejected,
    )

    selected = next(
        (
            item for item in report.class_coverage
            if item["class_label"] == class_name
        ),
        None,
    )

    result = {
        "status": "review_required",
        "region": region,
        "class_name": class_name,
        "class_recognized": selected is not None,
        "class_coverage": selected,
        "total_classes": report.total_classes,
        "covered_classes": report.covered_classes,
        "uncovered_classes": report.uncovered_classes,
        "records_loaded": report.records_loaded,
        "records_rejected": report.records_rejected,
        "records_pending_review": report.records_pending_review,
        "records_claiming_approval": report.records_claiming_approval,
        "evidence_authenticated": False,
        "llama_generation_allowed": False,
        "farmer_advisory_authorized": False,
    }

    result["reference_records"] = [
        {
            "record_id": record["record_id"],
            "evidence": record["evidence"],
            "sources": record["sources"],
            "review": record["review"],
        }
        for record in records
        if record.get("region", "").strip().casefold() == region.strip().casefold()
        and (
            record.get("crop", "").strip() + "___"
            + record.get("condition", "").strip()
        ) == class_name
        and record.get("review", {}).get("status") != "rejected"
    ]

    output_path.write_text(
        json.dumps(result),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
