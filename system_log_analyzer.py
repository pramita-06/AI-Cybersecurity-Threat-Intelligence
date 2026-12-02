
import csv
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

SUSPICIOUS_PATTERNS = {
    "Failed login": re.compile(
        r"failed login|login failed|authentication failure|"
        r"invalid password|logon failure", re.IGNORECASE
    ),
    "Account lockout": re.compile(
        r"account locked|account lockout|user locked out",
        re.IGNORECASE
    ),
    "Privilege escalation": re.compile(
        r"privilege escalation|sudo.*COMMAND|runas",
        re.IGNORECASE
    ),
    "Security tool disabled": re.compile(
        r"antivirus disabled|firewall disabled|"
        r"defender disabled|security service stopped",
        re.IGNORECASE
    ),
    "Suspicious command": re.compile(
        r"encodedcommand|mimikatz|powershell.*-enc\b|"
        r"certutil.*-decode", re.IGNORECASE
    ),
}


def analyze_log_file(file_path):
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError("The selected log file was not found.")

    if path.suffix.lower() not in {".txt", ".log", ".csv"}:
        raise ValueError("Only TXT, LOG, and CSV files are accepted.")

    events = []

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", errors="replace",
                       newline="") as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("The CSV file has no column headers.")

            for row in reader:
                text = " | ".join(
                    f"{key}: {value}"
                    for key, value in row.items()
                    if key and value
                )
                events.append(text)
    else:
        with path.open("r", encoding="utf-8-sig", errors="replace") as file:
            events = [line.strip() for line in file if line.strip()]

    if not events:
        raise ValueError("The log file contains no records.")

    results = []

    for number, event in enumerate(events, start=1):
        matches = [
            category
            for category, pattern in SUSPICIOUS_PATTERNS.items()
            if pattern.search(event)
        ]

        results.append({
            "Event Number": number,
            "Event": event,
            "Status": "Flagged for Review" if matches else "No Rule Match",
            "Matched Rules": "; ".join(matches) if matches else "None",
        })

    counts = Counter(
        rule
        for result in results
        for rule in result["Matched Rules"].split("; ")
        if rule != "None"
    )

    return {
        "total": len(results),
        "flagged": sum(
            result["Status"] == "Flagged for Review"
            for result in results
        ),
        "rule_counts": dict(counts),
        "results": results,
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
    }


if __name__ == "__main__":
    print("System Log Analyzer")
    log_path = input("Enter the full path to a TXT, LOG, or CSV file: ")

    try:
        report = analyze_log_file(log_path)
        print(f"\nTotal records: {report['total']}")
        print(f"Flagged for review: {report['flagged']}")

        for item in report["results"]:
            if item["Status"] == "Flagged for Review":
                print(f"\nEvent {item['Event Number']}: {item['Matched Rules']}")
                print(item["Event"])

    except (OSError, ValueError) as error:
        print(f"Analysis error: {error}")
