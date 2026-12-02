
from pathlib import Path
import threading
import live_monitor
# Background thread for live network monitoring
monitor_thread = None
monitor_lock = threading.Lock()
from uuid import uuid4
import csv
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_from_directory, jsonify
from system_log_analyzer import analyze_log_file


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
UPLOAD_DIR = BASE_DIR / "uploads"
LIVE_DATA_FILE = BASE_DIR / "data" / "live_flows.csv"
REPORT_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)


# Load validated network traffic classification models
classifier = joblib.load(
    MODEL_DIR / "threat_classifier_validated.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder_validated.pkl"
)

feature_names = joblib.load(
    MODEL_DIR / "feature_names_validated.pkl"
)

# Load anomaly detection models (unchanged)
anomaly_detector = joblib.load(
    MODEL_DIR / "anomaly_detector.pkl"
)

anomaly_scaler = joblib.load(
    MODEL_DIR / "anomaly_scaler.pkl"
)

anomaly_features = joblib.load(
    MODEL_DIR / "anomaly_features.pkl"
)

def get_threat_severity(attack, anomaly_status):
    """Assign a rule-based review priority to network traffic."""

    is_attack = str(attack).strip().upper() != "BENIGN"
    is_anomaly = anomaly_status == "Potential Anomaly"

    if is_attack and is_anomaly:
        return "Critical"

    if is_attack:
        return "High"

    if is_anomaly:
        return "Medium"

    return "Low"


def get_alert_details(attack, anomaly_status):
    """Generate an explanatory alert for network traffic."""

    severity = get_threat_severity(attack, anomaly_status)

    if severity == "Critical":
        return (
            severity,
            "Alert - Immediate Review",
            "A potential attack category was predicted and an "
            "anomaly was flagged. Investigate this traffic promptly."
        )

    if severity == "High":
        return (
            severity,
            "Alert - Investigation Required",
            "A potential attack category was predicted. "
            "Investigate the traffic to verify the finding."
        )

    if severity == "Medium":
        return (
            severity,
            "Alert - Review Recommended",
            "An unusual traffic pattern was flagged. "
            "Investigate it to determine whether it is suspicious."
        )

    return (
        severity,
        "No Immediate Alert",
        "No attack category or anomaly was flagged. "
        "This does not guarantee that the traffic is safe."
    )


def analyze_traffic(data):
    """Classify network traffic and flag potential anomalies."""

    required_features = set(feature_names) | set(anomaly_features)
    missing = sorted(required_features - set(data.columns))

    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing)
        )

    rf_input = data[feature_names].copy()
    anomaly_input = data[anomaly_features].copy()

    for frame in (rf_input, anomaly_input):
        for column in frame.columns:
            frame[column] = pd.to_numeric(
                frame[column], errors="coerce"
            )

        frame.replace([np.inf, -np.inf], np.nan, inplace=True)
        frame.fillna(0, inplace=True)

    predictions = classifier.predict(rf_input)

    attack_names = label_encoder.inverse_transform(
        predictions.astype(int)
    )

    scaled = anomaly_scaler.transform(anomaly_input)
    anomaly_predictions = anomaly_detector.predict(scaled)

    results = data.copy()

    results["Predicted Threat"] = attack_names

    results["Anomaly Status"] = np.where(
        anomaly_predictions == -1,
        "Potential Anomaly",
        "No Anomaly Flagged",
    )

    severity_details = [
        get_alert_details(attack, anomaly)
        for attack, anomaly in zip(
            results["Predicted Threat"],
            results["Anomaly Status"],
        )
    ]

    results["Threat Severity"] = [
        item[0] for item in severity_details
    ]

    results["Alert Status"] = [
        item[1] for item in severity_details
    ]

    results["Alert Message"] = [
        item[2] for item in severity_details
    ]

    return results
def render_dashboard(
    result=None,
    error=None,
    batch_result=None,
    log_result=None,
):
    """Render the dashboard with the relevant analysis results."""

    performance_metrics = {}
    classification_report = None
    dataset_statistics = None

    try:
        metrics_path = REPORT_DIR / "performance_metrics.csv"

        if metrics_path.exists():
            metrics_df = pd.read_csv(metrics_path)
            performance_metrics = dict(
                zip(metrics_df.iloc[:, 0], metrics_df.iloc[:, 1])
            )

        classification_path = REPORT_DIR / "classification_report.csv"

        if classification_path.exists():
            classification_report = pd.read_csv(classification_path)

        statistics_path = REPORT_DIR / "dataset_statistics.csv"

        if statistics_path.exists():
            dataset_statistics = pd.read_csv(statistics_path)

    except Exception as e:
        print("Performance report loading error:", e)

    return render_template(
        "index.html",
        features=feature_names,
        result=result,
        error=error,
        batch_result=batch_result,
        log_result=log_result,
        performance_metrics=performance_metrics,
        classification_report=classification_report,
        dataset_statistics=dataset_statistics,
    )


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None

    if request.method == "POST":
        try:
            traffic = {}

            for feature in feature_names:
                value = request.form.get(feature, "").strip()

                if not value:
                    raise ValueError(
                        f"Please enter a value for {feature}."
                    )

                traffic[feature] = float(value)

            input_data = pd.DataFrame(
                [traffic],
                columns=feature_names,
            )

            if not np.isfinite(input_data.to_numpy()).all():
                raise ValueError("Enter valid finite numbers.")

            analyzed = analyze_traffic(input_data)
            row = analyzed.iloc[0]

            result = {
                "attack": str(row["Predicted Threat"]),
                "anomaly": str(row["Anomaly Status"]),
                "severity": str(row["Threat Severity"]),
                "alert_status": str(row["Alert Status"]),
                "alert_message": str(row["Alert Message"]),
                "is_anomaly": (
                    row["Anomaly Status"] == "Potential Anomaly"
                ),
                "is_alert": (
                    row["Alert Status"] != "No Immediate Alert"
                ),
            }

        except (ValueError, TypeError) as exc:
            error = str(exc)

        except Exception:
            app.logger.exception("Manual analysis failed")
            error = (
                "Analysis failed. Check the VS Code terminal "
                "for details."
            )

    return render_dashboard(result=result, error=error)


@app.route("/batch", methods=["POST"])
def batch_analysis():
    try:
        uploaded = request.files.get("file")

        if not uploaded or not uploaded.filename:
            raise ValueError("Please select a CSV file.")

        if not uploaded.filename.lower().endswith(".csv"):
            raise ValueError("Only CSV files are accepted.")

        data = pd.read_csv(uploaded)

        if data.empty:
            raise ValueError(
                "The uploaded CSV contains no records."
            )

        analyzed = analyze_traffic(data)

        report_name = f"threat_report_{uuid4().hex}.csv"

        analyzed.to_csv(
            REPORT_DIR / report_name,
            index=False,
        )

        total = len(analyzed)

        attack_counts = (
            analyzed["Predicted Threat"].value_counts()
        )

        anomaly_count = int(
            (
                analyzed["Anomaly Status"]
                == "Potential Anomaly"
            ).sum()
        )

        alert_count = int(
            (
                analyzed["Alert Status"]
                != "No Immediate Alert"
            ).sum()
        )

        severity_counts = (
            analyzed["Threat Severity"]
            .value_counts()
            .to_dict()
        )

        batch_result = {
            "total": total,
            "anomalies": anomaly_count,
            "normal": total - anomaly_count,
            "alerts": alert_count,
            "severity_counts": severity_counts,
            "attack_counts": attack_counts.to_dict(),
            "rows": analyzed.head(100).to_dict(
                orient="records"
            ),
            "columns": analyzed.columns.tolist(),
            "shown": min(total, 100),
            "report_name": report_name,
        }

        return render_dashboard(
            batch_result=batch_result
        )

    except (
        ValueError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        return render_dashboard(error=str(exc))

    except Exception:
        app.logger.exception("Batch analysis failed")

        return render_dashboard(
            error=(
                "Batch analysis failed. "
                "Check the VS Code terminal."
            )
        )


@app.route("/system-logs", methods=["POST"])
def system_log_analysis():
    uploaded = request.files.get("log_file")
    saved_path = None

    try:
        if not uploaded or not uploaded.filename:
            raise ValueError(
                "Please select a system-log file."
            )

        suffix = Path(uploaded.filename).suffix.lower()

        if suffix not in {".txt", ".log", ".csv"}:
            raise ValueError(
                "Only TXT, LOG, and CSV files are accepted."
            )

        # Generate a safe temporary filename.
        saved_path = UPLOAD_DIR / (
            f"log_{uuid4().hex}{suffix}"
        )

        uploaded.save(saved_path)

        log_result = analyze_log_file(saved_path)

        # Save a report containing all analyzed events.
        report_name = (
            f"system_log_report_{uuid4().hex}.csv"
        )

        report_path = REPORT_DIR / report_name

        pd.DataFrame(
            log_result["results"]
        ).to_csv(
            report_path,
            index=False,
            quoting=csv.QUOTE_MINIMAL,
        )

        log_result["report_name"] = report_name

        log_result["rule_counts"] = dict(
            Counter(log_result["rule_counts"])
        )

        return render_dashboard(
            log_result=log_result
        )

    except (
        ValueError,
        OSError,
        pd.errors.ParserError,
    ) as exc:
        return render_dashboard(error=str(exc))

    except Exception:
        app.logger.exception(
            "System-log analysis failed"
        )

        return render_dashboard(
            error=(
                "System-log analysis failed. "
                "Check the VS Code terminal."
            )
        )

    finally:
        if saved_path is not None:
            try:
                saved_path.unlink(missing_ok=True)
            except OSError:
                app.logger.warning(
                    "Could not remove temporary uploaded log."
                )
# ==========================================
# START LIVE NETWORK MONITORING
# ==========================================

@app.route("/start-monitoring", methods=["POST"])
def start_monitoring_api():

    global monitor_thread

    with monitor_lock:

        # Check whether monitoring is already running.
        if monitor_thread is not None and monitor_thread.is_alive():
            return jsonify({
                "monitoring": True,
                "message": "Live monitoring is already running."
            })

        # Reset the stop signal before starting.
        live_monitor.stop_event.clear()

        # Start packet capture in a background thread.
        monitor_thread = threading.Thread(
            target=live_monitor.start_monitoring,
            daemon=True
        )

        monitor_thread.start()

    return jsonify({
        "monitoring": True,
        "message": "Live monitoring start request sent."
    })


# ==========================================
# STOP LIVE NETWORK MONITORING
# ==========================================

@app.route("/stop-monitoring", methods=["POST"])
def stop_monitoring_api():

    if monitor_thread is None or not monitor_thread.is_alive():
        return jsonify({
            "monitoring": False,
            "message": "Live monitoring is not running."
        })

    live_monitor.stop_monitoring()

    return jsonify({
        "monitoring": False,
        "message": "Live monitoring stop request sent."
    })
# ==========================================
# LIVE NETWORK MONITORING API
# ==========================================

@app.route("/live-data", methods=["GET"])
def live_data():

    try:

        # Check whether the live monitor has created its CSV.
        if not LIVE_DATA_FILE.exists():

            return jsonify({
                "monitoring": False,
                "message": "Waiting for live network monitoring to start.",
                "total_flows": 0,
                "anomalies": 0,
                "normal": 0,
                "alerts": 0,
                "rows": []
            })

        # Read captured network flows.
        data = pd.read_csv(LIVE_DATA_FILE)

        if data.empty:

            return jsonify({
                "monitoring": True,
                "message": "Monitoring is running. Waiting for network flows.",
                "total_flows": 0,
                "anomalies": 0,
                "normal": 0,
                "alerts": 0,
                "rows": []
            })

        # Analyze only the latest 500 flows to keep refreshes efficient.
        recent_data = data.tail(500).copy()

        # Run Random Forest and Isolation Forest.
        analyzed = analyze_traffic(recent_data)

        # Calculate statistics for the analyzed recent flows.
        total = len(analyzed)

        anomaly_count = int(
            (
                analyzed["Anomaly Status"]
                == "Potential Anomaly"
            ).sum()
        )

        alert_count = int(
            (
                analyzed["Alert Status"]
                != "No Immediate Alert"
            ).sum()
        )

        # Display the latest 50 analyzed flows.
        recent_rows = analyzed.tail(50).copy()

        recent_rows = recent_rows.replace(
            [np.inf, -np.inf], np.nan
        ).fillna("")

        rows = recent_rows.to_dict(orient="records")

        return jsonify({

            "monitoring": True,

            "message": "Live network data received successfully.",

            "total_flows": int(len(data)),

            "analyzed_flows": total,

            "anomalies": anomaly_count,

            "normal": total - anomaly_count,

            "alerts": alert_count,

            "rows": rows

        })

    except (
        ValueError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError
    ) as exc:

        return jsonify({
            "monitoring": False,
            "message": str(exc),
            "total_flows": 0,
            "anomalies": 0,
            "normal": 0,
            "alerts": 0,
            "rows": []
        }), 400

    except Exception:

        app.logger.exception("Live monitoring API failed")

        return jsonify({
            "monitoring": False,
            "message": "Live analysis failed. Check the VS Code terminal.",
            "total_flows": 0,
            "anomalies": 0,
            "normal": 0,
            "alerts": 0,
            "rows": []
        }), 500



@app.route("/download/<filename>")
def download_report(filename):
    valid_prefix = (
        filename.startswith("threat_report_")
        or filename.startswith("system_log_report_")
    )

    if (
        not valid_prefix
        or not filename.endswith(".csv")
        or Path(filename).name != filename
    ):
        return "Invalid report filename.", 400

    return send_from_directory(
        REPORT_DIR,
        filename,
        as_attachment=True,
    )


@app.errorhandler(413)
def file_too_large(error):
    return "File exceeds the 50 MB upload limit.", 413


if __name__ == "__main__":
        app.run(debug=True, use_reloader=False)
