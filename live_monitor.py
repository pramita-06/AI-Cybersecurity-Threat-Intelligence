
import csv
import time
import threading
import live_monitor
from pathlib import Path
from statistics import mean, stdev

from scapy.all import AsyncSniffer, IP, IPv6, TCP, UDP, conf


# ==========================================
# 1. CONFIGURATION
# ==========================================

INTERFACE = conf.iface

IDLE_TIMEOUT = 5
MAX_FLOW_DURATION = 30

OUTPUT_FILE = Path(__file__).resolve().parent / "data" / "live_flows.csv"
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. MODEL FEATURE NAMES
# ==========================================

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Mean",
    "Packet Length Std",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "ACK Flag Count",
    "Average Packet Size",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Init_Win_bytes_forward"
]


# ==========================================
# 3. ACTIVE FLOW STORAGE
# ==========================================

active_flows = {}
flow_lock = threading.Lock()


# ==========================================
# 4. EXTRACT PACKET INFORMATION
# ==========================================

def get_packet_info(packet):

    if IP in packet:
        ip = packet[IP]
        source_ip = ip.src
        destination_ip = ip.dst
        packet_length = len(ip)

    elif IPv6 in packet:
        ip = packet[IPv6]
        source_ip = ip.src
        destination_ip = ip.dst
        packet_length = len(ip)

    else:
        return None

    if TCP in packet:
        protocol = "TCP"
        source_port = packet[TCP].sport
        destination_port = packet[TCP].dport
        flags = int(packet[TCP].flags)
        window_size = int(packet[TCP].window)

    elif UDP in packet:
        protocol = "UDP"
        source_port = packet[UDP].sport
        destination_port = packet[UDP].dport
        flags = 0
        window_size = 0

    else:
        return None

    return {
        "src_ip": source_ip,
        "dst_ip": destination_ip,
        "src_port": int(source_port),
        "dst_port": int(destination_port),
        "protocol": protocol,
        "length": packet_length,
        "flags": flags,
        "window": window_size,
        "timestamp": float(packet.time)
    }


# ==========================================
# 5. CREATE FLOW KEY
# ==========================================

def get_flow_key(info):

    endpoint1 = (
        info["src_ip"],
        info["src_port"]
    )

    endpoint2 = (
        info["dst_ip"],
        info["dst_port"]
    )

    endpoints = tuple(sorted([endpoint1, endpoint2]))

    return (
        info["protocol"],
        endpoints
    )


# ==========================================
# 6. UPDATE FLOW INFORMATION
# ==========================================

def update_flow(info):

    key = get_flow_key(info)

    if key not in active_flows:

        active_flows[key] = {
            "src_ip": info["src_ip"],
            "dst_ip": info["dst_ip"],
            "src_port": info["src_port"],
            "dst_port": info["dst_port"],
            "protocol": info["protocol"],
            "start_time": info["timestamp"],
            "last_seen": info["timestamp"],

            "fwd_packets": [],
            "bwd_packets": [],
            "packet_lengths": [],

            "total_fwd_bytes": 0,
            "total_bwd_bytes": 0,

            "fin": 0,
            "syn": 0,
            "rst": 0,
            "ack": 0,

            "initial_window": info["window"]
        }

    flow = active_flows[key]

    is_forward = (
        info["src_ip"] == flow["src_ip"]
        and info["src_port"] == flow["src_port"]
    )

    if is_forward:

        flow["fwd_packets"].append(info["length"])
        flow["total_fwd_bytes"] += info["length"]

    else:

        flow["bwd_packets"].append(info["length"])
        flow["total_bwd_bytes"] += info["length"]

    flow["packet_lengths"].append(info["length"])

    flags = info["flags"]

    flow["fin"] += bool(flags & 0x01)
    flow["syn"] += bool(flags & 0x02)
    flow["rst"] += bool(flags & 0x04)
    flow["ack"] += bool(flags & 0x10)

    flow["last_seen"] = info["timestamp"]


# ==========================================
# 7. EXTRACT 20 FLOW FEATURES
# ==========================================

def extract_features(flow):

    fwd = flow["fwd_packets"]
    bwd = flow["bwd_packets"]
    all_packets = flow["packet_lengths"]

    total_packets = len(all_packets)

    duration = (
        flow["last_seen"] - flow["start_time"]
    ) * 1000000

    duration_seconds = duration / 1000000

    total_bytes = (
        flow["total_fwd_bytes"]
        + flow["total_bwd_bytes"]
    )

    flow_bytes_per_second = (
        total_bytes / duration_seconds
        if duration_seconds > 0 else 0
    )

    flow_packets_per_second = (
        total_packets / duration_seconds
        if duration_seconds > 0 else 0
    )

    packet_std = (
        stdev(all_packets)
        if len(all_packets) > 1 else 0
    )

    return {
        "Destination Port": flow["dst_port"],
        "Flow Duration": duration,

        "Total Fwd Packets": len(fwd),
        "Total Backward Packets": len(bwd),

        "Total Length of Fwd Packets":
            flow["total_fwd_bytes"],

        "Total Length of Bwd Packets":
            flow["total_bwd_bytes"],

        "Fwd Packet Length Mean":
            mean(fwd) if fwd else 0,

        "Bwd Packet Length Mean":
            mean(bwd) if bwd else 0,

        "Flow Bytes/s": flow_bytes_per_second,
        "Flow Packets/s": flow_packets_per_second,

        "Packet Length Mean": mean(all_packets),
        "Packet Length Std": packet_std,

        "FIN Flag Count": flow["fin"],
        "SYN Flag Count": flow["syn"],
        "RST Flag Count": flow["rst"],
        "ACK Flag Count": flow["ack"],

        "Average Packet Size": total_bytes / total_packets,

        "Subflow Fwd Packets": len(fwd),
        "Subflow Bwd Packets": len(bwd),

        "Init_Win_bytes_forward": flow["initial_window"]
    }


# ==========================================
# 8. SAVE COMPLETED FLOW
# ==========================================

def save_flow(flow):

    features = extract_features(flow)

    file_exists = OUTPUT_FILE.exists()

    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FEATURES
        )

        if not file_exists or OUTPUT_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(features)

    print("\n========== LIVE FLOW GENERATED ==========")

    print("Source:", flow["src_ip"])
    print("Destination:", flow["dst_ip"])
    print("Protocol:", flow["protocol"])

    print(
        "Packets:",
        len(flow["fwd_packets"]) + len(flow["bwd_packets"])
    )

    print("Features extracted:", len(features))
    print("Saved to:", OUTPUT_FILE)

    print("=========================================")


# ==========================================
# 9. REMOVE COMPLETED FLOWS
# ==========================================

def expire_flows():

    current_time = time.time()

    expired_keys = []

    for key, flow in list(active_flows.items()):

        idle_time = current_time - flow["last_seen"]

        total_duration = current_time - flow["start_time"]

        if (
            idle_time >= IDLE_TIMEOUT
            or total_duration >= MAX_FLOW_DURATION
        ):

            save_flow(flow)
            expired_keys.append(key)

    for key in expired_keys:
        active_flows.pop(key, None)


# ==========================================
# 10. LIVE PACKET CAPTURE
# ==========================================

def process_packet(packet):

    info = get_packet_info(packet)

    if info is not None:
        update_flow(info)

# ==========================================
# 11. START AND STOP MONITORING
# ==========================================

stop_event = threading.Event()
sniffer = None
monitoring = False


def start_monitoring():

    global sniffer, monitoring

    if monitoring:
        print("Monitoring is already running.")
        return

    stop_event.clear()

    print("\n========================================")
    print(" AI CYBERSECURITY LIVE FLOW MONITOR")
    print("========================================")

    print("Interface:", INTERFACE)
    print("Capturing live network traffic...")

    sniffer = AsyncSniffer(
        iface=INTERFACE,
        prn=process_packet,
        store=False
    )

    try:

        sniffer.start()
        monitoring = True

        while not stop_event.is_set():

            time.sleep(0.2)
            expire_flows()

    except Exception as error:

        print("Monitoring error:", error)

    finally:

        print("Stopping packet capture...")

        if sniffer and sniffer.running:
            sniffer.stop()

        monitoring = False

        print("Saving remaining active flows...")

        with flow_lock:
            remaining_flows = list(active_flows.values())
            active_flows.clear()

        for flow in remaining_flows:

            try:
                save_flow(flow)

            except Exception as error:
                print("Could not save flow:", error)

        print("Monitoring stopped successfully!")


def stop_monitoring():

    if monitoring:
        print("Stop request received...")
        stop_event.set()

    else:
        print("Monitoring is not running.")
# ==========================================
# 12. MAIN
# ==========================================

if __name__ == "__main__":

    start_monitoring()
