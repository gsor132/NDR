"""
Универсальный CLI-детектор угроз для оценки файлов (.pcap, .pcapng, .csv)
с помощью обученных моделей LightGBM из папки models/.

Примеры запуска:
  python src/detect_file.py data/pcap/sample_encrypted_traffic.pcap
  python src/detect_file.py data/pcap/sample_encrypted_traffic.pcap --model strict
  python src/detect_file.py path/to/wireshark_capture.pcapng --threshold 0.5 --out results.csv
  python src/detect_file.py data/raw/mendeley/session_based_dataset.csv --limit 500
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections import defaultdict
from pathlib import Path

import dpkt
import joblib
import numpy as np
import polars as pl

# Импортируем наш парсер JA4/SNI из соседнего модуля
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ja4_extractor_dpkt import parse_client_hello_fingerprints

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "timing": (
        REPO_ROOT / "models" / "lgbm_timing_only.pkl",
        REPO_ROOT / "models" / "lgbm_timing_only_features.json",
    ),
    "strict": (
        REPO_ROOT / "models" / "lgbm_strict.pkl",
        REPO_ROOT / "models" / "lgbm_strict_features.json",
    ),
}


def _safe_stats(values: list[float]) -> tuple[float, float, float, float, float, float]:
    """Возвращает (mean, median, max, min, std, var) или нули для пустого списка."""
    if not values:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.median(arr)),
        float(np.max(arr)),
        float(np.min(arr)),
        float(np.std(arr)),
        float(np.var(arr)),
    )


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den not in (0.0, 0) else 0.0


def _iats(timestamps: list[float]) -> list[float]:
    if len(timestamps) < 2:
        return []
    return [max(0.0, timestamps[i] - timestamps[i - 1]) for i in range(1, len(timestamps))]


def _open_pcap_reader(path: Path):
    """Автоматически открывает как классический .pcap, так и современный .pcapng."""
    f = path.open("rb")
    magic = f.read(4)
    f.seek(0)
    if magic == b"\x0a\x0d\x0d\x0a":
        return f, dpkt.pcapng.Reader(f)
    return f, dpkt.pcap.Reader(f)


def extract_sessions_from_pcap(pcap_path: Path) -> tuple[list[dict], list[dict]]:
    """
    Читает .pcap / .pcapng, группирует TCP-пакеты в двунаправленные потоки
    и вычисляет полный набор признаков (совместимый с lgbm_strict и lgbm_timing_only)
    вместе с метаданными потока (IP, порты, SNI, JA4, PCR).
    """
    raw_flows: dict[tuple, list[dict]] = defaultdict(list)
    flow_direction_map: dict[frozenset, tuple[str, int, str, int]] = {}

    f, reader = _open_pcap_reader(pcap_path)
    try:
        for ts, buf in reader:
            try:
                eth = dpkt.ethernet.Ethernet(buf)
                ip = eth.data
                if not isinstance(ip, dpkt.ip.IP):
                    continue
                tcp = ip.data
                if not isinstance(tcp, dpkt.tcp.TCP):
                    continue
            except Exception:
                continue

            src_ip = socket.inet_ntoa(ip.src)
            dst_ip = socket.inet_ntoa(ip.dst)
            sport = int(tcp.sport)
            dport = int(tcp.dport)

            endpoints = frozenset(((src_ip, sport), (dst_ip, dport)))
            if endpoints not in flow_direction_map:
                # Инициатором (forward) считаем отправителя первого пакета (обычно SYN)
                flow_direction_map[endpoints] = (src_ip, sport, dst_ip, dport)

            c_ip, c_port, s_ip, s_port = flow_direction_map[endpoints]
            is_forward = (src_ip == c_ip and sport == c_port)

            ip_len = int(ip.len) if getattr(ip, "len", 0) else len(bytes(ip))
            tcp_payload = bytes(tcp.data) if tcp.data else b""
            tcp_hdr_len = int(tcp.off) * 4
            tcp_seg_len = tcp_hdr_len + len(tcp_payload)

            raw_flows[(c_ip, c_port, s_ip, s_port)].append({
                "ts": float(ts),
                "fwd": is_forward,
                "ip_len": float(ip_len),
                "tcp_seg_len": float(tcp_seg_len),
                "payload_len": float(len(tcp_payload)),
                "payload": tcp_payload,
            })
    finally:
        f.close()

    meta_rows: list[dict] = []
    feature_rows: list[dict] = []

    for (c_ip, c_port, s_ip, s_port), pkts in raw_flows.items():
        pkts.sort(key=lambda p: p["ts"])

        # Извлекаем TLS Client Hello (SNI, ALPN, JA4)
        sni = "-"
        ja4 = "-"
        alpn = "-"
        for p in pkts:
            if p["fwd"] and p["payload"]:
                fp = parse_client_hello_fingerprints(p["payload"])
                if fp:
                    sni = fp["sni"]
                    ja4 = fp["ja4"]
                    alpn = fp["alpn"]
                    break

        # Определяем зашифрованную фазу (_enc): TLS Application Data (0x17)
        # Если явных записей 0x17 нет, берём пакеты с полезной нагрузкой после хендшейка
        enc_pkts = [p for p in pkts if p["payload"] and p["payload"][0] == 0x17]
        if not enc_pkts:
            enc_pkts = [p for p in pkts if p["payload_len"] > 0]

        fwd_pkts = [p for p in pkts if p["fwd"]]
        bwd_pkts = [p for p in pkts if not p["fwd"]]
        enc_fwd = [p for p in enc_pkts if p["fwd"]]
        enc_bwd = [p for p in enc_pkts if not p["fwd"]]

        all_ts = [p["ts"] for p in pkts]
        fwd_ts = [p["ts"] for p in fwd_pkts]
        bwd_ts = [p["ts"] for p in bwd_pkts]
        enc_ts = [p["ts"] for p in enc_pkts]
        enc_fwd_ts = [p["ts"] for p in enc_fwd]
        enc_bwd_ts = [p["ts"] for p in enc_bwd]

        ip_lens = [p["ip_len"] for p in pkts]
        tcp_seg_lens = [p["tcp_seg_len"] for p in pkts]
        payload_lens = [p["payload_len"] for p in pkts]
        fwd_lens = [p["ip_len"] for p in fwd_pkts]
        bwd_lens = [p["ip_len"] for p in bwd_pkts]

        enc_ip_lens = [p["ip_len"] for p in enc_pkts]
        enc_fwd_lens = [p["ip_len"] for p in enc_fwd]
        enc_bwd_lens = [p["ip_len"] for p in enc_bwd]

        # Статистики (mean, median, max, min, std, var)
        ip_m, ip_med, ip_max, ip_min, ip_std, ip_var = _safe_stats(ip_lens)
        pl_m, pl_med, pl_max, pl_min, pl_std, pl_var = _safe_stats(payload_lens)
        seg_m, seg_med, seg_max, seg_min, seg_std, seg_var = _safe_stats(tcp_seg_lens)
        td_m, td_med, td_max, td_min, td_std, td_var = _safe_stats(_iats(all_ts))

        fl_m, fl_med, fl_max, fl_min, fl_std, fl_var = _safe_stats(fwd_lens)
        bl_m, bl_med, bl_max, bl_min, bl_std, bl_var = _safe_stats(bwd_lens)
        fi_m, fi_med, fi_max, fi_min, fi_std, fi_var = _safe_stats(_iats(fwd_ts))
        bi_m, bi_med, bi_max, bi_min, bi_std, bi_var = _safe_stats(_iats(bwd_ts))

        efl_m, efl_med, efl_max, efl_min, efl_std, efl_var = _safe_stats(enc_fwd_lens)
        ebl_m, ebl_med, ebl_max, ebl_min, ebl_std, ebl_var = _safe_stats(enc_bwd_lens)
        efi_m, efi_med, efi_max, efi_min, efi_std, efi_var = _safe_stats(_iats(enc_fwd_ts))
        ebi_m, ebi_med, ebi_max, ebi_min, ebi_std, ebi_var = _safe_stats(_iats(enc_bwd_ts))
        eip_m, eip_med, eip_max, eip_min, eip_std, eip_var = _safe_stats(enc_ip_lens)

        flow_dur = (all_ts[-1] - all_ts[0]) if len(all_ts) >= 2 else 0.0
        fwd_dur = (fwd_ts[-1] - fwd_ts[0]) if len(fwd_ts) >= 2 else 0.0
        bwd_dur = (bwd_ts[-1] - bwd_ts[0]) if len(bwd_ts) >= 2 else 0.0
        enc_dur = (enc_ts[-1] - enc_ts[0]) if len(enc_ts) >= 2 else 0.0
        enc_fwd_dur = (enc_fwd_ts[-1] - enc_fwd_ts[0]) if len(enc_fwd_ts) >= 2 else 0.0
        enc_bwd_dur = (enc_bwd_ts[-1] - enc_bwd_ts[0]) if len(enc_bwd_ts) >= 2 else 0.0

        tot_ip = float(sum(ip_lens))
        tot_ip_enc = float(sum(enc_ip_lens))
        tot_fwd_pl = float(sum(p["payload_len"] for p in fwd_pkts))
        tot_bwd_pl = float(sum(p["payload_len"] for p in bwd_pkts))
        tot_fwd_seg = float(sum(p["tcp_seg_len"] for p in fwd_pkts))
        tot_bwd_seg = float(sum(p["tcp_seg_len"] for p in bwd_pkts))
        bytes_client = float(sum(fwd_lens))
        bytes_server = float(sum(bwd_lens))

        tot_fwd_pl_enc = float(sum(p["payload_len"] for p in enc_fwd))
        tot_bwd_pl_enc = float(sum(p["payload_len"] for p in enc_bwd))
        tot_fwd_seg_enc = float(sum(p["tcp_seg_len"] for p in enc_fwd))
        tot_bwd_seg_enc = float(sum(p["tcp_seg_len"] for p in enc_bwd))
        tot_pl = tot_fwd_pl + tot_bwd_pl
        tot_pl_enc = tot_fwd_pl_enc + tot_bwd_pl_enc

        ip_ratio = _safe_ratio(bytes_server, bytes_client)
        ip_ratio_enc = _safe_ratio(float(sum(enc_bwd_lens)), float(sum(enc_fwd_lens)))
        payload_changes = float(
            sum(1 for i in range(1, len(payload_lens)) if payload_lens[i] != payload_lens[i - 1])
        )

        feat = {
            "Total_length_of_IP_packet_per_session": tot_ip,
            "The_times_of_change_of_payload_per_session": payload_changes,
            "Total_length_of_forward_payload": tot_fwd_pl,
            "Total_length_of_backward_payload": tot_bwd_pl,
            "Total_length_of_forward_TCP_segment(packet)": tot_fwd_seg,
            "Total_length_of_backward_TCP_segment(packet)": tot_bwd_seg,
            "flow duration": flow_dur,
            "No_of_forward_packets": float(len(fwd_pkts)),
            "No_of_backward_packets": float(len(bwd_pkts)),
            "Bytes_From_Clients(IPpacket)": bytes_client,
            "Bytes_From_Servers(IPpacket)": bytes_server,
            "mean_Length_of_IP_packets": ip_m,
            "median_Length_of_IP_packets": ip_med,
            "max_Length_of_IP_packets": ip_max,
            "min_Length_of_IP_packets": ip_min,
            "std_Length_of_IP_packets": ip_std,
            "var_Length_of_IP_packets": ip_var,
            "mean_Length_of_TCP_payload": pl_m,
            "median_Length_of_TCP_payload": pl_med,
            "max_Length_of_TCP_payload": pl_max,
            "min_Length_of_TCP_payload": pl_min,
            "std_Length_of_TCP_payload": pl_std,
            "var_Length_of_TCP_payload": pl_var,
            "mean_Length_of_TCP_segment(packet)": seg_m,
            "median_Length_of_TCP_segment(packet)": seg_med,
            "max_Length_of_TCP_segment(packet)": seg_max,
            "min_Length_of_TCP_segment(packet)": seg_min,
            "std_Length_of_TCP_segment(packet)": seg_std,
            "var_Length_of_TCP_segment(packet)": seg_var,
            "mean_Time_difference_between_packets_per_session": td_m,
            "median_Time_difference_between_packets_per_session": td_med,
            "max_Time_difference_between_packets_per_session": td_max,
            "min_Time_difference_between_packets_per_session": td_min,
            "std_Time_difference_between_packets_per_session": td_std,
            "var_Time_difference_between_packets_per_session": td_var,
            "std_forward_packet_length": fl_std,
            "mean_forward_packet_length": fl_m,
            "max_forward_packet_length": fl_max,
            "min_forward_packet_length": fl_min,
            "var_forward_packet_length": fl_var,
            "median_forward_packet_length": fl_med,
            "std_backward_packet_length": bl_std,
            "mean_backward_packet_length": bl_m,
            "max_backward_packet_length": bl_max,
            "min_backward_packet_length": bl_min,
            "var_backward_packet_length": bl_var,
            "median_backward_packet_length": bl_med,
            "flow_duration_of_forward_traffic": fwd_dur,
            "flow_duration_of_backward_traffic": bwd_dur,
            "mean_Interval_of_arrival_time_of_forward_traffic": fi_m,
            "median_Interval_of_arrival_time_of_forward_traffic": fi_med,
            "max_Interval_of_arrival_time_of_forward_traffic": fi_max,
            "min_Interval_of_arrival_time_of_forward_traffic": fi_min,
            "std_Interval_of_arrival_time_of_forward_traffic": fi_std,
            "var_Interval_of_arrival_time_of_forward_traffic": fi_var,
            "mean_Interval_of_arrival_time_of_backward_traffic": bi_m,
            "median_Interval_of_arrival_time_of_backward_traffic": bi_med,
            "max_Interval_of_arrival_time_of_backward_traffic": bi_max,
            "min_Interval_of_arrival_time_of_backward_traffic": bi_min,
            "std_Interval_of_arrival_time_of_backward_traffic": bi_std,
            "var_Interval_of_arrival_time_of_backward_traffic": bi_var,
            "std_forward_packet_length_enc": efl_std,
            "mean_forward_packet_length_enc": efl_m,
            "max_forward_packet_length_enc": efl_max,
            "min_forward_packet_length_enc": efl_min,
            "var_forward_packet_length_enc": efl_var,
            "median_forward_packet_length_enc": efl_med,
            "std_backward_packet_length_enc": ebl_std,
            "mean_backward_packet_length_enc": ebl_m,
            "max_backward_packet_length_enc": ebl_max,
            "min_backward_packet_length_enc": ebl_min,
            "var_backward_packet_length_enc": ebl_var,
            "median_backward_packet_length_enc": ebl_med,
            "flow_duration_enc": enc_dur,
            "flow_duration_of_forward_traffic_enc": enc_fwd_dur,
            "flow_duration_of_backward_traffic_enc": enc_bwd_dur,
            "mean_Interval_of_arrival_time_of_forward_traffic_enc": efi_m,
            "median_Interval_of_arrival_time_of_forward_traffic_enc": efi_med,
            "max_Interval_of_arrival_time_of_forward_traffic_enc": efi_max,
            "min_Interval_of_arrival_time_of_forward_traffic_enc": efi_min,
            "std_Interval_of_arrival_time_of_forward_traffic_enc": efi_std,
            "var_Interval_of_arrival_time_of_forward_traffic_enc": efi_var,
            "mean_Interval_of_arrival_time_of_backward_traffic_enc": ebi_m,
            "median_Interval_of_arrival_time_of_backward_traffic_enc": ebi_med,
            "max_Interval_of_arrival_time_of_backward_traffic_enc": ebi_max,
            "min_Interval_of_arrival_time_of_backward_traffic_enc": ebi_min,
            "std_Interval_of_arrival_time_of_backward_traffic_enc": ebi_std,
            "var_Interval_of_arrival_time_of_backward_traffic_enc": ebi_var,
            "Total_length_of_IP_packet_enc": tot_ip_enc,
            "max_length_of_IP_packet_enc": eip_max,
            "min_length_of_IP_packet_enc": eip_min,
            "var_length_of_IP_packet_enc": eip_var,
            "std_length_of_IP_packet_enc": eip_std,
            "meidan_length_of_IP_packet_enc": eip_med,
            "Total_length_of_forward_payload_enc": tot_fwd_pl_enc,
            "Total_length_of_backward_payload_enc": tot_bwd_pl_enc,
            "No_of_enc_forward_packets": float(len(enc_fwd)),
            "No_of_enc_backward_packets": float(len(enc_bwd)),
            "Total_length_of_forward_TCP_segment_enc": tot_fwd_seg_enc,
            "Total_length_of_backward_TCP_segment_enc": tot_bwd_seg_enc,
            "total_payload_per_session": tot_pl,
            "IPratio": ip_ratio,
            "Goodput": _safe_ratio(tot_pl, flow_dur),
            "total_payload_per_session_enc": tot_pl_enc,
            "IPratio_enc": ip_ratio_enc,
            "std_forward_packet_length_ratio": _safe_ratio(efl_std, fl_std),
            "mean_forward_packet_length_ratio": _safe_ratio(efl_m, fl_m),
            "max_forward_packet_length_ratio": _safe_ratio(efl_max, fl_max),
            "min_forward_packet_length_ratio": _safe_ratio(efl_min, fl_min),
            "var_forward_packet_length_ratio": _safe_ratio(efl_var, fl_var),
            "median_forward_packet_length_ratio": _safe_ratio(efl_med, fl_med),
            "std_backward_packet_length_ratio": _safe_ratio(ebl_std, bl_std),
            "mean_backward_packet_length_ratio": _safe_ratio(ebl_m, bl_m),
            "max_backward_packet_length_ratio": _safe_ratio(ebl_max, bl_max),
            "min_backward_packet_length_ratio": _safe_ratio(ebl_min, bl_min),
            "var_backward_packet_length_ratio": _safe_ratio(ebl_var, bl_var),
            "median_backward_packet_length_ratio": _safe_ratio(ebl_med, bl_med),
            "flow_duration_ratio": _safe_ratio(enc_dur, flow_dur),
            "flow_duration_of_forward_traffic_ratio": _safe_ratio(enc_fwd_dur, fwd_dur),
            "flow_duration_of_backward_traffic_ratio": _safe_ratio(enc_bwd_dur, bwd_dur),
            "mean_Interval_of_arrival_time_of_forward_traffic_ratio": _safe_ratio(efi_m, fi_m),
            "median_Interval_of_arrival_time_of_forward_traffic_ratio": _safe_ratio(efi_med, fi_med),
            "max_Interval_of_arrival_time_of_forward_traffic_ratio": _safe_ratio(efi_max, fi_max),
            "min_Interval_of_arrival_time_of_forward_traffic_ratio": _safe_ratio(efi_min, fi_min),
            "std_Interval_of_arrival_time_of_forward_traffic_ratio": _safe_ratio(efi_std, fi_std),
            "var_Interval_of_arrival_time_of_forward_traffic_ratio": _safe_ratio(efi_var, fi_var),
            "mean_Interval_of_arrival_time_of_backward_traffic_ratio": _safe_ratio(ebi_m, bi_m),
            "median_Interval_of_arrival_time_of_backward_traffic_ratio": _safe_ratio(ebi_med, bi_med),
            "max_Interval_of_arrival_time_of_backward_traffic_ratio": _safe_ratio(ebi_max, bi_max),
            "min_Interval_of_arrival_time_of_backward_traffic_ratio": _safe_ratio(ebi_min, bi_min),
            "std_Interval_of_arrival_time_of_backward_traffic_ratio": _safe_ratio(ebi_std, bi_std),
            "var_Interval_of_arrival_time_of_backward_traffic_ratio": _safe_ratio(ebi_var, bi_var),
            "Total_length_of_IP_packet_ratio": _safe_ratio(tot_ip_enc, tot_ip),
            "max_length_of_IP_packet_ratio": _safe_ratio(eip_max, ip_max),
            "min_length_of_IP_packet_ratio": _safe_ratio(eip_min, ip_min),
            "var_length_of_IP_packet_ratio": _safe_ratio(eip_var, ip_var),
            "std_length_of_IP_packet_ratio": _safe_ratio(eip_std, ip_std),
            "meidan_length_of_IP_packet_ratio": _safe_ratio(eip_med, ip_med),
            "Total_length_of_forward_payload_ratio": _safe_ratio(tot_fwd_pl_enc, tot_fwd_pl),
            "Total_length_of_backward_payload_ratio": _safe_ratio(tot_bwd_pl_enc, tot_bwd_pl),
            "enc_ratio_of_forward_packets": _safe_ratio(float(len(enc_fwd)), float(len(fwd_pkts))),
            "enc_ratio_of_backward_packets": _safe_ratio(float(len(enc_bwd)), float(len(bwd_pkts))),
            "Total_length_of_forward_TCP_segment_ratio": _safe_ratio(tot_fwd_seg_enc, tot_fwd_seg),
            "Total_length_of_backward_TCP_segment_ratio": _safe_ratio(tot_bwd_seg_enc, tot_bwd_seg),
            "total_payload_per_session_ratio": _safe_ratio(tot_pl_enc, tot_pl),
            "IPratio_ratio": _safe_ratio(ip_ratio_enc, ip_ratio),
        }

        pcr = _safe_ratio(bytes_client - bytes_server, bytes_client + bytes_server)
        # Дополнительные объяснимые эвристические флаги NDR рядом с прогнозом ML
        flags: list[str] = []
        if ja4 != "-" and len(ja4) >= 4 and ja4[3] == "i":
            flags.append("NO_SNI_IP")
        if ja4 != "-" and len(ja4) >= 10 and ja4[8:10] == "00":
            flags.append("NO_ALPN")
        if pcr > 0.70 and bytes_client > 4096:
            flags.append("HIGH_EXFIL_PCR")
        if fi_m > 1.0 and len(fwd_pkts) >= 6:
            flags.append("BEACON_IAT")

        meta_rows.append({
            "flow": f"{c_ip}:{c_port} -> {s_ip}:{s_port}",
            "sni": sni,
            "ja4": ja4,
            "pkts": len(pkts),
            "dur_s": round(flow_dur, 2),
            "pcr": round(pcr, 3),
            "ndr_flags": ",".join(flags) if flags else "-",
        })
        feature_rows.append(feat)

    return meta_rows, feature_rows


def evaluate_pcap(
    pcap_path: Path,
    model,
    feature_names: list[str],
    threshold: float,
    out_path: Path | None,
) -> None:
    meta_rows, feature_rows = extract_sessions_from_pcap(pcap_path)
    if not feature_rows:
        print(f"[!] В файле {pcap_path} не найдено TCP-потоков для оценки.")
        return

    X = np.array(
        [[row.get(col, np.nan) for col in feature_names] for row in feature_rows],
        dtype=np.float32,
    )
    X[~np.isfinite(X)] = np.nan

    probs = model.predict_proba(X)[:, 1]
    report_rows = []
    n_ml_threats = 0
    n_ndr_suspicious = 0
    for meta, prob in zip(meta_rows, probs):
        if prob >= threshold:
            verdict = "THREAT (ML)"
            n_ml_threats += 1
        elif meta["ndr_flags"] != "-":
            verdict = "SUSPICIOUS (NDR)"
            n_ndr_suspicious += 1
        else:
            verdict = "BENIGN"
        report_rows.append({
            **meta,
            "threat_prob": round(float(prob), 4),
            "verdict": verdict,
        })

    result_df = pl.DataFrame(report_rows).sort("threat_prob", descending=True)
    with pl.Config(tbl_cols=-1, tbl_width_chars=180, fmt_str_lengths=45):
        print(result_df)

    print(
        f"\nИтог по файлу {pcap_path.name}: потоков={len(probs)} | "
        f"THREAT (ML>={threshold:.2f})={n_ml_threats} | "
        f"SUSPICIOUS (NDR)={n_ndr_suspicious} | "
        f"BENIGN={len(probs) - n_ml_threats - n_ndr_suspicious}"
    )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.write_csv(out_path)
        print(f"[OK] Отчёт сохранён в: {out_path}")


def evaluate_csv(
    csv_path: Path,
    model,
    feature_names: list[str],
    threshold: float,
    limit: int | None,
    out_path: Path | None,
) -> None:
    df = pl.read_csv(csv_path, n_rows=limit, ignore_errors=True)
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        print(f"[Ошибка] В CSV отсутствуют {len(missing)} обязательных колонок (пример: {missing[:5]}).")
        raise SystemExit(1)

    X = df.select(feature_names).to_numpy().astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    print(
        f"Оценка CSV {csv_path.name}: строк={len(probs):,} | "
        f"THREAT (>={threshold:.2f})={int(preds.sum()):,} ({preds.mean() * 100:.2f}%) | "
        f"BENIGN={int((preds == 0).sum()):,}"
    )

    if "label" in df.columns:
        y_true = df["label"].to_numpy()
        acc = float((preds == y_true).mean())
        print(f"Обнаружена колонка label -> Accuracy на файле (порог {threshold:.2f}): {acc:.4f}")

    if out_path is not None:
        out_df = pl.DataFrame({
            "row_id": np.arange(len(probs)),
            "threat_prob": np.round(probs, 5),
            "verdict": np.where(preds == 1, "THREAT", "BENIGN"),
        })
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.write_csv(out_path)
        print(f"[OK] Отчёт сохранён в: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оценка сетевых файлов (.pcap, .pcapng, .csv) обученной моделью NDR LightGBM."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Путь к файлу (.pcap, .pcapng или .csv) для анализа.",
    )
    parser.add_argument(
        "--model",
        choices=("timing", "strict"),
        default="timing",
        help="Выбор модели: timing (87 фичей, устойчива к padding — по умолчанию) или strict (146 фичей).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Порог вероятности для метки THREAT (по умолчанию 0.5; для строгого SOC можно указать 0.9).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничить число строк при оценке больших CSV-файлов.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Опциональный путь для сохранения таблицы результатов в CSV.",
    )
    args = parser.parse_args()

    if not args.input_file.exists():
        print(f"[Ошибка] Файл не найден: {args.input_file}")
        raise SystemExit(1)

    model_path, features_path = MODELS[args.model]
    model = joblib.load(model_path)
    feature_names = json.loads(features_path.read_text(encoding="utf-8"))
    print(f"Модель: {model_path.name} ({len(feature_names)} признаков) | Порог: {args.threshold:.2f}\n")

    suffix = args.input_file.suffix.lower()
    if suffix in (".pcap", ".pcapng"):
        evaluate_pcap(args.input_file, model, feature_names, args.threshold, args.out)
    elif suffix == ".csv":
        evaluate_csv(args.input_file, model, feature_names, args.threshold, args.limit, args.out)
    else:
        print(f"[Ошибка] Неподдерживаемый формат файла: {suffix}. Поддерживаются .pcap, .pcapng, .csv")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
