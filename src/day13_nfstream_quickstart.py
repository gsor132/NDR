"""
День 13: Первый прогон данных через NFStreamer.
Извлекает параметры двунаправленных потоков (длины пакетов, интервалы IAT, SPLT и SNI)
из тестового дампа data/pcap/sample_encrypted_traffic.pcap и выводит сводную таблицу.
"""

from pathlib import Path
from nfstream import NFStreamer

PCAP_PATH = str(Path(__file__).resolve().parent.parent / "data" / "pcap" / "1.pcap")

def main() -> None:
    # --- Ядро из 5 строк по заданию Дня 13 ---
    streamer = NFStreamer(source=PCAP_PATH, statistical_analysis=True, splt_analysis=10)
    flows_df = streamer.to_pandas()
    key_cols = [
        "src_ip", "dst_ip", "dst_port", "requested_server_name",
        "bidirectional_packets", "src2dst_bytes", "dst2src_bytes",
        "src2dst_mean_ps", "src2dst_stddev_ps", "src2dst_mean_piat_ms", "splt_ps",
    ]
    print(flows_df[key_cols].to_string(index=False))

    # --- Дополнительно: расчёт коэффициента асимметрии PCR через Polars ---
    try:
        import polars as pl

        pl_df = pl.from_pandas(flows_df[key_cols]).with_columns(
            (
                (pl.col("src2dst_bytes") - pl.col("dst2src_bytes"))
                / (pl.col("src2dst_bytes") + pl.col("dst2src_bytes"))
            )
            .round(3)
            .alias("pcr_upload_ratio")
        )
        print("\n--- Аналитическая витрина признаков в Polars (с индексом эксфильтрации PCR) ---")
        print(pl_df.select([
            "dst_ip", "dst_port", "requested_server_name",
            "bidirectional_packets", "src2dst_mean_ps", "src2dst_stddev_ps",
            "src2dst_mean_piat_ms", "pcr_upload_ratio",
        ]))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
