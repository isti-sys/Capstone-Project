from Performance_Evaluation import group_metrics


def test_metrics_are_partitioned_into_requested_groups():
    metrics = [
        "latency_ms",
        "jitter_ms",
        "throughput_kbps",
        "packet_loss_pct",
        "ssim",
        "psnr_db",
        "rsrp_dbm",
        "rsrq_db",
        "rssi_dbm",
        "send_fps",
    ]

    groups = group_metrics(metrics)

    assert groups == [
        (
            "01_qos_network.png",
            "Latency, Jitter, Throughput, and Packet Loss",
            ["latency_ms", "jitter_ms", "throughput_kbps", "packet_loss_pct"],
        ),
        (
            "02_video_quality.png",
            "SSIM and PSNR",
            ["ssim", "psnr_db"],
        ),
        (
            "03_cellular_signal.png",
            "RSRP, RSRQ, and RSSI",
            ["rsrp_dbm", "rsrq_db", "rssi_dbm"],
        ),
        ("04_other_parameters.png", "Other Parameters", ["send_fps"]),
    ]
