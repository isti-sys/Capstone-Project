from visualisasi_peta_performa import (
    classify_latency,
    classify_psnr,
    classify_rsrp,
)


def test_rsrp_categories_match_map_legend_boundaries():
    assert classify_rsrp(-79.9)[0] == "Sangat Baik"
    assert classify_rsrp(-80)[0] == "Sangat Baik"
    assert classify_rsrp(-80.1)[0] == "Baik"
    assert classify_rsrp(-90)[0] == "Baik"
    assert classify_rsrp(-90.1)[0] == "Sedang"
    assert classify_rsrp(-100)[0] == "Sedang"
    assert classify_rsrp(-100.1)[0] == "Buruk"
    assert classify_rsrp(float("nan"))[0] == "Tidak ada data"


def test_latency_and_psnr_categories_match_map_legend_boundaries():
    assert classify_latency(149.9)[0] == "Sangat Baik"
    assert classify_latency(150)[0] == "Baik"
    assert classify_latency(300)[0] == "Baik"
    assert classify_latency(300.1)[0] == "Sedang"
    assert classify_latency(450)[0] == "Sedang"
    assert classify_latency(450.1)[0] == "Buruk"

    assert classify_psnr(37.1)[0] == "Sangat Baik"
    assert classify_psnr(37)[0] == "Baik"
    assert classify_psnr(31)[0] == "Baik"
    assert classify_psnr(30.9)[0] == "Sedang"
    assert classify_psnr(25)[0] == "Sedang"
    assert classify_psnr(24.9)[0] == "Buruk"
