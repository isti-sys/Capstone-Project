# Post-test PSNR and SSIM

The simulator records lossless source frames in its local
`frame_quality_sessions` folder. The Base Station independently records the
frames it successfully decodes in its own local `frame_quality_sessions`
folder. Stopping the video finalizes the simulator's recording; no frame
archive is transferred between computers.

Frames that were not received are not assigned synthetic quality scores; they
remain represented by the packet and frame-loss measurements. If a frame
recording is incomplete or there are no matching frames, the Base Station logs
the issue and does not fabricate PSNR/SSIM values.

After testing, manually copy the simulator's `reference_<session_id>.sqlite3`
file into the Base Station's `frame_quality_sessions` folder. Keep it alongside
the matching `received_<robot-hash>_<session_id>.sqlite3` database and the
measurement CSV named `hasil_pengujian_video_<robot-hash>_<session_id>.csv`.
Each Base Station CSV contains only:

`frame_id`, `send_time`, `receive_time`, `latency_ms`, `jitter_ms`,
`throughput_kbps`, `packet_loss_pct`, `network_packets_sent`,
`network_packets_received`, `network_packets_lost`,
`network_interval_packets_sent`, `network_interval_packets_received`,
`network_interval_packets_lost`, `network_interval_packet_loss_pct`,
`frame_loss_pct`, `frame_expected_count`, `frame_received_count`,
`frame_loss_count`, `frame_interval_expected_count`,
`frame_interval_received_count`, `frame_interval_loss_count`,
`frame_interval_loss_pct`, `send_fps`, `receive_fps`, `send_bitrate_kbps`,
`receive_bitrate_kbps`, `psnr_db`, `ssim`, `rssi_dbm`, `rsrp_dbm`, and
`rsrq_db`.

The `packet_loss_pct` and `frame_loss_pct` fields remain cumulative for
compatibility. The `network_interval_*` counters and percentage describe
packets since the preceding video-frame acknowledgment. The
`frame_interval_*` fields describe expected, received, and lost frames over
that same acknowledgment interval. To combine intervals, sum the interval
counts and calculate the percentage from the summed counts rather than taking
an unweighted mean of the percentages. Older CSV files do not contain these
new interval fields. Evaluation boxplots summarize frame loss per five-minute
point interval, using the same test offsets as the point mapping. For older
CSV files without frame counters, frame loss is reconstructed from consecutive
`frame_id` values; interval packet loss cannot be reconstructed without packet
counters.

The robot hash and session ID stay in the file name, not in CSV columns, so
the files for multiple robots/sessions remain identifiable. Run
`Performance_Evaluation.py --input <csv-path>` on the Base Station computer.
The evaluator aligns both databases by frame ID, calculates PSNR/SSIM for
matching frames, and writes an enriched `*_filled.csv` file. No scores are
calculated while the two databases remain on separate computers.
