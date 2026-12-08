FPS_WINDOW_SECONDS = 1.0


def calculate_rolling_fps(frame_timestamps, now, stale_after=FPS_WINDOW_SECONDS):
    if not frame_timestamps or now - frame_timestamps[-1] > stale_after:
        return 0.0
    if len(frame_timestamps) < 2:
        return 0.0
    elapsed = frame_timestamps[-1] - frame_timestamps[0]
    return (len(frame_timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def append_frame_timestamp(frame_timestamps, timestamp):
    frame_timestamps.append(timestamp)
    while frame_timestamps and timestamp - frame_timestamps[0] > FPS_WINDOW_SECONDS:
        frame_timestamps.popleft()
