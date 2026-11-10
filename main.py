import argparse
import glob
import os
import time
import queue
import cv2
import multiprocessing as mp

from driver_monitor import run_driver_monitor
from road_monitor import run_road_monitor
from dashboard import render_dashboard


def parse_args():
    parser = argparse.ArgumentParser(description="TAPS: Traffic Accident Prevention System (Dual-Camera ADAS)")
    parser.add_argument(
        "--road-video",
        type=str,
        default="road_camera_videos/test_video_2.mp4",
        help="Path or camera index for the forward road perception stream"
    )
    parser.add_argument(
        "--driver-cam",
        type=str,
        default="0",
        help="Webcam device index (e.g. 0) or video file path for the in-cabin driver monitor"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    driver_source = int(args.driver_cam) if args.driver_cam.isdigit() else args.driver_cam
    road_video_path = int(args.road_video) if args.road_video.isdigit() else args.road_video

    # Discover available test videos in road_camera_videos/ for live [N] cycling
    available_videos = sorted(
        p.replace("\\", "/") for p in glob.glob("road_camera_videos/*.mp4")
    )
    if isinstance(road_video_path, str) and road_video_path.replace("\\", "/") not in available_videos and os.path.exists(road_video_path):
        available_videos.append(road_video_path.replace("\\", "/"))

    # Use multiprocessing Queues to pass frames between separate processes
    driver_queue = mp.Queue(maxsize=1)
    road_queue = mp.Queue(maxsize=1)

    # Use a Manager dictionary so state and telemetry are shared across memory spaces
    manager = mp.Manager()
    shared_state = manager.dict()
    shared_state["running"] = True
    shared_state["draw_mode"] = 0
    shared_state["recalibrate"] = False
    shared_state["road_video_source"] = road_video_path
    shared_state["driver_telemetry"] = {}
    shared_state["road_telemetry"] = {}

    # Spawn independent Python worker processes (bypassing the GIL)
    p1 = mp.Process(target=run_driver_monitor, args=(driver_queue, shared_state, driver_source), daemon=True)
    p2 = mp.Process(target=run_road_monitor, args=(road_queue, shared_state, road_video_path), daemon=True)

    p1.start()
    p2.start()

    # Unified Master ADAS Window
    WINDOW_NAME = "TAPS - ADAS Unified Safety Dashboard"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1600, 900)

    print("=" * 72)
    print("  TAPS: Traffic Accident Prevention System (Dual-Camera ADAS Fusion)")
    print("=" * 72)
    print("  Controls:")
    print("    [Q] Quit Application")
    print("    [V] Toggle Layout (Split 62/38 -> Split 50/50 -> PiP Inset)")
    print("    [N] Cycle Forward Road Test Video")
    print("    [C] Recalibrate Driver Neutral Baseline")
    print("    [P] Cycle Facial Mesh Rendering Mode")
    print("    [M] Toggle Audio Alerts (Mute / Unmute)")
    print("=" * 72)

    last_driver_frame = None
    last_road_frame = None
    view_mode = 0
    audio_enabled = True

    prev_loop_time = time.perf_counter()
    ui_fps = 0.0
    target_ui_interval = 1.0 / 60.0  # Cap UI compositor loop to 60 FPS to avoid excessive IPC polling

    # Main UI Dashboard Compositor Loop
    while True:
        loop_start = time.perf_counter()
        dt = max(1e-3, loop_start - prev_loop_time)
        prev_loop_time = loop_start
        ui_fps = 0.9 * ui_fps + 0.1 * (1.0 / dt) if ui_fps > 0 else (1.0 / dt)

        # Drain queues to always fetch the freshest frame (minimal latency)
        try:
            while True:
                last_driver_frame = driver_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            while True:
                last_road_frame = road_queue.get_nowait()
        except queue.Empty:
            pass

        # Safely read shared telemetry dictionaries
        driver_tel = shared_state.get("driver_telemetry", {})
        road_tel = shared_state.get("road_telemetry", {})

        # Render unified combined dashboard
        dashboard_canvas = render_dashboard(
            road_frame=last_road_frame,
            driver_frame=last_driver_frame,
            driver_tel=driver_tel,
            road_tel=road_tel,
            view_mode=view_mode,
            audio_enabled=audio_enabled,
            ui_fps=ui_fps,
            canvas_w=1600,
            canvas_h=900
        )

        cv2.imshow(WINDOW_NAME, dashboard_canvas)

        # Handle keyboard interactions
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Shutting down TAPS ADAS...")
            shared_state["running"] = False
            break
        elif key == ord('v'):
            view_mode = (view_mode + 1) % 3
            mode_names = ["Split Screen 62/38", "Split Screen Balanced 50/50", "Picture-in-Picture"]
            print(f"Switched layout to: {mode_names[view_mode]}")
        elif key == ord('n'):
            if len(available_videos) > 1:
                curr = str(shared_state.get("road_video_source", "")).replace("\\", "/")
                idx = (available_videos.index(curr) + 1) % len(available_videos) if curr in available_videos else 0
                next_vid = available_videos[idx]
                shared_state["road_video_source"] = next_vid
                print(f"Switched road video stream to: {next_vid}")
        elif key == ord('p'):
            shared_state["draw_mode"] = (shared_state.get("draw_mode", 0) + 1) % 3
            print(f"Landmark draw mode: {shared_state['draw_mode']}")
        elif key == ord('c'):
            print("Recalibrating driver baseline (look forward)...")
            shared_state["recalibrate"] = True
        elif key == ord('m'):
            audio_enabled = not audio_enabled
            state_str = "ENABLED" if audio_enabled else "MUTED"
            print(f"Audio alerts: {state_str}")

        # Pace UI compositor loop to 60 FPS
        elapsed = time.perf_counter() - loop_start
        sleep_time = target_ui_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    # Drain any remaining items from queues so child QueueFeederThreads do not block on join()
    for q in (driver_queue, road_queue):
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    # Graceful shutdown
    p1.join(timeout=2)
    p2.join(timeout=2)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # Required for Windows multiprocessing
    mp.freeze_support()
    main()
