# Isolated ROS 2 workspace for YOLO11 OP3 thesis inference

This workspace contains a new `yolo11_op3_vision` package and does not add or modify packages in the robot's main `src/` tree. It subscribes to a `sensor_msgs/Image`, performs OpenVINO CPU inference at 640×640, and publishes `vision_msgs/Detection2DArray` on `/vision/detections`. Each hypothesis uses `class_id` in the form `0:ball`, `1:gawang`, or `2:robot`; bounding boxes are in pixel coordinates through `bbox.center` and `bbox.size_x/size_y`.

The node parameters include `model_path`, `confidence_threshold`, `goal_confidence_threshold`, `iou_threshold`, `input_topic`, `device`, `imgsz`, and `publish_debug_image`. The goal (`gawang`, class 1) confidence threshold defaults to 0.20; other classes use the general threshold (0.25 by default). Standalone benchmarks provide `--goal-confidence`, and the ROS launch argument is `goal_confidence_threshold`. Debug publication defaults to `false`. A timed ROS benchmark can set `benchmark_seconds` and `output_dir`; it writes callback latency/FPS, CPU/RAM summaries, and raw timing/resource CSV files. `evidence_image_path` optionally saves one annotated frame for functional verification.

The detector and launch file default to `image_qos_reliability:=reliable image_qos_depth:=1`, matching the RELIABLE `usb_cam` publisher used on OP3. This profile delivered better QAT throughput in OP3 diagnostics. A RELIABLE subscriber will not connect to a BEST_EFFORT-only publisher; for that publisher, explicitly set `image_qos_reliability:=best_effort` and choose an appropriate depth.

The camera experiment runner records annotated MJPG AVI video for each run in `video/` by default. Standalone camera/visual benchmarks and soccer sessions also record annotated video; synthetic benchmarks have no camera video. The worker samples at up to 10 FPS and records a UTC timestamp per saved frame in a `.timestamps.csv` sidecar; playback duration may differ from real time. A `.video.json` sidecar records whether the video is readable and how many frames were written or dropped by the recording queue. Recording adds CPU and disk load, so measurements with and without video are distinct protocols. The camera runner and standalone benchmark scripts accept `--no-video` for explicitly separate non-recorded runs. For direct node or launch use, pass an unused `video_path` ending in `.avi` to enable recording.

The ROS experiment runner accepts `--preview` (requires `DISPLAY`), and the launch/node parameter is `show_preview:=true`. The operator script enables preview automatically when `DISPLAY` is set; use `--no-preview` to disable it. Preview displays sampled annotated frames in a separate process. It can still affect system resources, so keep its setting consistent across comparisons. Pressing `q` or Esc stops an incomplete run.

Build only this isolated workspace:

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

Use a Python runtime that has both ROS 2 Jazzy Python modules and OpenVINO installed. Choose `model_path` from the canonical `artifacts/openvino/{fp32,ptq_int8,qat_int8}/model.xml` locations after the Git LFS files are available. The node rejects unresolved LFS pointer files and requires the paired BIN.

Example functional run, with an image publisher already publishing `/image_raw`:

```bash
ros2 launch yolo11_op3_vision detector.launch.py \
  model_path:=/path/to/skripsi-yolo11-op3/artifacts/openvino/fp32/model.xml \
  input_topic:=/image_raw \
  python_prefix:=/path/to/openvino-enabled-venv/bin/python
```

Example 60-second ROS benchmark with an optional evidence frame:

```bash
ros2 launch yolo11_op3_vision detector.launch.py \
  model_path:=/path/to/skripsi-yolo11-op3/artifacts/openvino/fp32/model.xml \
  input_topic:=/image_raw benchmark_seconds:=60 \
  python_prefix:=/path/to/openvino-enabled-venv/bin/python \
  output_dir:=/path/to/skripsi-yolo11-op3/experiments/hardware_op3 \
  result_stem:=ros2_benchmark_fp32_openvino \
  evidence_image_path:=/path/to/skripsi-yolo11-op3/experiments/hardware_op3/evidence/live_detection_ros2_fp32.png
```

## Final measurement runner

From the repository root:

```bash
bash scripts/run_op3_qat_measurements.sh --condition diam --operator-confirmed --runs 3 --seconds 60 --camera-device /dev/video0 --output experiments/hardware_op3/new_qat_run
python3 scripts/deployment/build_op3_thesis_tables.py --root experiments/hardware_op3/new_qat_run
```

For later walking measurements replace `diam` with `berjalan` only after the operator starts walking and confirms the actual condition. The runner sends no motion commands. Camera device must be audited first; protocol is frozen across conditions and existing raw data is never overwritten. The runner defaults to RELIABLE/depth 1 for its own `usb_cam` publisher. To reproduce the historical protocol, explicitly pass `--image-qos-reliability best_effort --image-qos-depth 5` and use a separate output directory; do not mix results from different QoS profiles. If `--output` is omitted, the legacy default directory is used and an existing incompatible protocol will be rejected.

New parameters: `warmup_camera_frames` (30), `experiment_condition`, `run_id`, `final_experiment`, `publish_benchmark` (false), `benchmark_topic`, and `thermal_limit_c` (90). Model warmup is separate from camera warmup. Primary latency stops after postprocess, before ROS publishing. CSV records stream to disk while measuring; summaries use sample SD (ddof=1). System CPU/RAM are the primary resource metrics; process CPU/RSS are also retained. MB means bytes/1,000,000. Debug and evidence rendering are OFF for official runs.
