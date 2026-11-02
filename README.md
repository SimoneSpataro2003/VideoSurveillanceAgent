# A Neuro-Symbolic Agent for Video Anomaly Detection

**Alessia Donata Camarda · Simona Perri · Simone Spataro**

A local, explainable AI system for real-time video anomaly detection. Combines YOLO-World (open-vocabulary object and dynamic door detection) and YOLO-Pose (posture analysis) with a DP-SR logical solver (ASP) and visual explainability (SHAP) to detect intrusions with zero manual setup and no external API reliance.

### Run the agent
```bash
uv run python -m agent --scenario docs/examples/thief --video-path docs/examples/thief/Burglary1.mp4 --yolo-model models/yolov8s-worldv2.pt
```
