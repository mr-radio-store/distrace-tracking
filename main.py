import cv2
import time
import numpy as np
from vision_engine import VisionEngine


# =========================================================
# STATE BUILDER
# =========================================================
class DRLStateBuilder:
    """Convert YOLO detections and stable depths into RL state vector."""

    def build_state(self, detections, confidences, distances, frame_width):
        if len(detections) == 0:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Focus state directly onto the highest confidence target
        best_idx = int(np.argmax(confidences))
        x1, y1, x2, y2 = detections[best_idx]
        cx = (x1 + x2) / 2.0

        cx_norm = cx / frame_width
        distance = distances[best_idx]

        return np.array([cx_norm, distance, 1.0], dtype=np.float32)


# =========================================================
# SIMPLE POLICY
# =========================================================
class SimpleDRLAgent:
    """Rule-based control agent mapping environment states to system actions."""

    def act(self, state):
        if state[2] == 0:
            return 1  # Default FORWARD if environment is empty

        cx, dist = state[0], state[1]

        # Safety constraint override: Brake if object target is within critical zone
        if dist < 0.5:
            return 1  # Map to stop/neutral override signal

        if cx < 0.33:
            return 0  # TURN LEFT
        elif cx < 0.66:
            return 1  # FORWARD
        else:
            return 2  # TURN RIGHT


# =========================================================
# MAIN ESTIMATION ENGINE (DEPTH + IOU TRACKING)
# =========================================================
class SpatialTrackingEngine:
    """Handles object tracking and smooth depth estimation across sequential frames."""

    def __init__(self, fx=550, smoothing=0.15):
        self.fx = fx
        self.smoothing = smoothing
        self.track_history = {}  # track_id -> (last_box, smoothed_depth)
        self.next_track_id = 0

    def _compute_iou(self, boxA, boxB):
        """Calculate Intersection over Union (IoU) between two bounding boxes."""
        xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
        xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])

        inter_area = max(0, xB - xA) * max(0, yB - yA)
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        union_area = float(areaA + areaB - inter_area)
        return inter_area / union_area if union_area > 0 else 0.0

    def update_tracks(self, detections, labels, width_map, default_w):
        """Associates targets and updates temporal state values across frames."""
        updated_history = {}
        assigned_ids = []
        computed_depths = []

        for idx, box in enumerate(detections):
            label = labels[idx]
            x1, y1, x2, y2 = box
            pw = max(1, x2 - x1)

            # Core focal length trigonometry lookup formula
            real_w = width_map.get(label, default_w)
            raw_depth = (real_w * self.fx) / pw

            # Spatial cross-correlation (IoU Matcher)
            best_track_id = None
            best_iou = 0.3  # Min overlap constraint boundary

            for track_id, (prev_box, _) in self.track_history.items():
                iou = self._compute_iou(box, prev_box)
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            # Persistent temporal value assignment
            if best_track_id is not None:
                track_id = best_track_id
                _, previous_depth = self.track_history[track_id]
                # Exponential Moving Average filtering (EMA)
                smoothed_depth = (1.0 - self.smoothing) * previous_depth + (self.smoothing * raw_depth)
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
                smoothed_depth = raw_depth

            updated_history[track_id] = (box, smoothed_depth)
            assigned_ids.append(track_id)
            computed_depths.append(smoothed_depth)

        self.track_history = updated_history
        return assigned_ids, computed_depths


# =========================================================
# MAIN SYSTEM
# =========================================================
class ObjectDetectionDRLApp:

    def __init__(self, camera_index=0, width=640, height=480):
        self.engine = VisionEngine()
        self.state_builder = DRLStateBuilder()
        self.agent = SimpleDRLAgent()
        self.spatial_tracker = SpatialTrackingEngine(fx=550, smoothing=0.15)

        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

        self.prev_time = time.time()

        # Real-world metric width lookup references (meters)
        self.KNOWN_WIDTHS = {
            "person": 0.45,
            "bicycle": 0.60,
            "car": 1.80,
            "cup": 0.08,
            "bottle": 0.075,
            "cell phone": 0.07,
            "chair": 0.50
        }
        self.default_width = 0.20

    def run(self):
        if not self.cap.isOpened():
            print("❌ Camera error: Capture channel initialization failed")
            return

        print("✅ Clean DRL Depth Tracking System Online")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            now = time.time()
            h, w = frame.shape[:2]
            results = self.engine.process_frame(frame)

            boxes, confs, labels = [], [], []

            # Unpack inference data properties
            for r in results:
                if len(r.boxes) == 0:
                    continue

                b = r.boxes.xyxy.cpu().numpy().astype(int)
                c = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cid in zip(b, c, cls):
                    boxes.append(box)
                    confs.append(float(conf))
                    labels.append(self.engine.model.names[cid])

            # Process spatial positioning metrics safely using the tracker engine
            track_ids, distances = self.spatial_tracker.update_tracks(
                boxes, labels, self.KNOWN_WIDTHS, self.default_width
            )

            # Compute Policy Engine Responses
            state = self.state_builder.build_state(boxes, confs, distances, w)
            action = self.agent.act(state)

            action_text = ["LEFT", "FORWARD", "RIGHT"][action]
            color = [(0, 0, 255), (0, 255, 0), (255, 0, 0)][action]

            # Render output layer canvas elements
            best_idx = int(np.argmax(confs)) if len(confs) > 0 else -1

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                is_best = (i == best_idx)
                
                box_color = color if is_best else (0, 255, 255)
                thickness = 3 if is_best else 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

                track_id = track_ids[i]
                depth_m = distances[i]
                
                txt = f"[{track_id}] {labels[i]} {confs[i]*100:.0f}% | {depth_m:.2f}m"
                if is_best:
                    txt = f"★ FOCUS: {txt}"

                cv2.putText(frame, txt, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 2)

            # Heads-Up Telemetry Overlays
            fps = 1 / max(now - self.prev_time, 1e-6)
            self.prev_time = now

            cv2.putText(frame, f"ACTION: {action_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            cv2.imshow("Clean DRL Vision System", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


# =========================================================
if __name__ == "__main__":
    ObjectDetectionDRLApp().run()