import cv2
import numpy as np
from ultralytics import YOLO

# -------------------------
# Simple centroid tracker
# -------------------------
class CentroidTracker:
    def __init__(self, maxDisappeared=30, maxDistance=60):
        self.nextObjectID = 1
        self.objects = {}
        self.bboxes = {}
        self.classes = {}
        self.disappeared = {}
        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance

    def register(self, centroid, bbox, cls):
        oid = self.nextObjectID
        self.nextObjectID += 1
        self.objects[oid] = centroid
        self.bboxes[oid] = bbox
        self.classes[oid] = cls
        self.disappeared[oid] = 0
        return oid

    def deregister(self, oid):
        if oid in self.objects:
            del self.objects[oid]
            del self.bboxes[oid]
            del self.classes[oid]
            del self.disappeared[oid]

    def update(self, rects):
        results = {}
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.maxDisappeared:
                    self.deregister(oid)
            for oid in self.objects:
                results[oid] = {"centroid": self.objects[oid],
                                "bbox": self.bboxes[oid],
                                "class": self.classes[oid],
                                "prev_centroid": None}
            return results

        inputCentroids = []
        for (x1, y1, x2, y2, cls) in rects:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            inputCentroids.append((cx, cy))

        if len(self.objects) == 0:
            for i, (x1, y1, x2, y2, cls) in enumerate(rects):
                oid = self.register(inputCentroids[i], (x1, y1, x2, y2), cls)
                results[oid] = {"centroid": inputCentroids[i], "bbox": (x1, y1, x2, y2), "class": cls, "prev_centroid": None}
            return results

        objectIDs = list(self.objects.keys())
        objectCentroids = np.array([self.objects[oid] for oid in objectIDs])
        inputCentroidsArr = np.array(inputCentroids)
        D = np.linalg.norm(objectCentroids[:, None, :] - inputCentroidsArr[None, :, :], axis=2)

        rows, cols = D.shape
        pairs = []
        for r in range(rows):
            for c in range(cols):
                pairs.append((D[r, c], r, c))
        pairs.sort(key=lambda x: x[0])

        assignedRows = set()
        assignedCols = set()
        assigned = {}

        for dist, r, c in pairs:
            if r in assignedRows or c in assignedCols:
                continue
            if dist > self.maxDistance:
                continue
            oid = objectIDs[r]
            assignedRows.add(r)
            assignedCols.add(c)
            assigned[oid] = c

        for r, oid in enumerate(objectIDs):
            prev_cent = self.objects[oid]
            if oid in assigned:
                c = assigned[oid]
                new_cent = inputCentroids[c]
                new_bbox = (rects[c][0], rects[c][1], rects[c][2], rects[c][3])
                new_cls = rects[c][4]
                self.objects[oid] = new_cent
                self.bboxes[oid] = new_bbox
                self.classes[oid] = new_cls
                self.disappeared[oid] = 0
                results[oid] = {"centroid": new_cent, "bbox": new_bbox, "class": new_cls, "prev_centroid": prev_cent}
            else:
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.maxDisappeared:
                    self.deregister(oid)
                else:
                    results[oid] = {"centroid": self.objects[oid], "bbox": self.bboxes[oid], "class": self.classes[oid], "prev_centroid": prev_cent}

        for i in range(len(rects)):
            if i not in assignedCols:
                x1, y1, x2, y2, cls = rects[i]
                oid = self.register(inputCentroids[i], (x1, y1, x2, y2), cls)
                results[oid] = {"centroid": inputCentroids[i], "bbox": (x1, y1, x2, y2), "class": cls, "prev_centroid": None}

        return results

# -------------------------
# Helper: speed calculation
# -------------------------
def calculate_speed_from_frames(f1, f2, fps, distance_m):
    if f1 is None or f2 is None:
        return None
    time_diff = (f2 - f1) / float(fps)
    if time_diff <= 0:
        return None
    speed_m_s = distance_m / time_diff
    return speed_m_s * 3.6  # km/h

# -------------------------
# Main program
# -------------------------
vehicle_model = YOLO("yolov8n.pt")
helmet_model = YOLO("best.pt")  # trained helmet detection

INPUT_VIDEO = "inputvideo.mp4"
OUTPUT_VIDEO = "output_video1.avi"  # use avi for better Windows support

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

vehicle_classes = [2, 3, 5, 7]  # car=2, motorcycle=3, bus=5, truck=7
line_y1 = int(height * 0.40)
line_y2 = int(height * 0.65)
distance_m = 10.0
line_color1 = (0, 255, 255)
line_color2 = (0, 165, 255)

ct = CentroidTracker(maxDisappeared=40, maxDistance=80)
vehicle_info = {}
total_count = 0
helmet_classes = {0: "With Helmet", 1: "Without Helmet"}

frame_idx = 0
print("Starting processing...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1
    timestamp = frame_idx

    # -----------------------------
    # Vehicle detection & tracking
    # -----------------------------
    results = vehicle_model(frame)[0]
    rects = []
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls in vehicle_classes:
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, coords)
            rects.append((x1, y1, x2, y2, cls))

    objects = ct.update(rects)

    for oid, data in objects.items():
        centroid = data["centroid"]
        prev_centroid = data["prev_centroid"]
        bbox = data["bbox"]
        cls = data["class"]

        if oid not in vehicle_info:
            vehicle_info[oid] = {"t1_frame": None, "t2_frame": None, "speed": None, "counted": False, "class": cls}

        info = vehicle_info[oid]
        prev_y = prev_centroid[1] if prev_centroid is not None else None
        cur_y = centroid[1]

        # Count crossing line1
        if info["t1_frame"] is None and prev_y is not None:
            if prev_y < line_y1 and cur_y >= line_y1:
                info["t1_frame"] = timestamp
                if not info["counted"]:
                    total_count += 1
                    info["counted"] = True

        # Count crossing line2
        if info["t2_frame"] is None and prev_y is not None:
            if prev_y < line_y2 and cur_y >= line_y2:
                info["t2_frame"] = timestamp

        # Speed calculation
        if info["speed"] is None and info["t1_frame"] is not None and info["t2_frame"] is not None:
            speed = calculate_speed_from_frames(info["t1_frame"], info["t2_frame"], fps, distance_m)
            info["speed"] = speed

        # Draw vehicle bbox
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0) if cls == 3 else (255, 0, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        id_text = f"ID:{oid}"
        if info["speed"] is not None:
            id_text += f" {int(info['speed'])} km/h"
        cv2.putText(frame, id_text, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.circle(frame, (centroid[0], centroid[1]), 3, (0, 0, 255), -1)

        # -----------------------------
        # Helmet detection for motorcycles
        # -----------------------------
        if cls == 3:  # motorcycle
            bike_crop = frame[y1:y2, x1:x2]
            helmet_results = helmet_model(bike_crop)[0]

            for box in helmet_results.boxes:
                h_cls = int(box.cls[0])
                conf = float(box.conf[0])
                hx1, hy1, hx2, hy2 = map(int, box.xyxy[0].tolist())
                # adjust coordinates to full frame
                hx1 += x1
                hx2 += x1
                hy1 += y1
                hy2 += y1
                color = (0, 255, 0) if h_cls == 0 else (0, 0, 255)
                label = f"{helmet_classes[h_cls]} {conf:.2f}"
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), color, 2)
                cv2.putText(frame, label, (hx1, hy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw lines and total count
    cv2.line(frame, (0, line_y1), (width, line_y1), line_color1, 2)
    cv2.line(frame, (0, line_y2), (width, line_y2), line_color2, 2)
    cv2.putText(frame, f"Counted (crossed line1): {total_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Optional per-class counts
    counts_per_class = {}
    for oid, info in vehicle_info.items():
        cls = info.get("class", None)
        if cls is None:
            continue
        counts_per_class[cls] = counts_per_class.get(cls, 0) + (1 if info.get("counted", False) else 0)
    class_names = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}
    y0 = 60
    for cls_id, cval in counts_per_class.items():
        text = f"{class_names.get(cls_id, str(cls_id))}: {cval}"
        cv2.putText(frame, text, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y0 += 26

    out.write(frame)
    cv2.imshow("Traffic - Count, Speed & Helmet", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()
print("Done! Output saved to:", OUTPUT_VIDEO)