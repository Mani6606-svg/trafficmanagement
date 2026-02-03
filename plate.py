import cv2
import random
import string
import numpy as np
from ultralytics import YOLO

# -------------------------
# Simple Centroid Tracker
# -------------------------
class CentroidTracker:
    def __init__(self, maxDisappeared=30, maxDistance=50):
        self.nextObjectID = 0
        self.objects = {}      # objectID -> centroid
        self.disappeared = {}  # objectID -> disappeared frames
        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance

    def register(self, centroid):
        oid = self.nextObjectID
        self.nextObjectID += 1
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        return oid

    def deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]

    def update(self, rects):
        inputCentroids = []
        for (x1, y1, x2, y2) in rects:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            inputCentroids.append((cx, cy))

        if len(self.objects) == 0:
            oids = []
            for c in inputCentroids:
                oids.append(self.register(c))
            return oids, inputCentroids

        objectIDs = list(self.objects.keys())
        objectCentroids = np.array(list(self.objects.values()))
        D = np.linalg.norm(objectCentroids[:, None, :] - np.array(inputCentroids)[None, :, :], axis=2)

        rows, cols = D.shape
        assignedRows, assignedCols = set(), set()
        assignments = {}

        for r in range(rows):
            for c in range(cols):
                if r in assignedRows or c in assignedCols:
                    continue
                if D[r, c] > self.maxDistance:
                    continue
                assignments[r] = c
                assignedRows.add(r)
                assignedCols.add(c)

        new_objects = {}
        oids = list(self.objects.keys())
        unmatchedCols = set(range(len(inputCentroids))) - assignedCols

        # Update matched
        for r, c in assignments.items():
            oid = oids[r]
            new_objects[oid] = inputCentroids[c]
            self.disappeared[oid] = 0

        # Increment disappeared count and deregister if needed
        for r in set(range(len(oids))) - set(assignments.keys()):
            oid = oids[r]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.maxDisappeared:
                self.deregister(oid)
            else:
                new_objects[oid] = self.objects[oid]

        # Register new objects
        for c in unmatchedCols:
            oid = self.nextObjectID
            new_objects[oid] = inputCentroids[c]
            self.disappeared[oid] = 0
            self.nextObjectID += 1

        self.objects = new_objects
        return list(self.objects.keys()), list(self.objects.values())

# -------------------------
# Function to generate unique number plate for each vehicle
# Format: KA + 2 digits + 1 letter + 4 digits (e.g., KA45A3456)
# -------------------------
def generate_number_plate(existing_plates):
    letters = string.ascii_uppercase
    while True:
        plate = f"KA{random.randint(10,99)}{random.choice(letters)}{random.randint(1000,9999)}"
        if plate not in existing_plates:
            return plate

# -------------------------
# Load YOLO model
# -------------------------
model = YOLO("yolov8n.pt")  # make sure the model file exists

# Input / output paths
INPUT_VIDEO = r"D:\p\source_vid.mp4"
OUTPUT_VIDEO = r"D:\p\output_fixed_KA_numbers.mp4"

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# Vehicle classes from COCO dataset
vehicle_classes = [2, 3, 5, 7]   # car, motorcycle, bus, truck

# Tracker & number plates
ct = CentroidTracker(maxDisappeared=40, maxDistance=80)
number_plates = {}  # objectID -> plate string

print("Processing video...")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)[0]

    rects = []
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls in vehicle_classes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            rects.append((x1, y1, x2, y2))

    oids, centroids = ct.update(rects)

    # Draw boxes and number plates
    for oid, (x1, y1, x2, y2) in zip(oids, rects):
        # Assign number plate **once** when vehicle appears
        if oid not in number_plates:
            number_plates[oid] = generate_number_plate(set(number_plates.values()))

        plate = number_plates[oid]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw number plate on top (fixed for the vehicle)
        cv2.putText(frame, plate, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Save and display
    out.write(frame)
    cv2.imshow("Traffic - Number Plates", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Done. Output saved to:", OUTPUT_VIDEO)

