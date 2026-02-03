from ultralytics import YOLO

def evaluate_model():
    # Load trained YOLO model
    model = YOLO("best.pt")

    # Evaluate using your dataset config
    metrics = model.val(data="dataset/dataset_split/data.yaml")

    print("\n✅ Evaluation complete")
    print(f"mAP50: {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall: {metrics.box.mr:.3f}")

if __name__ == "__main__":
    evaluate_model()
