from ultralytics import YOLO

def run_inference():
    # Load trained YOLO model
    model = YOLO("best.pt")   # make sure best.pt is in traffic/

    # -------- Options --------
    # 1. Run on a single image
    results = model.predict(source="video.mp4", show=True, save=True)  
    # Change "video.mp4" to an image path if you want

    # 2. Run on a folder of images
    # results = model.predict(source="dataset/images/", show=True, save=True)

    # 3. Run on webcam (use 0)
    # results = model.predict(source=0, show=True)

    print("✅ Inference complete. Results saved in runs/detect/predict/")

if __name__ == "__main__":
    run_inference()
