import io
import base64
import time

from flask import Flask, render_template, request
from PIL import Image
import numpy as np
import cv2
import torch

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from ultralytics import YOLO

app = Flask(__name__)

# ---------------------------
# 1. Load SAM model
# ---------------------------

SAM_CHECKPOINT_PATH = "sam_vit_b_01ec64.pth"   # make sure this is next to app.py
MODEL_TYPE = "vit_b"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("[INFO] Using device:", device)

print("[INFO] Loading SAM model...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT_PATH)
sam.to(device=device)
sam.eval()

# Lighter, faster mask generator settings
mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=16,           # was 32 – this halves computations
    pred_iou_thresh=0.9,          # keep only very good masks
    stability_score_thresh=0.95,
    min_mask_region_area=1500     # discard small noisy regions
)
print("[INFO] SAM loaded successfully.")

# ---------------------------
# 1.5. Load YOLO model for object detection
# ---------------------------
print("[INFO] Loading YOLOv8 model...")
try:
    yolo_model = YOLO("yolov8n.pt")  # nano model, lightweight
    print("[INFO] YOLOv8 loaded successfully.")
except Exception as e:
    print(f"[WARNING] Failed to load YOLOv8: {e}")
    print("[INFO] Will run SAM-only segmentation without object names.")
    yolo_model = None


# ---------------------------
# 2. SAM segmentation logic
# ---------------------------

def run_sam_segmentation(pil_image):
    """
    Takes a PIL RGB image,
    runs YOLO detection first, then SAM segmentation,
    returns a PIL RGB image with colored masks and object names drawn.
    """
    
    # Validate input
    if pil_image is None or pil_image.size[0] == 0 or pil_image.size[1] == 0:
        print("[ERROR] Invalid image received")
        raise ValueError("Invalid image: empty or None")

    # 🔹 Downscale big images to speed up (max 640x640)
    orig_w, orig_h = pil_image.size
    print(f"[INFO] Original image size: {orig_w}x{orig_h}")

    MAX_SIZE = 640
    pil_image = pil_image.copy()
    pil_image.thumbnail((MAX_SIZE, MAX_SIZE))   # keeps aspect ratio

    new_w, new_h = pil_image.size
    print(f"[INFO] Resized image size: {new_w}x{new_h}")

    # PIL (RGB) → NumPy RGB
    image_rgb = np.array(pil_image, dtype=np.uint8)
    
    # Validate numpy array
    if image_rgb is None or image_rgb.size == 0 or len(image_rgb.shape) != 3:
        print(f"[ERROR] Invalid numpy array: shape={image_rgb.shape if image_rgb is not None else 'None'}")
        raise ValueError("Invalid image array conversion")
    
    print(f"[INFO] Image array shape: {image_rgb.shape}, dtype: {image_rgb.dtype}")

    # 🔹 Run YOLO detection first
    detection_info = {}
    if yolo_model is not None:
        print("[INFO] Running YOLO object detection...")
        try:
            yolo_results = yolo_model(image_rgb, conf=0.5)
            detections = yolo_results[0]
            
            # Extract bounding boxes and class names
            class_names = yolo_model.names  # COCO class names
            
            for box in detections.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                class_name = class_names[cls_id]
                detection_info[(int(x1), int(y1), int(x2), int(y2))] = class_name
            
            print(f"[INFO] YOLO detected {len(detection_info)} objects")
        except Exception as e:
            print(f"[WARNING] YOLO detection failed: {e}")

    t0 = time.time()
    print("[INFO] Running SAM mask generation...")
    try:
        masks = mask_generator.generate(image_rgb)
    except Exception as e:
        print(f"[ERROR] SAM mask generation failed: {e}")
        print(f"[DEBUG] Image type: {type(image_rgb)}, shape: {image_rgb.shape}, dtype: {image_rgb.dtype}")
        raise
    
    t1 = time.time()
    print(f"[INFO] SAM finished. Num masks: {len(masks)} | Time: {t1 - t0:.2f}s")

    # If no masks, just return original
    if len(masks) == 0:
        print("[INFO] No masks found, returning original image.")
        return pil_image

    # Sort masks by area (big to small)
    masks = sorted(masks, key=lambda x: x["area"], reverse=True)

    # Copy image for drawing
    result = image_rgb.copy()

    instance_id = 1

    for mask in masks:
        segmentation = mask["segmentation"]  # boolean mask [H, W]
        if segmentation.sum() == 0:
            continue

        # Random color for each instance
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)

        # Color layer
        colored_mask = np.zeros_like(result, dtype=np.uint8)
        colored_mask[segmentation] = color

        # Blend original + mask
        result = cv2.addWeighted(result, 1.0, colored_mask, 0.5, 0)

        # Center of mask for placing label
        ys, xs = np.where(segmentation)
        if len(xs) > 0 and len(ys) > 0:
            cx = int(xs.mean())
            cy = int(ys.mean())
            
            # Find matching YOLO detection for this mask
            object_name = f"Obj {instance_id}"
            for (x1, y1, x2, y2), class_name in detection_info.items():
                # Check if mask center is within detection box
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    object_name = class_name
                    break
            
            cv2.putText(
                result,
                object_name,
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            instance_id += 1

    result_pil = Image.fromarray(result)
    return result_pil


def image_to_base64(pil_image):
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)
    img_bytes = buffer.read()
    return base64.b64encode(img_bytes).decode("utf-8")


# ---------------------------
# 3. Flask routes
# ---------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None
    error = None

    if request.method == "POST":
        print("[INFO] Received POST / with image")
        if "image" not in request.files or request.files["image"].filename == "":
            error = "Please upload an image file."
            print("[ERROR] No image file in request.")
        else:
            file = request.files["image"]
            try:
                pil_image = Image.open(file.stream).convert("RGB")
                print("[INFO] Image opened successfully.")
                output_image = run_sam_segmentation(pil_image)
                result_image = image_to_base64(output_image)
                print("[INFO] Segmentation complete. Returning result.")
            except Exception as e:
                print("[EXCEPTION] Error while processing image:", e)
                error = "Error processing image. Please try another image."

    return render_template("index.html", result_image=result_image, error=error)


if __name__ == "__main__":
    # host="0.0.0.0" allows access from other devices in same network if needed
    app.run(debug=True)