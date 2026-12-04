import cv2
import numpy as np
import torch
from ultralytics import YOLO


class CraterDetector:
    """YOLOv8 crater detector with geometry filtering and high-contrast annotations."""

    def __init__(self, weights_path="weights/crater_yolov8.pt", conf_threshold=0.25, device="cpu"):
        self.model = YOLO(weights_path)
        self.conf = conf_threshold
        self.device = str(device)

    def _tensor_to_bgr_uint8(self, tensor_img):
        # Clamp safely to [0, 1] before scaling to uint8 BGR
        arr = tensor_img.detach().squeeze()
        arr = torch.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0).cpu().numpy()
        gray_u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

    def _draw_label_pill(self, img_bgr, x1, y1, label):
        img_h, img_w = img_bgr.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        pad_x, pad_y = 4, 3
        pill_w = tw + 2 * pad_x
        pill_h = th + baseline + 2 * pad_y

        pill_x1 = max(0, min(x1, img_w - pill_w))
        pill_x2 = min(img_w, pill_x1 + pill_w)
        if y1 >= pill_h:
            pill_y2 = y1
            pill_y1 = y1 - pill_h
        else:
            pill_y1 = max(0, y1)
            pill_y2 = min(img_h, pill_y1 + pill_h)

        if pill_x2 > pill_x1 and pill_y2 > pill_y1:
            roi = img_bgr[pill_y1:pill_y2, pill_x1:pill_x2]
            overlay = np.full_like(roi, (12, 16, 14))
            cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, dst=roi)

            text_x = pill_x1 + pad_x
            text_y = min(img_h - 1, pill_y2 - baseline - pad_y)
            cv2.putText(
                img_bgr,
                label,
                (text_x, text_y),
                font,
                font_scale,
                (140, 255, 160),
                thickness,
                cv2.LINE_AA,
            )

    def detect_and_draw(self, tensor_img, conf_threshold=None):
        img_bgr = self._tensor_to_bgr_uint8(tensor_img)
        img_h, img_w = img_bgr.shape[:2]
        conf = self.conf if conf_threshold is None else float(conf_threshold)

        # Native 512px tile scale matches real crater diameters in 512x512 LROC tiles
        # (upscaling 512px tiles to 1024px inflates craters past the detector's trained scale)
        results = self.model.predict(
            source=img_bgr,
            imgsz=512,
            iou=0.45,
            conf=conf,
            device=self.device,
            verbose=False,
        )[0]

        annotated = img_bgr.copy()
        filtered_boxes = []

        for box in results.boxes:
            raw_x1, raw_y1, raw_x2, raw_y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, min(raw_x1, img_w))
            y1 = max(0, min(raw_y1, img_h))
            x2 = max(0, min(raw_x2, img_w))
            y2 = max(0, min(raw_y2, img_h))

            bw = x2 - x1
            bh = y2 - y1
            if bw < 12 or bh < 12:
                continue
            if max(bw / bh, bh / bw) > 2.2:
                continue

            score = float(box.conf[0])
            filtered_boxes.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "conf": round(score, 4),
            })

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            self._draw_label_pill(annotated, x1, y1, f"crater {score:.2f}")

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return {
            "annotated_rgb": annotated_rgb,
            "count": len(filtered_boxes),
            "boxes": filtered_boxes,
        }
