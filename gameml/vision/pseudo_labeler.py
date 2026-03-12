"""Generate YOLO training datasets from YouTube frames via VLM-assisted labeling.

Uses Claude Vision to identify game-specific objects and their bounding boxes,
then exports in Ultralytics YOLO format for fine-tuning.
"""

import os
import json
import random
import logging
import base64
import time
from typing import List, Optional, Dict, Callable

import cv2
import numpy as np

from gameml.utils.llm import call_vlm

logger = logging.getLogger(__name__)

ProgressCallback = Optional[Callable[[str, str, float], None]]

VLM_LABEL_PROMPT = """\
You are labeling game UI elements and objects for YOLO object detection training.

Identify ALL visible game objects in this screenshot, including very small ones.
For each object, provide:
- class: a short, consistent English label (e.g. "health_bar", "inventory_slot", "iron_ore", "assembling_machine", "belt", "inserter", "player", "tree", "enemy", "minimap", "toolbar")
- bbox: [x1, y1, x2, y2] in pixel coordinates (top-left origin)

Rules:
- Use snake_case for class names
- Be consistent: the same type of object should always get the same class name
- Include UI elements (health bars, minimaps, toolbars, resource counters)
- Include game entities (machines, items, terrain features, enemies, NPCs)
- IMPORTANT: Include small objects too (items on belts, small icons, tiny entities)
  Even objects as small as 5x5 pixels should be labeled if identifiable
- For groups of identical tiny objects (e.g. items on a belt), label at least
  a representative sample of individual items, not just the belt itself
- The player character MUST always be labeled if visible
- Coordinates must be integers within image bounds

Image size: {width}x{height} pixels.

Respond with ONLY a JSON array:
[{{"class": "class_name", "bbox": [x1, y1, x2, y2]}}, ...]
If no objects found, respond with: []"""


class PseudoLabeler:
    """Label YouTube frames using VLM for game-specific object detection."""

    def __init__(
        self,
        profile_name: str,
        model_path: str = "",
        confidence_threshold: float = 0.4,
        min_detections: int = 1,
        val_split: float = 0.15,
        data_dir: str = "data",
        dataset_dir: str = "datasets",
        vlm_rate_limit: float = 1.0,
    ):
        self.profile_name = profile_name
        self.model_path = model_path
        self.val_split = val_split
        self.min_detections = min_detections
        self.vlm_rate_limit = vlm_rate_limit

        self.frames_dir = os.path.join(data_dir, profile_name, "youtube", "frames")
        self.dataset_dir = os.path.join(dataset_dir, profile_name)
        self.cache_dir = os.path.join(data_dir, profile_name, "youtube", "vlm_labels")
        os.makedirs(self.cache_dir, exist_ok=True)

    def generate(self, progress_cb: ProgressCallback = None) -> Dict:
        """Run full VLM-assisted labeling pipeline."""
        frame_paths = self._collect_frames()
        if not frame_paths:
            msg = f"No YouTube frames found in {self.frames_dir}"
            logger.warning(msg)
            if progress_cb:
                progress_cb("pseudo_label", msg, 0.0)
            return {"total_frames": 0, "accepted": 0}

        logger.info(f"Found {len(frame_paths)} frames to label with VLM")
        if progress_cb:
            progress_cb("pseudo_label", f"Found {len(frame_paths)} frames", 0.0)

        # Phase 1: VLM labeling (0% - 80%)
        all_labels = []
        class_registry = {}  # class_name -> class_id
        total = len(frame_paths)

        for i, fpath in enumerate(frame_paths):
            logger.info(f"Processing frame {i+1}/{total}: {os.path.basename(fpath)}")
            # Check cache
            cache_path = self._label_cache_path(fpath)
            if os.path.exists(cache_path):
                with open(cache_path, "r", encoding="utf-8") as f:
                    detections = json.load(f)
                logger.info(f"  Cache hit: {len(detections)} objects")
            else:
                logger.info(f"  Calling VLM...")
                detections = self._vlm_label_frame(fpath)
                # Cache result
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(detections, f, ensure_ascii=False)
                time.sleep(self.vlm_rate_limit)

            if len(detections) < self.min_detections:
                continue

            # Read image dimensions for normalization
            img = cv2.imread(fpath)
            if img is None:
                continue
            h, w = img.shape[:2]

            # Convert to YOLO format
            labels = []
            for det in detections:
                cls_name = det["class"]
                bbox = det["bbox"]

                # Register class
                if cls_name not in class_registry:
                    class_registry[cls_name] = len(class_registry)
                cls_id = class_registry[cls_name]

                # Convert [x1, y1, x2, y2] to normalized [cx, cy, bw, bh]
                x1, y1, x2, y2 = bbox
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                # Sanity check — allow very small objects (down to ~2px)
                if bw < 0.001 or bh < 0.001 or bw > 0.95 or bh > 0.95:
                    continue
                if cx < 0 or cy < 0 or cx > 1 or cy > 1:
                    continue

                labels.append((cls_id, cx, cy, bw, bh))

            if labels:
                all_labels.append((fpath, img, labels))

            if progress_cb and (i + 1) % 5 == 0:
                progress_cb(
                    "pseudo_label",
                    f"VLM labeled {i+1}/{total} ({len(all_labels)} accepted, {len(class_registry)} classes)",
                    (i + 1) / total * 0.8,
                )

        if not all_labels:
            msg = "No frames produced valid labels"
            logger.warning(msg)
            if progress_cb:
                progress_cb("pseudo_label", msg, 1.0)
            return {"total_frames": total, "accepted": 0}

        # Phase 2: Export dataset (80% - 100%)
        if progress_cb:
            progress_cb("pseudo_label", "Exporting dataset...", 0.8)

        # Shuffle and split
        random.shuffle(all_labels)
        val_count = max(1, int(len(all_labels) * self.val_split))
        val_set = all_labels[:val_count]
        train_set = all_labels[val_count:]

        # Prepare dirs
        train_img = os.path.join(self.dataset_dir, "images", "train")
        train_lbl = os.path.join(self.dataset_dir, "labels", "train")
        val_img = os.path.join(self.dataset_dir, "images", "val")
        val_lbl = os.path.join(self.dataset_dir, "labels", "val")
        for d in [train_img, train_lbl, val_img, val_lbl]:
            os.makedirs(d, exist_ok=True)

        self._save_samples(train_set, train_img, train_lbl)
        self._save_samples(val_set, val_img, val_lbl)

        # Export data.yaml
        yaml_path = self._export_yaml(class_registry)

        stats = {
            "total_frames": total,
            "accepted": len(all_labels),
            "train": len(train_set),
            "val": len(val_set),
            "classes": len(class_registry),
            "class_names": class_registry,
            "yaml_path": yaml_path,
        }

        logger.info(
            f"VLM labeling done: {stats['accepted']}/{total} frames, "
            f"{stats['train']} train / {stats['val']} val, "
            f"{stats['classes']} classes: {list(class_registry.keys())}"
        )
        if progress_cb:
            progress_cb(
                "pseudo_label",
                f"Done: {stats['accepted']} frames, {stats['classes']} classes",
                1.0,
            )

        return stats

    def _vlm_label_frame(self, fpath: str) -> List[Dict]:
        """Send a frame to VLM and get object labels with bounding boxes.

        Uses a two-pass approach:
        1. Full-frame pass (resized to max 1280px) for large objects and context
        2. Tiled passes at original resolution for small object detail
        Results are merged and deduplicated.
        """
        img = cv2.imread(fpath)
        if img is None:
            return []

        orig_h, orig_w = img.shape[:2]

        # Pass 1: Full-frame (resized) for large objects and overall context
        full_detections = self._vlm_call_on_image(img, orig_w, orig_h, max_dim=1280)

        # Pass 2: Tiled passes at higher resolution for small objects
        # Only tile if the original image is large enough that resizing loses detail
        tile_detections = []
        if max(orig_h, orig_w) > 1280:
            tile_detections = self._vlm_label_tiles(img, orig_w, orig_h)

        # Merge and deduplicate
        all_detections = full_detections + tile_detections
        if tile_detections:
            all_detections = self._deduplicate_detections(all_detections)

        classes_found = [d["class"] for d in all_detections]
        logger.info(f"VLM: {os.path.basename(fpath)} → {len(all_detections)} objects "
                     f"({len(full_detections)} full + {len(tile_detections)} tiled): {classes_found}")
        return all_detections

    def _vlm_call_on_image(
        self, img: np.ndarray, report_w: int, report_h: int, max_dim: int = 1280
    ) -> List[Dict]:
        """Send a single image to VLM with optional resize. Returns detections in report_w x report_h coords."""
        h, w = img.shape[:2]
        scale = 1.0
        send_img = img

        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            send_img = cv2.resize(img, (int(w * scale), int(h * scale)))

        send_h, send_w = send_img.shape[:2]

        _, buf = cv2.imencode(".jpg", send_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode("utf-8")

        prompt = VLM_LABEL_PROMPT.format(width=send_w, height=send_h)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = call_vlm(img_b64, prompt, max_tokens=2000)
                detections = self._parse_vlm_response(response, send_w, send_h)

                # Scale detections back to original coordinates if resized
                if scale != 1.0:
                    for det in detections:
                        det["bbox"] = [
                            int(det["bbox"][0] / scale),
                            int(det["bbox"][1] / scale),
                            int(det["bbox"][2] / scale),
                            int(det["bbox"][3] / scale),
                        ]
                        # Clamp to original bounds
                        det["bbox"][0] = max(0, min(det["bbox"][0], report_w))
                        det["bbox"][1] = max(0, min(det["bbox"][1], report_h))
                        det["bbox"][2] = max(0, min(det["bbox"][2], report_w))
                        det["bbox"][3] = max(0, min(det["bbox"][3], report_h))

                return detections
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "rate" in err_msg.lower() or "overloaded" in err_msg.lower():
                    wait = 30 * (attempt + 1)
                    logger.warning(f"Rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})")
                    time.sleep(wait)
                    continue
                logger.warning(f"VLM call failed: {e}")
                return []
        logger.warning("VLM call exhausted retries")
        return []

    def _vlm_label_tiles(self, img: np.ndarray, orig_w: int, orig_h: int) -> List[Dict]:
        """Split image into tiles and label each for small object detection."""
        tile_size = 1280
        overlap = 0.2
        stride = int(tile_size * (1 - overlap))

        all_detections = []
        h, w = img.shape[:2]

        for y0 in range(0, h, stride):
            for x0 in range(0, w, stride):
                x1 = min(x0 + tile_size, w)
                y1 = min(y0 + tile_size, h)

                # Skip tiny edge tiles
                if (x1 - x0) < tile_size * 0.5 or (y1 - y0) < tile_size * 0.5:
                    continue

                tile = img[y0:y1, x0:x1]
                tile_h, tile_w = tile.shape[:2]

                # No resize needed — tiles are already ≤1280
                detections = self._vlm_call_on_image(tile, tile_w, tile_h, max_dim=tile_size)

                # Offset tile detections back to full-frame coordinates
                for det in detections:
                    det["bbox"] = [
                        det["bbox"][0] + x0,
                        det["bbox"][1] + y0,
                        det["bbox"][2] + x0,
                        det["bbox"][3] + y0,
                    ]

                all_detections.extend(detections)
                time.sleep(self.vlm_rate_limit)

        return all_detections

    @staticmethod
    def _deduplicate_detections(detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """Remove duplicate detections from overlapping tile/full passes."""
        if not detections:
            return []

        keep = []
        used = [False] * len(detections)

        for i, det_i in enumerate(detections):
            if used[i]:
                continue
            keep.append(det_i)
            used[i] = True

            bx = det_i["bbox"]
            for j in range(i + 1, len(detections)):
                if used[j]:
                    continue
                if det_i["class"] != detections[j]["class"]:
                    continue

                by = detections[j]["bbox"]
                ix1 = max(bx[0], by[0])
                iy1 = max(bx[1], by[1])
                ix2 = min(bx[2], by[2])
                iy2 = min(bx[3], by[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter == 0:
                    continue
                area_a = (bx[2] - bx[0]) * (bx[3] - bx[1])
                area_b = (by[2] - by[0]) * (by[3] - by[1])
                union = area_a + area_b - inter
                if union > 0 and inter / union >= iou_threshold:
                    used[j] = True  # Suppress duplicate

        return keep

    def _parse_vlm_response(self, response: str, w: int, h: int) -> List[Dict]:
        """Parse VLM JSON response into detection list."""
        # Extract JSON array from response
        text = response.strip()
        start = text.find("[")
        end = text.rfind("]") + 1
        if start < 0 or end <= start:
            return []

        try:
            raw = json.loads(text[start:end])
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse VLM response as JSON")
            return []

        detections = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            cls = item.get("class", "")
            bbox = item.get("bbox", [])
            if not cls or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = [int(v) for v in bbox]
            # Clamp to image bounds
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({"class": cls, "bbox": [x1, y1, x2, y2]})

        return detections

    def _label_cache_path(self, fpath: str) -> str:
        """Get cache path for a frame's VLM labels."""
        import hashlib
        key = hashlib.md5(fpath.encode()).hexdigest()[:12]
        return os.path.join(self.cache_dir, f"{key}.json")

    def _collect_frames(self) -> List[str]:
        """Collect all frame image paths from YouTube extraction."""
        paths = []
        if not os.path.exists(self.frames_dir):
            return paths
        for video_dir in os.listdir(self.frames_dir):
            video_path = os.path.join(self.frames_dir, video_dir)
            if not os.path.isdir(video_path):
                continue
            for fname in os.listdir(video_path):
                if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                    paths.append(os.path.join(video_path, fname))
        paths.sort()
        return paths

    def _save_samples(self, samples, img_dir: str, lbl_dir: str):
        """Save frame images and YOLO-format label files."""
        for i, (src_path, frame, labels) in enumerate(samples):
            name = f"{self.profile_name}_{i:06d}"
            img_path = os.path.join(img_dir, f"{name}.jpg")
            lbl_path = os.path.join(lbl_dir, f"{name}.txt")

            cv2.imwrite(img_path, frame)

            with open(lbl_path, "w") as f:
                for cls_id, cx, cy, bw, bh in labels:
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    def _export_yaml(self, class_registry: Dict[str, int]) -> str:
        """Generate Ultralytics YOLO data.yaml."""
        yaml_path = os.path.join(self.dataset_dir, "data.yaml")

        # Invert: id -> name
        id_to_name = {v: k for k, v in class_registry.items()}

        lines = [
            f"path: {os.path.abspath(self.dataset_dir)}",
            "train: images/train",
            "val: images/val",
            "",
            "names:",
        ]
        for cls_id in sorted(id_to_name.keys()):
            lines.append(f"  {cls_id}: {id_to_name[cls_id]}")

        with open(yaml_path, "w") as f:
            f.write("\n".join(lines) + "\n")

        # Also save class registry for consistency across runs
        reg_path = os.path.join(self.dataset_dir, "class_registry.json")
        with open(reg_path, "w") as f:
            json.dump(class_registry, f, indent=2)

        logger.info(f"Dataset config: {yaml_path}")
        return yaml_path
