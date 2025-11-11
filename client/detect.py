"""Utility client that submits images to the WebGPU broker and draws detections."""

import argparse
import json
import logging
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("webgpu_client")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

DEFAULT_URL = "https://localhost:8443/detect"
CLASS_FILE = Path(__file__).with_name("yolo_classes.json")


def _load_class_names():
    """Load the optional class mapping to display friendly labels instead of ids."""
    if not CLASS_FILE.exists():
        logger.warning("Class file not found at %s; falling back to numeric ids", CLASS_FILE)
        return []
    try:
        data = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
        classes = data.get("classes", [])
        if isinstance(classes, list):
            return [str(c) for c in classes]
        logger.warning("Class file %s missing 'classes' list; falling back to numeric ids", CLASS_FILE)
    except Exception as exc:
        logger.warning("Failed to load class names from %s: %s", CLASS_FILE, exc)
    return []

CLASS_NAMES = _load_class_names()


def resolve_label(cls_id: float) -> str:
    """Best-effort mapping from class id to label string."""
    try:
        idx = int(cls_id)
        if 0 <= idx < len(CLASS_NAMES):
            return CLASS_NAMES[idx]
    except (ValueError, TypeError):
        pass
    return str(cls_id)


def draw_detections(img: Image.Image, detections, out_path: Path):
    """Draw YOLO-style boxes + labels, then persist the annotated image."""
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    logger.debug("Rendering %d detections to %s", len(detections), out_path)
    for det in detections:
        box = det.get("box", {})
        x1, y1, x2, y2 = box.get("x1", 0), box.get("y1", 0), box.get("x2", 0), box.get("y2", 0)
        score = det.get("score", 0)
        cls = det.get("class_id", -1)
        label_text = resolve_label(cls)
        logger.debug(
            "Box (%s, %s, %s, %s) cls=%s score=%.3f",
            x1,
            y1,
            x2,
            y2,
            cls,
            score,
        )
        draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=2)
        label = f"{label_text}:{score:.2f}"
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        # Paint a small background rectangle to keep text readable over any image color.
        draw.rectangle([(x1, y1 - th - 4), (x1 + tw + 6, y1)], fill=(0, 255, 0))
        draw.text((x1 + 3, y1 - th - 2), label, fill=(0, 0, 0), font=font)

    img.save(out_path)
    return out_path


def main():
    """CLI entry point: upload an image, then annotate the response locally."""
    ap = argparse.ArgumentParser(description="Send an image to the WebGPU-backed REST service and draw detections.")
    ap.add_argument("image", type=Path, help="Path to input image")
    ap.add_argument("--url", default=DEFAULT_URL, help="Detect endpoint URL (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=None, help="Output image path (default: <input>_det.jpg)")
    ap.add_argument("--ca-cert", type=Path, default=None, help="Custom CA certificate bundle for HTTPS verification")
    ap.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification (NOT recommended)")
    args = ap.parse_args()

    if not args.image.exists():
        raise SystemExit(f"File not found: {args.image}")

    logger.debug("Preparing request for %s via %s", args.image, args.url)
    try:
        payload_size = args.image.stat().st_size
    except OSError:
        payload_size = -1
    logger.debug("Image payload size: %d bytes", payload_size)

    if args.ca_cert and not args.ca_cert.exists():
        raise SystemExit(f"CA certificate not found: {args.ca_cert}")
    verify_param = True
    if args.ca_cert:
        verify_param = str(args.ca_cert)
        logger.debug("Using custom CA bundle: %s", args.ca_cert)
    elif args.insecure:
        verify_param = False
        logger.warning("TLS verification disabled (--insecure); this is not recommended.")

    # Stream the bytes over multipart/form-data so FastAPI receives an UploadFile.
    with args.image.open("rb") as f:
        files = {"image": (args.image.name, f, "image/jpeg")}
        r = requests.post(args.url, files=files, timeout=60, verify=verify_param)
    r.raise_for_status()
    logger.debug("Received response status %s", r.status_code)

    resp = r.json()
    detections = resp.get("detections", [])
    logger.debug("Server returned %d detections", len(detections))

    img = Image.open(args.image).convert("RGB")
    out_path = args.out or args.image.with_name(args.image.stem + "_det.jpg")
    draw_detections(img, detections, out_path)
    logger.debug("Saved annotated image to %s", out_path)
    print(json.dumps({"saved": str(out_path), "num_detections": len(detections)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
