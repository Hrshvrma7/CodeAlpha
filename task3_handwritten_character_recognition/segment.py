"""
segment.py
----------
Splits an image containing MULTIPLE handwritten characters (e.g. "11", "cat")
into a list of individual character images, each preprocessed to look like a
single MNIST/EMNIST-style sample (centered, padded, 28x28).

This lets the existing single-character CharCNN handle multi-character input
by classifying each segment separately, rather than squashing everything
into one 28x28 image (which was the bug you hit: "11" got misread as "D").

Approach: connected-component labeling. Each disconnected blob of ink is
assumed to be one character. This works well for printed/block handwriting
with clear gaps between characters. It does NOT handle cursive/joined
handwriting (that needs the CRNN approach discussed separately) or
characters made of multiple disconnected strokes (e.g. lowercase 'i' with
a separated dot) -- see the notes at the bottom of this file.
"""

from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


def _otsu_threshold(arr: np.ndarray) -> int:

    hist, _ = np.histogram(arr, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = arr.size

    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b, best_var, best_t = 0.0, 0.0, 0.0, 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        mean_b = sum_b / w_b
        mean_f = (sum_total - sum_b) / w_f
        between_class_var = w_b * w_f * (mean_b - mean_f) ** 2
        if between_class_var > best_var:
            best_var, best_t = between_class_var, t
    return best_t


def _binarize(img: Image.Image, invert_if_light_bg: bool = True) -> np.ndarray:

    img = img.convert("L")
    arr = np.array(img).astype(np.uint8)

    if invert_if_light_bg:
        threshold = _otsu_threshold(arr)
        bright_fraction = (arr > threshold).mean()
        if bright_fraction > 0.5:
            # Background is the brighter, majority class -> flip so ink is bright,
            # matching MNIST/EMNIST convention, and keep the mask consistent.
            arr = 255 - arr
            threshold = 255 - threshold
        binary = arr > threshold
    else:
        # Canvas mode: colors are already a known, clean convention
        # (white ink on black background) -- no photo artifacts to worry about.
        binary = arr > 30

    return binary, arr


def _pad_to_square_and_resize(crop: np.ndarray, size: int = 28, margin_ratio: float = 0.25) -> Image.Image:

    h, w = crop.shape
    side = max(h, w)
    margin = int(side * margin_ratio)
    canvas_side = side + 2 * margin

    canvas = np.zeros((canvas_side, canvas_side), dtype=np.uint8)
    y_off = (canvas_side - h) // 2
    x_off = (canvas_side - w) // 2
    canvas[y_off:y_off + h, x_off:x_off + w] = crop

    img = Image.fromarray(canvas)
    return img.resize((size, size), Image.LANCZOS)


def segment_characters(
    img: Image.Image,
    invert_if_light_bg: bool = True,
    min_area_fraction: float = 0.0004,
    max_span_fraction: float = 0.92,
    closing_iterations: int = 2,
) -> List[Image.Image]:

    binary, gray = _binarize(img, invert_if_light_bg)

    if not binary.any():
        return []

    img_h, img_w = binary.shape
    total_pixels = img_h * img_w
    min_area = max(15, int(total_pixels * min_area_fraction))

    # Morphological closing bridges small gaps within a single stroke (e.g. a
    # thin curve like 'S' that photo noise/anti-aliasing broke into pieces),
    # without merging genuinely separate characters that have real gaps
    # between them.
    structure = np.ones((3, 3), dtype=int)
    closed = ndimage.binary_closing(binary, structure=structure, iterations=closing_iterations)

    labeled, num_features = ndimage.label(closed, structure=structure)
    pixel_counts = ndimage.sum(closed, labeled, range(1, num_features + 1))
    slices = ndimage.find_objects(labeled)

    boxes: List[Tuple[int, int, int, int]] = []  # (x_min, y_min, x_max, y_max)
    for idx, (slice_y, slice_x) in enumerate(slices):
        if slice_y is None:
            continue

        if pixel_counts[idx] < min_area:
            continue  # too few actual ink pixels -- noise speck

        box_w = slice_x.stop - slice_x.start
        box_h = slice_y.stop - slice_y.start
        if box_w > max_span_fraction * img_w and box_h > max_span_fraction * img_h:
            continue  # spans almost the entire image -- a border/frame artifact, not a character

        boxes.append((slice_x.start, slice_y.start, slice_x.stop, slice_y.stop))

    if not boxes:
        return []

    # Sort left-to-right by horizontal position, so "11" reads as [first, second]
    boxes.sort(key=lambda b: b[0])

    crops = []
    for x_min, y_min, x_max, y_max in boxes:
        crop = gray[y_min:y_max, x_min:x_max]
        crops.append(_pad_to_square_and_resize(crop))

    return crops
