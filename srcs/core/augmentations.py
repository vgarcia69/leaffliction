"""Random image augmentations used to enlarge the dataset.

Each transformation takes a BGR image and a numpy random generator, and
returns a new image of the same size; the original is never modified.
TRANSFORMATIONS maps a name (e.g. "Flip") to its function.
"""

import cv2
import numpy as np

CROP_RANGE = (0.7, 0.9)
SHEAR_RANGE = (0.2, 0.4)
SKEW_RANGE = (0.0, 0.25)
ROTATE_RANGE = (15, 45)
FLIP_RANGE = (-1, 0, 1)
DISTORTION_AMPLITUDE_RANGE = (4, 10)
DISTORTION_PERIOD_RANGE = (40, 100)


def flip_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return img mirrored at random: vertically, horizontally or both.

    The flip code given to cv2.flip is drawn from FLIP_RANGE: 0 flips
    upside down, 1 left to right, -1 both (same as a 180 degree rotation).
    """

    direction = rng.choice(FLIP_RANGE)
    return cv2.flip(img, direction)


def rotate_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return img rotated around its center by a random angle.

    The angle is drawn in ROTATE_RANGE (degrees), clockwise or not. The
    image is scaled down so that it fits entirely in the frame (exact for
    square images); the empty corners are filled in white.
    """

    height, width = img.shape[:2]
    center = (width / 2, height / 2)
    deg = rng.uniform(*ROTATE_RANGE)
    sign = rng.choice([-1, 1])
    deg = deg * sign
    rad = np.deg2rad(deg)
    scale = 1 / (np.abs(np.cos(rad)) + np.abs(np.sin(rad)))
    matrix = cv2.getRotationMatrix2D(center, deg, scale)
    return cv2.warpAffine(img, matrix, (width, height),
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))


def crop_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a random area of img, zoomed back to the original size.

    The kept area has the same proportions as img, its size is a ratio
    drawn in CROP_RANGE and its position is random. It is then resized to
    the size of img.
    """

    height, width = img.shape[:2]
    ratio = rng.uniform(*CROP_RANGE)
    win_x = int(width * ratio)
    win_y = int(height * ratio)
    start_x = rng.integers(0, width - win_x + 1)
    start_y = rng.integers(0, height - win_y + 1)
    cropped = img[start_y: start_y + win_y, start_x: start_x + win_x]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_CUBIC)


def shear_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return img sheared: each row shifted sideways, like a parallelogram.

    The shear factor is drawn in SHEAR_RANGE, leaning left or right. The
    image is scaled down around its center so that it fits in the frame;
    the empty areas are filled in white.
    """

    height, width = img.shape[:2]
    factor = rng.uniform(*SHEAR_RANGE)
    sign = rng.choice([-1, 1])
    factor = factor * sign
    scale = 1 / (1 + np.abs(factor))
    cx = width / 2
    cy = height / 2
    tx = cx * (1 - scale) - scale * factor * cy
    ty = cy * (1 - scale)
    matrix = np.array(
        [
            [scale, scale * factor, tx],
            [0, scale, ty]
        ], dtype=np.float32)
    return cv2.warpAffine(img, matrix, (width, height),
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))


def skew_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return img with a perspective effect, as if seen at an angle.

    Each corner is moved towards the center by a random offset, drawn in
    SKEW_RANGE (fraction of the width / height) for each axis. Different
    offsets make some sides look farther away. Nothing leaves the frame;
    the empty areas are filled in white.
    """

    height, width = img.shape[:2]
    offset = rng.uniform(*SKEW_RANGE, size=(4, 2))
    offset_px = offset * [width, height]
    sign = np.array([
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1]
    ])
    src_corners = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)
    dst_corners = (src_corners + sign * offset_px).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src_corners, dst_corners)
    return cv2.warpPerspective(img, matrix, (width, height),
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(255, 255, 255))


def distortion_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return img deformed by a random sine wave.

    Either each row is shifted sideways (horizontal wave) or each column
    up or down (vertical wave). The amplitude (pixels), the period
    (pixels) and the phase of the wave are random; the edges are filled
    by repeating the border pixels.
    """

    height, width = img.shape[:2]
    amplitude = rng.uniform(*DISTORTION_AMPLITUDE_RANGE)
    period = rng.uniform(*DISTORTION_PERIOD_RANGE)
    phase = rng.uniform(0, 2 * np.pi)
    direction = rng.choice([True, False])
    x, y = np.meshgrid(np.arange(width, dtype=np.float32),
                       np.arange(height, dtype=np.float32))
    if direction:
        map_x = x + amplitude * np.sin(2 * np.pi * y / period + phase)
        map_y = y
    else:
        map_x = x
        map_y = y + amplitude * np.sin(2 * np.pi * x / period + phase)

    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


TRANSFORMATIONS = {
    "Flip": flip_img,
    "Rotate": rotate_img,
    "Crop": crop_img,
    "Shear": shear_img,
    "Skew": skew_img,
    "Distortion": distortion_img
}

TRANSFORMATION_NAMES = list(TRANSFORMATIONS)
