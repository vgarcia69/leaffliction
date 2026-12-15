"""PlantCV transformations used to analyze leaf images.

Each transformation takes a BGR image and the binary mask of its leaf
(see get_leaf_mask), and returns a new image; the original is never
modified. TRANSFORMATIONS maps a name (e.g. "blur") to its function.
MASK lists every name accepted by -mask: those of TRANSFORMATIONS, and
"histogram", which gives a figure instead of an image.
"""

import cv2
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from plantcv import plantcv as pcv

ADAPTIVE_KSIZE = 25
ADAPTIVE_OFFSET = 5
BLUR_KSIZE = (3, 3)
FILL_SIZE = 200
ROI_MARGIN = 5
LANDMARK_RADIUS = 3
LANDMARK_THICKNESS = -1

MASK = [
    "blur",
    "mask",
    "roi",
    "analyze",
    "pseudolandmarks",
    "histogram"
]

pcv.params.debug = None


def gaussian_blur(img: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """Return a blurred binary mask showing the texture of the leaf.

    An adaptive threshold on the lightness channel (LAB l) compares each
    pixel to its neighborhood (ADAPTIVE_KSIZE, ADAPTIVE_OFFSET): veins,
    spots and lesions, darker than the tissue around them, turn black.
    It is combined with leaf_mask so the background stays black, then
    blurred with a Gaussian kernel of size BLUR_KSIZE.
    """

    gray_l = pcv.rgb2gray_lab(img, 'l')

    mask_l = pcv.threshold.gaussian(
        gray_l,
        ADAPTIVE_KSIZE,
        ADAPTIVE_OFFSET,
        object_type="light"
    )
    mask = pcv.logical_and(leaf_mask, mask_l)
    blur = pcv.gaussian_blur(mask, BLUR_KSIZE)
    return blur


def mask_img(img: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """Return img with the background (outside leaf_mask) set to white."""

    return (pcv.apply_mask(img, leaf_mask, "white"))


def roi_img(img: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """Return img with the region of interest and the leaf found in it.

    The ROI is a rectangle covering img, ROI_MARGIN pixels from each
    edge. The objects of leaf_mask that touch it are kept (partial
    filter), painted in green on a copy of img, and the ROI is drawn in
    blue.
    """

    height, width = img.shape[:2]
    roi_h, roi_w = height - 2 * ROI_MARGIN, width - 2 * ROI_MARGIN
    roi = pcv.roi.rectangle(
        img,
        ROI_MARGIN,
        ROI_MARGIN,
        roi_h,
        roi_w
    )
    filter_roi = pcv.roi.filter(leaf_mask, roi, "partial")
    cpy_img = img.copy()
    cpy_img[filter_roi == 255] = (0, 255, 0)
    img_roi = cv2.rectangle(
        cpy_img,
        (ROI_MARGIN, ROI_MARGIN),
        (roi_w + ROI_MARGIN, roi_h + ROI_MARGIN),
        (255, 0, 0),
        2
    )
    return img_roi


def analyze_img(img: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """Return img annotated with the shape analysis of the leaf.

    pcv.analyze.size draws the contour (blue), the width, height, longest
    path and center of mass (magenta) of the object labeled "leaf". The
    measurements (area, perimeter, solidity...) are stored in
    pcv.outputs.
    """

    return (pcv.analyze.size(img, leaf_mask, label="leaf"))


def pseudolandmarks(img: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """Return img with the pseudolandmarks of the leaf drawn on a copy.

    pcv.homology.x_axis_pseudolandmarks splits the leaf into vertical
    slices and gives, for each one, a point on the top edge (blue), on
    the bottom edge (magenta) and in the middle (orange). Each point is
    drawn as a disc of radius LANDMARK_RADIUS.
    """

    top, bot, center = pcv.homology.x_axis_pseudolandmarks(img, leaf_mask)
    cpy_img = img.copy()
    for t, b, c in zip(top, bot, center):
        x, y = t[0]
        cv2.circle(
            cpy_img,
            (int(x), int(y)),
            LANDMARK_RADIUS,
            (255, 0, 0),
            LANDMARK_THICKNESS
        )
        x, y = b[0]
        cv2.circle(
            cpy_img,
            (int(x), int(y)),
            LANDMARK_RADIUS,
            (255, 0, 255),
            LANDMARK_THICKNESS
        )
        x, y = c[0]
        cv2.circle(
            cpy_img,
            (int(x), int(y)),
            LANDMARK_RADIUS,
            (0, 165, 255),
            LANDMARK_THICKNESS
        )

    return cpy_img


TRANSFORMATIONS = {
    "blur": gaussian_blur,
    "mask": mask_img,
    "roi": roi_img,
    "analyze": analyze_img,
    "pseudolandmarks": pseudolandmarks
}

CHANNELS = (
    ("blue", "BGR", 0, "blue"),
    ("green", "BGR", 1, "green"),
    ("red", "BGR", 2, "red"),
    ("hue", "HSV", 0, "purple"),
    ("saturation", "HSV", 1, "cyan"),
    ("value", "HSV", 2, "orange"),
    ("lightness", "LAB", 0, "gray"),
    ("green-magenta", "LAB", 1, "magenta"),
    ("blue-yellow", "LAB", 2, "yellow")
)


def get_leaf_mask(img: np.ndarray) -> np.ndarray:
    """Return the binary mask of the leaf (leaf in white, background black).

    The leaf is what is green (dark in LAB a) or yellow / brown (light in
    LAB b), so that lesions on the edge are not cut out; each channel is
    thresholded with Otsu. The holes inside the leaf are filled and the
    objects smaller than FILL_SIZE pixels are removed.
    """

    gray_a = pcv.rgb2gray_lab(img, 'a')
    gray_b = pcv.rgb2gray_lab(img, 'b')
    mask_a = pcv.threshold.otsu(gray_a, object_type="dark")
    mask_b = pcv.threshold.otsu(gray_b, object_type="light")
    mask = pcv.logical_or(mask_a, mask_b)
    fill_holes = pcv.fill_holes(mask)
    leaf_mask = pcv.fill(fill_holes, FILL_SIZE)
    return leaf_mask


def plot_color_histogram(img: np.ndarray, leaf_mask: np.ndarray,
                         name: str, leaf_pixels: int) -> Figure:
    """Return a figure with the color histogram of the leaf.

    For each channel of CHANNELS (BGR, HSV and LAB), count the pixels of
    each value (0 to 255) inside leaf_mask only, as a percentage of the
    leaf_pixels pixels of the leaf. The 9 curves share one graph titled
    with the image name. Hue only goes up to 179 in OpenCV.
    The caller displays or saves the figure, then closes it.
    """

    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    fig, ax = plt.subplots(figsize=(14, 8))

    for (label, color_space, index, coloration) in CHANNELS:
        current_img = img
        if color_space == "HSV":
            current_img = img_hsv
        elif color_space == "LAB":
            current_img = img_lab
        hist = (cv2.calcHist(
            [current_img],
            [index],
            leaf_mask,
            [256],
            [0, 256]
        ).flatten()) / leaf_pixels * 100
        ax.plot(hist, color=coloration, label=label)

    ax.legend()
    ax.set_ylabel("Proportion of pixels (%)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Pixel intensity", fontsize=14, fontweight='bold')
    fig.suptitle(f"Color histogram - {name}", fontsize=15, fontweight='bold')
    plt.tight_layout()
    return fig
