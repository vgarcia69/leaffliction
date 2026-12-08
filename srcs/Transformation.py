#!/usr/bin/env python3
"""Apply image transformations (PlantCV) to analyze leaf images.

With an image, its transformations are displayed. With a directory, the
transformations of every image it contains are saved in the -dst
directory.
"""

import sys
import argparse
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from plantcv import plantcv as pcv
from utils.display import (print_error, print_success,
                           ArgumentParser)
from utils.dataset import (IMAGE_EXTENSIONS)

pcv.params.debug = None

ADAPTIVE_KSIZE = 25
ADAPTIVE_OFFSET = 5
BLUR_KSIZE = (3, 3)
FILL_SIZE = 200
ROI_MARGIN = 5
LANDMARK_RADIUS = 3
LANDMARK_THICKNESS = -1


def gaussian_blur(img, leaf_mask):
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


def mask_img(img, leaf_mask):
    """Return img with the background (outside leaf_mask) set to white."""

    return (pcv.apply_mask(img, leaf_mask, "white"))


def roi_img(img, leaf_mask):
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


def analyze_img(img, leaf_mask):
    """Return img annotated with the shape analysis of the leaf.

    pcv.analyze.size draws the contour (blue), the width, height, longest
    path and center of mass (magenta) of the object labeled "leaf". The
    measurements (area, perimeter, solidity...) are stored in
    pcv.outputs.
    """

    return (pcv.analyze.size(img, leaf_mask, label="leaf"))


def pseudolandmarks(img, leaf_mask):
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
        cv2.circle(cpy_img, (int(x), int(y)), LANDMARK_RADIUS, (255, 0, 0), LANDMARK_THICKNESS)
        x, y = b[0]
        cv2.circle(cpy_img, (int(x), int(y)), LANDMARK_RADIUS, (255, 0, 255), LANDMARK_THICKNESS)
        x, y = c[0]
        cv2.circle(cpy_img, (int(x), int(y)), LANDMARK_RADIUS, (0, 165, 255), LANDMARK_THICKNESS)

    return cpy_img


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments and check the paths.

    src is either an image (.jpg, .jpeg or .png) or a directory of images.
    -dst is required with a directory and refused with an image. Exit with
    an error if a path is invalid.
    """

    parser = ArgumentParser(
        description="Apply image transformations (Gaussian blur, mask, ROI,\n"
                    "object analysis, pseudolandmarks, color histogram) to\n"
                    "leaf images to highlight their features. An image is\n"
                    "displayed; the images of a directory are saved in "
                    "-dst.",
        epilog='examples:\n'
               '  ./srcs/Transformation.py '
               '"data/Apple/Apple_healthy/image (1).JPG"\n'
               '  ./srcs/Transformation.py data/Apple/Apple_healthy '
               '-dst transformed_directory',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("src",
                        help="image to transform (.jpg, .jpeg or .png), "
                             "or directory of images to transform")
    parser.add_argument("-dst",
                        help="directory where the transformed images are "
                             "saved (required when src is a directory, "
                             "created if missing)")
    # parser.add_argument("-mask",
    #                     help="only apply the mask transformation")
    args = parser.parse_args()

    source_path = Path(args.src)
    if not source_path.exists():
        print_error(f"'{source_path}': no such file or directory.")
        sys.exit(1)
    if not source_path.is_file() and args.dst is None:
        print_error(f"'{source_path}' is a directory: -dst is required to "
                    "save the transformed images.")
        sys.exit(1)
    if source_path.is_file():
        if args.dst:
            print_error(f"'{source_path}' is an image: -dst is only used "
                        "with a source directory (an image is displayed, "
                        "not saved).")
            sys.exit(1)
        if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            print_error(f"'{source_path}' is not an image (accepted "
                        "extensions: "
                        f"{', '.join(sorted(IMAGE_EXTENSIONS))}).")
            sys.exit(1)
    if args.dst:
        dst_path = Path(args.dst)
        if dst_path.exists() and not dst_path.is_dir():
            print_error(f"-dst '{dst_path}' is a file, expected a "
                        "directory.")
            sys.exit(1)

    return args


TRANSFORMATIONS = {
    "Blur": gaussian_blur,
    "Mask": mask_img,
    "Roi": roi_img,
    "Analyze": analyze_img,
    "Pseudolandmarks": pseudolandmarks
}


def display_img(images: dict) -> None:
    """Show the images of {name: image} in a grid, titled with their name.

    Color images are in BGR (OpenCV) and converted to RGB for matplotlib.
    Grayscale images (masks) are shown in gray on a fixed 0-255 scale.
    Block until the window is closed; exit with code 130 on Ctrl+C.
    """

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 5))

    flat_axes = axes.flatten()

    for ax, (name, img) in zip(flat_axes, images.items()):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        ax.set_title(name, fontsize=15, fontweight='bold')
        ax.axis('off')
    for ax in flat_axes[len(images):]:
        ax.remove()
    plt.tight_layout()
    try:
        plt.show()
    except KeyboardInterrupt:
        print("\nImage display closed.")
        sys.exit(130)


def get_leaf_mask(img):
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


def main():
    """Read the image, compute its leaf mask and its transformations."""

    args = parse_args()
    img, path, name = pcv.readimage(args.src)
    images = {}
    # pcv.visualize.colorspaces(img)
    leaf_mask = get_leaf_mask(img)
    images["Original"] = img
    images["Blur"] = TRANSFORMATIONS["Blur"](img, leaf_mask)
    images["Mask"] = TRANSFORMATIONS["Mask"](img, leaf_mask)
    images["Roi"] = TRANSFORMATIONS["Roi"](img, leaf_mask)
    images["Analyze"] = TRANSFORMATIONS["Analyze"](img, leaf_mask)
    images["Pseudolandmarks"] = TRANSFORMATIONS["Pseudolandmarks"](img, leaf_mask)
    display_img(images)
    print_success("Ok")


if __name__ == "__main__":
    main()
