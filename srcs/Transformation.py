#!/usr/bin/env python3
"""Apply image transformations (PlantCV) to analyze leaf images.

With an image, its transformations are displayed. With a directory, the
transformations of every image it contains are saved in the -dst
directory.
"""

import sys
import shutil
import argparse
import cv2
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from plantcv import plantcv as pcv
from utils.display import (print_error, print_success,
                           print_warning, ArgumentParser,
                           color, COLOR)
from utils.dataset import (IMAGE_EXTENSIONS)

pcv.params.debug = None

ADAPTIVE_KSIZE = 25
ADAPTIVE_OFFSET = 5
BLUR_KSIZE = (3, 3)
FILL_SIZE = 200
ROI_MARGIN = 5
LANDMARK_RADIUS = 3
LANDMARK_THICKNESS = -1
BAR_WIDTH = 30

MASK = [
    "blur",
    "mask",
    "roi",
    "analyze",
    "pseudolandmarks",
    "histogram"
]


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


def plot_color_histogram(img, leaf_mask, name, leaf_pixels):
    """Plot the color histogram of the leaf in its own window.

    For each channel of CHANNELS (BGR, HSV and LAB), count the pixels of
    each value (0 to 255) inside leaf_mask only, as a percentage of the
    leaf_pixels pixels of the leaf. The 9 curves share one graph titled
    with the image name. Hue only goes up to 179 in OpenCV.
    Block until the window is closed; exit with code 130 on Ctrl+C.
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

    try:
        plt.show()
    except KeyboardInterrupt:
        print("\n Histogram display closed.")
        sys.exit(130)


def save_color_histogram(img, leaf_mask, name, leaf_pixels, output) -> None:
    """Save the color histogram of the leaf to the output file.

    Same graph as plot_color_histogram, titled with name, but written to
    output instead of being displayed. The figure is always closed, to
    free its memory when many images are processed. A write failure is
    reported with an error message, without stopping the program.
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

    try:
        fig.savefig(output, dpi=150)
        plt.close(fig)
    except PermissionError:
        plt.close(fig)
        print_error(f"no write permission on '{output}'.")
    except OSError as error:
        plt.close(fig)
        print_error(f"could not save figure: {error}.")


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments and check the paths.

    src is either an image (.jpg, .jpeg or .png) or a directory of images.
    -dst is required with a directory and refused with an image. -mask
    must be a name of MASK. Exit with an error if a path or the mask is
    invalid.
    """

    parser = ArgumentParser(
        description="Apply image transformations (Gaussian blur, mask, ROI,\n"
                    "object analysis, pseudolandmarks, color histogram) to\n"
                    "leaf images to highlight their features. An image is\n"
                    "displayed; the images of a directory (and of its\n"
                    "subdirectories) are saved in -dst, with the same tree.",
        epilog='examples:\n'
               '  ./srcs/Transformation.py '
               '"data/Apple/Apple_healthy/image (1).JPG"\n'
               '  ./srcs/Transformation.py data/Apple/Apple_healthy '
               '-dst transformed_directory\n'
               '  ./srcs/Transformation.py data/Apple '
               '-dst transformed_directory -mask mask',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("src",
                        help="image to transform (.jpg, .jpeg or .png), "
                             "or directory of images to transform")
    parser.add_argument("-dst",
                        help="directory where the transformed images are "
                             "saved (required when src is a directory, "
                             "created if missing)")
    parser.add_argument("-mask",
                        metavar="NAME",
                        help="only apply this transformation, one of: "
                             f"{', '.join(MASK)} (default: all)")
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
    if args.mask is not None and args.mask not in MASK:
        print_error(f"invalid mask '{args.mask}'"
                    f" (expected: {', '.join(MASK)}).")
        sys.exit(1)
    return args


TRANSFORMATIONS = {
    "blur": gaussian_blur,
    "mask": mask_img,
    "roi": roi_img,
    "analyze": analyze_img,
    "pseudolandmarks": pseudolandmarks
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


def transform_image(src: str, mask) -> None:
    """Display the transformations of the image src.

    Show the original image and its transformations in one window, then
    the color histogram in a second one. With mask (a name of MASK), only
    that transformation is shown. Exit with an error if no leaf is
    detected.
    """

    img, path, name = pcv.readimage(src)
    images = {}
    leaf_mask = get_leaf_mask(img)
    leaf_pixels = np.count_nonzero(leaf_mask)
    if leaf_pixels == 0:
        print_error(f"no leaf detected in '{src}'.")
        sys.exit(1)

    images["Original"] = img
    for (name, function) in TRANSFORMATIONS.items():
        if mask is None or mask == name:
            images[name] = function(img, leaf_mask)

    display_img(images)
    if mask is None or mask == "histogram":
        plot_color_histogram(img, leaf_mask, name, leaf_pixels)


def save_images(images, dst, source_path) -> None:
    """Save each transformed image of images in the dst directory.

    images maps a transformation name to its image; "Original" is not
    saved since it is already in the source. Each file is named
    <stem>_<name><suffix> after source_path. Exit with an error if a file
    cannot be written.
    """

    source = Path(source_path)
    output_dir = Path(dst)
    for name, image in images.items():
        if name != "Original":
            output_path = (output_dir /
                           f"{source.stem}_{name}{source.suffix}")
            success = cv2.imwrite(output_path, image)
            pcv.outputs.clear()
            if not success:
                print_error(f"could not write '{output_path}' (check that "
                            "the directory is writable).")
                sys.exit(1)


def transform_directory(src: str, dst: str, mask) -> None:
    """Save the transformations of every image found under src in dst.

    Images are searched in src and all its subdirectories; the tree is
    rebuilt in dst (src/Apple_scab/x.JPG gives dst/Apple_scab/x_mask.JPG).
    With mask (a name of MASK), only that transformation is saved;
    otherwise all of them, histogram included. Images without a detected
    leaf are skipped with a warning. A progress bar is shown in a
    terminal, then a summary. Exit with an error if src has no image.
    """

    source = Path(src)
    dest = Path(dst)

    image_paths = [path for path in Path(source).rglob("*")
                   if path.is_file() and path.suffix.lower()
                   in IMAGE_EXTENSIONS]
    total = len(image_paths)
    if total == 0:
        print_error(f"no image found in '{source}' or its subdirectories "
                    "(accepted extensions: "
                    f"{', '.join(sorted(IMAGE_EXTENSIONS))}).")
        sys.exit(1)

    selected = [name for name in MASK if mask == name or mask is None]

    images_per_dir = {}
    for i, image_path in enumerate(image_paths, start=1):
        output_dir = dest / image_path.relative_to(source).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        img, _, _ = pcv.readimage(image_path)
        images = {}
        leaf_mask = get_leaf_mask(img)
        leaf_pixels = np.count_nonzero(leaf_mask)
        if leaf_pixels == 0:
            if sys.stdout.isatty():
                print()
            print_warning(f"skip '{image_path}' no leaf detected.")
            continue
        images["Original"] = img
        for (name, function) in TRANSFORMATIONS.items():
            if name in selected:
                images[name] = function(img, leaf_mask)

        save_images(images, output_dir, image_path)
        destination = Path(output_dir)
        source_img = Path(image_path)
        if "histogram" in selected:
            output = Path(destination /
                          f"{source_img.stem}_histogram"
                          f"{source_img.suffix}")
            save_color_histogram(img, leaf_mask, image_path.name,
                                 leaf_pixels, output)

        images_per_dir[output_dir] = images_per_dir.get(output_dir, 0) + 1
        if sys.stdout.isatty():
            filled = round(BAR_WIDTH * i / total)
            bar = "█" * filled + "░" * (BAR_WIDTH - filled)
            share = 100 * i / total
            counter = f"{i}/{total}"
            room = (shutil.get_terminal_size().columns - 1
                    - len(f"Transforming {bar} {share:5.1f} % {counter} "))
            label = str(image_path.relative_to(source))
            if len(label) > room:
                label = "…" + label[-(room - 1):] if room > 1 else ""
            print(f"\r\033[KTransforming {color(bar, COLOR['GREEN'])} "
                  f"{share:5.1f} % "
                  f"{color(counter, COLOR['DIM'])} "
                  f"{label}",
                  end="", flush=True)

    if sys.stdout.isatty():
        print()
    transformed = sum(images_per_dir.values())
    skipped = total - transformed
    summary = (f"{transformed} images transformed: "
               f"{len(selected) * transformed} variants saved in "
               f"'{dest}' ({len(images_per_dir)} directories)")
    if skipped:
        summary += f", {skipped} skipped (no leaf detected)"
    print_success(f"{summary}.")


def main():
    """Read the image, compute its leaf mask and its transformations."""

    args = parse_args()
    if Path(args.src).is_dir():
        transform_directory(args.src, args.dst, args.mask)
    else:
        transform_image(args.src, args.mask)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTransformation canceled.")
        sys.exit(130)
