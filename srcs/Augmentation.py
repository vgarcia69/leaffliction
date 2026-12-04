#!/usr/bin/env python3
"""Create augmented variants of a leaf image.

Each variant (Flip, Rotate, Crop...) is displayed next to the original
image and saved in the same directory, named after the original file
followed by the name of the augmentation:

    image (1).JPG  ->  image (1)_Flip.JPG, image (1)_Rotate.JPG, ...
"""

import sys
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from utils.display import (print_error, print_success,
                           ArgumentParser)
from utils.dataset import (IMAGE_EXTENSIONS, get_class_names,
                           count_images_per_class)

CROP_MARGIN = 0.1
SHEAR_RANGE = (0.2, 0.4)
SKEW_RANGE = (0.0, 0.25)
ROTATE_RANGE = (15, 45)
DISTORTION_AMPLITUDE = 7
DISTORTION_PERIOD = 64


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments and check the image path.

    Exit with an error if the path does not exist, is not a file or does
    not have an image extension (see IMAGE_EXTENSIONS).
    """

    parser = ArgumentParser(
        description="Create augmented variants of a leaf image (Flip, "
                    "Rotate, Crop...), display them next to the original "
                    "and save them in the directory of the image.",
        epilog='example: ./srcs/Augmentation.py '
               '"data/Apple/Apple_healthy/image (1).JPG"'
    )
    parser.add_argument("image",
                        help="path of the image to augment "
                             "(.jpg, .jpeg or .png)")
    parser.add_argument("--seed", type=int,
                        help="",
                        default=None)
    args = parser.parse_args()

    img_file = Path(args.image)
    if not img_file.exists():
        print_error(f"'{img_file}': no such file or directory.")
        sys.exit(1)
    if not img_file.is_file():
        print_error(f"'{img_file}' is a directory, expected an image file.")
        sys.exit(1)
    if not img_file.suffix.lower() in IMAGE_EXTENSIONS:
        print_error(f"'{img_file}' is not an image (accepted extensions: "
                    f"{', '.join(sorted(IMAGE_EXTENSIONS))}).")
        sys.exit(1)
    return args


def flip_img(img, rng):
    """Return img flipped upside down (mirror on the horizontal axis)."""

    return cv2.flip(img, 0)


def rotate_img(img, rng):
    """Return img rotated by 90 degrees clockwise.

    Width and height are swapped, so the size is kept only for square
    images.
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


def skew_img(img, rng):
    """Return img with a perspective effect, as if seen at an angle.

    The left side is moved away: its corners get closer vertically by
    SKEW_FACTOR of the height. The empty areas are filled in black.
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

def shear_img(img, rng):
    """Return img sheared: each row shifted sideways, like a parallelogram."""

    height, width = img.shape[:2]
    factor = rng.uniform(*SHEAR_RANGE)
    sign = rng.choice([-1 , 1])
    factor = factor * sign
    scale = 1 / (1 + np.abs(factor))
    cx = width / 2
    cy = height / 2
    tx = cx * (1 - scale) - scale * factor * cy
    ty = cy * (1 - scale)
    matrix = np.array(
        [[scale, scale * factor, tx],
         [0, scale, ty]
        ], dtype=np.float32)
    return cv2.warpAffine(img, matrix, (width, height),
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))


def crop_img(img, rng):
    """Return the center of img, zoomed back to the original size.

    CROP_MARGIN of the width and of the height is cut on each side, then
    the remaining area is resized to the size of img.
    """

    height, width = img.shape[:2]
    margin_x = int(width * CROP_MARGIN)
    margin_y = int(height * CROP_MARGIN)
    cropped = img[margin_y : height - margin_y, margin_x : width - margin_x]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_CUBIC)


def distortion_img(img, rng):
    """Return img locally deformed (e.g. a wave effect)."""

    height, width = img.shape[:2]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32),
                       np.arange(height, dtype=np.float32))
    map_x = x + DISTORTION_AMPLITUDE * np.sin(2 * np.pi * y / DISTORTION_PERIOD)
    map_y = y
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(255, 255, 255))


def display_img(images: dict) -> None:
    """Show the images of {name: image} in a grid, titled with their name.

    The images are in BGR (OpenCV) and converted to RGB for matplotlib.
    Block until the window is closed; exit with code 130 on Ctrl+C.
    """

    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(18, 5))

    flat_axes = axes.flatten()

    for ax, (name, img) in zip(flat_axes, images.items()):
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


def save_images(images, source_path) -> None:
    """Save each variant next to the source image, except "Original".

    A variant is saved as <stem>_<name><suffix>, e.g. image (1)_Flip.JPG.
    Exit with an error if an image cannot be written.
    """

    source = Path(source_path)
    for name, image in images.items():
        if name != "Original":
            out_put_path = source.parent / f"{source.stem}_{name}{source.suffix}"
            success = cv2.imwrite(out_put_path, image)
            if not success:
                print_error(f"could not write '{out_put_path}' (check that "
                            "the directory is writable).")
                sys.exit(1)

    print_success(f"{len(images) - 1} variants saved in '{source.parent}'.")


def main():
    """Read the image, create its variants, then save and display them."""

    args = parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        print_error(f"'{args.image}' cannot be read as an image "
                    "(corrupted or unsupported file).")
        sys.exit(1)

    rng = np.random.default_rng(args.seed)
    images = {}
    images["Original"] = image
    images["Flip"] = flip_img(image, rng)
    images["Rotate"] = rotate_img(image, rng)
    images["Crop"] = crop_img(image, rng)
    images["Shear"] = shear_img(image, rng)
    images["Skew"] = skew_img(image, rng)
    images["Distortion"] = distortion_img(image, rng)
    save_images(images, args.image)
    display_img(images)


if __name__ == "__main__":
    main()
