#!/usr/bin/env python3
"""Create augmented variants of a leaf image.

Each variant (Flip, Rotate, Crop...) uses random parameters (see the
*_RANGE constants and --seed). It is displayed next to the original
image and saved in the same directory, named after the original file
followed by the name of the augmentation:

    image (1).JPG  ->  image (1)_Flip.JPG, image (1)_Rotate.JPG, ...
"""

import sys
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
import shutil
from pathlib import Path
from utils.display import (print_error, print_success,
                           ArgumentParser)
from utils.dataset import (IMAGE_EXTENSIONS, get_class_names,
                           count_images_per_class)

CROP_RANGE = (0.7, 0.9)
SHEAR_RANGE = (0.2, 0.4)
SKEW_RANGE = (0.0, 0.25)
ROTATE_RANGE = (15, 45)
FLIP_RANGE = (-1, 0, 1)
DISTORTION_AMPLITUDE_RANGE = (4, 10)
DISTORTION_PERIOD_RANGE = (40, 100)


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
                        help="seed of the random generator, to get the "
                             "same variants again (default: random)",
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
    """Return img mirrored at random: vertically, horizontally or both.

    The flip code given to cv2.flip is drawn from FLIP_RANGE: 0 flips
    upside down, 1 left to right, -1 both (same as a 180 degree rotation).
    """

    direction = rng.choice(FLIP_RANGE)
    return cv2.flip(img, direction)


def rotate_img(img, rng):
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


def skew_img(img, rng):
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


def shear_img(img, rng):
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


def crop_img(img, rng):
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


def distortion_img(img, rng):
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
            output_path = (source.parent /
                           f"{source.stem}_{name}{source.suffix}")
            success = cv2.imwrite(output_path, image)
            if not success:
                print_error(f"could not write '{output_path}' (check that "
                            "the directory is writable).")
                sys.exit(1)

    print_success(f"{len(images) - 1} variants saved in '{source.parent}'.")


TRANSFORMATIONS = {
    "Flip": flip_img,
    "Rotate": rotate_img,
    "Crop": crop_img,
    "Shear": shear_img,
    "Skew": skew_img,
    "Distortion": distortion_img
}

TRANSFORMATION_NAMES = list(TRANSFORMATIONS)


def balance_dataset(source_dir, output_dir, rng):
    """Copy a plant directory into output_dir and balance its classes.

    The classes of source_dir (e.g. data/Apple) are copied, without the
    .DS_Store files, to <output_dir>/<plant name> (e.g.
    augmented_directory/Apple), which is deleted first if it exists.
    Every class is then filled up to the size of the largest one with
    augmented images: each one is a random original of the class with a
    random transformation of TRANSFORMATIONS, saved as
    <stem>_<transformation>_<number><suffix>, e.g. image (12)_Rotate_37.JPG.

    Only the originals of source_dir are augmented; source_dir is never
    modified. rng is the numpy random generator used for every draw.
    Exit with an error if an image cannot be written.
    """

    source = Path(source_dir)
    plant_output_dir = Path(output_dir) / source.resolve().name
    if plant_output_dir.exists():
        shutil.rmtree(plant_output_dir)
    shutil.copytree(source_dir, plant_output_dir,
                    ignore=shutil.ignore_patterns(".DS_Store"))
    class_names = get_class_names(source_dir)
    class_counts = count_images_per_class(source_dir, class_names)
    target = max(class_counts.values())

    for class_name in class_counts:
        deficit = target - class_counts[class_name]
        if deficit == 0:
            continue
        class_dir = source / class_name
        image_paths = []
        for child in class_dir.iterdir():
            if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(child)
        for i in range(deficit):
            pick = rng.integers(len(image_paths))
            source_path = image_paths[pick]
            transfo_name = rng.choice(TRANSFORMATION_NAMES)
            image = cv2.imread(source_path)
            augmented = TRANSFORMATIONS[transfo_name](image, rng)
            output_path = (plant_output_dir / class_name /
                           f"{source_path.stem}_{transfo_name}_{i}"
                           f"{source_path.suffix}")
            success = cv2.imwrite(output_path, augmented)
            if not success:
                print_error(f"could not write '{output_path}' (check that "
                            "the directory is writable).")
                sys.exit(1)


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
    images["Flip"] = TRANSFORMATIONS["Flip"](image, rng)
    images["Rotate"] = TRANSFORMATIONS["Rotate"](image, rng)
    images["Crop"] = TRANSFORMATIONS["Crop"](image, rng)
    images["Shear"] = TRANSFORMATIONS["Shear"](image, rng)
    images["Skew"] = TRANSFORMATIONS["Skew"](image, rng)
    images["Distortion"] = TRANSFORMATIONS["Distortion"](image, rng)
    # save_images(images, args.image)
    # display_img(images)
    balance_dataset("data/Grape", "augmented_directory", rng)


if __name__ == "__main__":
    main()
