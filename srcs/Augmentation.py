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
from pathlib import Path
from utils.display import (print_error, print_success,
                           ArgumentParser)
from utils.dataset import (IMAGE_EXTENSIONS)
from core.augmentation import Augmentation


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
    if img_file.suffix.lower() not in IMAGE_EXTENSIONS:
        print_error(f"'{img_file}' is not an image (accepted extensions: "
                    f"{', '.join(sorted(IMAGE_EXTENSIONS))}).")
        sys.exit(1)
    return args


def main() -> None:
    """Read the image, create its variants, then save and display them."""

    args = parse_args()
    try:
        augmentation = Augmentation(args.seed)
        augmentation.augment(args.image)
        nb_save = augmentation.save()
        print_success(f"{nb_save} "
                      f"variants saved in '{Path(args.image).parent}'.")
        augmentation.display()
        # augmentation.balance_dataset("data/Grape", "augmented_directory")
    except (ValueError, OSError) as error:
        print_error(str(error))
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by the user (Ctrl+C): "
              "augmentation display stopped.")
        sys.exit(130)


if __name__ == "__main__":
    main()
