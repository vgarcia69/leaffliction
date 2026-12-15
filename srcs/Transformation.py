#!/usr/bin/env python3
"""Apply image transformations (PlantCV) to analyze leaf images.

With an image, its transformations are displayed. With a directory, the
transformations of every image it contains are saved in the -dst
directory.
"""

import sys
import argparse
from pathlib import Path
from utils.display import (print_error, print_success,
                           print_warning, ArgumentParser,
                           print_progress)
from utils.dataset import (IMAGE_EXTENSIONS, list_images)
from core.transformation import Transformation
from core.transformations import MASK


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


def transform_image(src: str, mask: str | None) -> None:
    """Display the transformations of the image src.

    Show the original image and its transformations in one window, then
    the color histogram in a second one. With mask (a name of MASK), only
    that transformation is shown. Raise ValueError if src cannot be read
    as an image or if no leaf is detected.
    """

    transform = Transformation(mask)
    transform.transform(src)
    transform.display()


def print_summary(images_per_dir: dict[Path, int], total: int,
                  saved: int, dest: Path) -> None:
    """Print how many images were transformed, saved and skipped.

    images_per_dir maps each output directory to its number of
    transformed images, total is the number of images found, and saved the
    number of files written in dest.
    """

    transformed = sum(images_per_dir.values())
    skipped = total - transformed
    summary = (f"{transformed} images transformed: "
               f"{saved} variants saved in "
               f"'{dest}' ({len(images_per_dir)} directories)")
    if skipped:
        summary += f", {skipped} skipped"
    print_success(f"{summary}.")


def transform_directory(src: str, dst: str, mask: str | None) -> None:
    """Save the transformations of every image found under src in dst.

    Images are searched in src and all its subdirectories; the tree is
    rebuilt in dst (src/Apple_scab/x.JPG gives dst/Apple_scab/x_mask.JPG).
    With mask (a name of MASK), only that transformation is saved;
    otherwise all of them, histogram included. Images that cannot be read
    or without a detected leaf are skipped with a warning. A progress bar
    is shown in a terminal, then a summary. Exit with an error if src has
    no image; raise OSError if a file cannot be written.
    """

    source = Path(src)
    dest = Path(dst)

    image_paths = list_images(source, recursive=True)
    total = len(image_paths)
    if total == 0:
        print_error(f"no image found in '{source}' or its subdirectories "
                    "(accepted extensions: "
                    f"{', '.join(sorted(IMAGE_EXTENSIONS))}).")
        sys.exit(1)

    images_per_dir: dict[Path, int] = {}
    saved = 0
    transform = Transformation(mask)
    for i, image_path in enumerate(image_paths, start=1):
        output_dir = dest / image_path.relative_to(source).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            transform.transform(image_path)
        except ValueError as error:
            if sys.stdout.isatty():
                print()
            print_warning(str(error))
            continue
        count = transform.save(output_dir)
        saved += count

        images_per_dir[output_dir] = images_per_dir.get(output_dir, 0) + 1
        label = str(image_path.relative_to(source))
        print_progress(i, total, label)
    if sys.stdout.isatty():
        print()
    print_summary(images_per_dir, total, saved, dest)


def main() -> None:
    """Display the transformations of an image or save a directory's."""

    args = parse_args()
    if Path(args.src).is_dir():
        transform_directory(args.src, args.dst, args.mask)
    else:
        transform_image(args.src, args.mask)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print_error(str(error))
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by the user (Ctrl+C): "
              "transformation display stopped.")
        sys.exit(130)
