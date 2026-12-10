"""Count and show the image distribution of a plant directory."""

import matplotlib.pyplot as plt
from pathlib import Path
from utils.dataset import (IMAGE_EXTENSIONS, get_class_names,
                           count_images_per_class)
from utils.display import (color, COLOR)


BAR_WIDTH = 30


class Distribution:
    """Image count of each class of a plant directory.

    The counts are computed once, at creation, and sorted from the
    largest to the smallest class; they can then be printed as a table
    or shown as charts.
    """

    def __init__(self, directory: str):
        """Count the images of each class of directory.

        Raise FileNotFoundError, NotADirectoryError or ValueError if
        directory does not exist, is not a directory or has no class
        subdirectory, and ValueError if the classes contain no image.
        """

        self.plant_name = Path(directory).resolve().name
        class_names = get_class_names(directory)
        self.class_counts = self._sort_by_count(
            count_images_per_class(directory, class_names))
        self.total = sum(self.class_counts.values())
        if self.total == 0:
            raise ValueError(
                f"no image found in the classes of '{self.plant_name}' "
                f"(accepted extensions: "
                f"{', '.join(sorted(IMAGE_EXTENSIONS))})."
            )

    def _sort_by_count(self, class_counts: dict[str, int]) -> dict[str, int]:
        """Return class_counts sorted from the largest to the smallest."""

        return dict(sorted(class_counts.items(),
                           key=lambda item: item[1], reverse=True))

    def print_table(self) -> None:
        """Print a table of the classes: image count, share and a text bar.

        The bar of the largest class is BAR_WIDTH characters long; the
        others are scaled to it.
        """

        largest = max(self.class_counts.values())
        name_width = max(len(name) for name in self.class_counts)
        count_width = len(str(largest))

        print(color(self.plant_name, COLOR["BOLD"]),
              color(f"· {len(self.class_counts)} classes, {self.total} images",
                    COLOR["DIM"]))
        print()
        for name, count in self.class_counts.items():
            share = 100 * count / self.total
            bar = "█" * round(BAR_WIDTH * count / largest)
            print(f"  {name:<{name_width}}  {count:>{count_width}}  "
                  f"{color(f'{share:5.1f} %', COLOR['DIM'])}  "
                  f"{color(bar, COLOR['GREEN'])}")
        print()

    def plot(self) -> None:
        """Show a pie chart and a bar chart of class_counts side by side.

        Each class gets the same color in both charts. Block until the window
        is closed.
        """

        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 5))
        palette = plt.get_cmap("tab10")
        colors = [palette(i % palette.N)
                  for i in range(len(self.class_counts))]

        axes[0].pie(
            self.class_counts.values(),
            labels=self.class_counts.keys(),
            autopct="%.2f %%",
            counterclock=False,
            colors=colors
        )

        axes[1].bar(
            self.class_counts.keys(),
            self.class_counts.values(),
            color=colors
        )

        axes[0].set_title("Pie chart", fontsize=15, fontweight='bold')
        axes[1].set_title("Bar chart", fontsize=15, fontweight='bold')
        fig.suptitle(f"{self.plant_name} class distribution",
                     fontsize=20, fontweight='bold')
        plt.tight_layout()
        plt.show()
