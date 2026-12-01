import pytorch as pt 
import sys


def main():
    if len(sys.argv) < 2:
        print("Usage: python train.py <image_directory>")
        exit(1)


    model = pt.Model()

    dataset = pt.Dataset(sys.argv[1])

    model.train(dataset)


if __name__ == "__main__":
    try:
        main()
    except OSError as e:
        print(e)
        exit(1)