from astropy.io import fits
import numpy as np
from pathlib import Path
from matplotlib import pyplot as plt
from itertools import chain

folder = Path(r"/mnt/c/Data/Given_data/BIAS")

fits_files = chain(
    folder.glob("*.fit"),
    folder.glob("*.fits"),
    folder.glob("*.fts")
)

sums = {}
image_counts = {}

for filename in fits_files:

    with fits.open(filename) as hdul:
        data = hdul[0].data
        header = hdul[0].header

        if data is None:
            continue

        filter_name = header.get("FILTER")

        if filter_name is None:
            print(f"Skipped: {filename.name} | No filter information")
            continue

        if filter_name not in sums:
            sums[filter_name] = np.zeros(data.shape, dtype=np.float64)
            image_counts[filter_name] = 0

        if data.shape != sums[filter_name].shape:
            raise ValueError(
                f"FITS images for filter {filter_name} have different dimensions."
            )

        np.add(
            sums[filter_name],
            data,
            out=sums[filter_name]
        )

        image_counts[filter_name] += 1

        print(
            f"Loaded: {filename.name} | "
            f"Filter: {filter_name}"
        )

for filter_name in sums:

    average_image = sums[filter_name] / image_counts[filter_name]

    output_path = folder / f"master_bias_{filter_name}.fits"

    fits.writeto(
        output_path,
        average_image,
        overwrite=True
    )

    print(f"\nFilter: {filter_name}")
    print(f"Images used: {image_counts[filter_name]}")
    print(f"Average image shape: {average_image.shape}")
    print(f"Saved: {output_path}")

    plt.imshow(average_image, cmap="gray")
    plt.title(f"Master Flat - {filter_name}")
    plt.show()