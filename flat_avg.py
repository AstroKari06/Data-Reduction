from astropy.nddata import CCDData
from astropy import units as u
from astropy.io import fits
from pathlib import Path
import numpy as np
import ccdproc


bias_folder = Path(r"/mnt/c/Data/Flat/BIAS")
dark_folder = Path(r"/mnt/c/Data/Flat/DARK")
flat_folder = Path(r"/mnt/c/Data/Flat/FLAT")


master_bias = bias_folder / "master_bias.fits"
master_dark = dark_folder / "master_dark.fits"


bias_data = CCDData.read(
    master_bias,
    unit=u.adu
)

dark_data = CCDData.read(
    master_dark,
    unit=u.adu
)


normalized_dark = ccdproc.subtract_bias(
    dark_data,
    bias_data
)


fits.writeto(
    dark_folder / "normalized_dark.fits",
    normalized_dark.data,
    overwrite=True
)


sums = {}
counts = {}
headers = {}


flat_files = [
    filename
    for filename in flat_folder.glob("*.fits")
    if not filename.name.startswith("master_flat_")
    and not filename.name.startswith("normalized_flat_")
]


for filename in flat_files:

    with fits.open(filename) as hdul:

        data = hdul[0].data
        header = hdul[0].header

        if data is None:
            print(f"Skipped: {filename.name} | No data")
            continue

        filter_name = header.get("FILTER")

        if filter_name is None:
            print(f"Skipped: {filename.name} | No filter information")
            continue

        if "EXPTIME" not in header:
            print(f"Skipped: {filename.name} | No EXPTIME information")
            continue

        flat_exposure = header["EXPTIME"] * u.second

        flat_data = CCDData(
            data,
            unit=u.adu
        )


    normalized_flat = ccdproc.subtract_bias(
        flat_data,
        bias_data
    )


    normalized_flat = ccdproc.subtract_dark(
        normalized_flat,
        normalized_dark,
        data_exposure=flat_exposure,
        dark_exposure=180 * u.second
    )


    flat_median = np.median(normalized_flat.data)

    normalized_flat.data /= flat_median


    if filter_name not in sums:

        sums[filter_name] = np.zeros(
            normalized_flat.data.shape,
            dtype=np.float64
        )

        counts[filter_name] = 0
        headers[filter_name] = header.copy()


    if normalized_flat.data.shape != sums[filter_name].shape:
        raise ValueError(
            f"Different image dimensions in filter {filter_name}: "
            f"{filename.name}"
        )


    sums[filter_name] += normalized_flat.data
    counts[filter_name] += 1


    print(
        f"Loaded: {filename.name} | "
        f"Filter: {filter_name} | "
        f"Exposure: {flat_exposure}"
    )


for filter_name in sums:

    master_flat = sums[filter_name] / counts[filter_name]

    header = headers[filter_name]

    header["FILTER"] = filter_name
    header["NCOMBINE"] = counts[filter_name]

    output_path = flat_folder / f"master_flat_{filter_name}.fits"

    fits.writeto(
        output_path,
        master_flat,
        header=header,
        overwrite=True
    )

    print()
    print(f"Filter: {filter_name}")
    print(f"Number of flats: {counts[filter_name]}")
    print(f"Saved: {output_path.name}")