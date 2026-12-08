from astropy.nddata import CCDData
from astropy import units as u
from astropy.io import fits
from pathlib import Path
import ccdproc


data_folder = Path(r"/mnt/c/Data")

calibration_folder = data_folder / "Calibration"
bias_folder = data_folder / "Flat/BIAS"
dark_folder = data_folder / "Flat/DARK"
flat_folder = data_folder / "Flat/FLAT"

output_folder = data_folder / "Reduced"


print("=" * 60)
print("STARTING IMAGE REDUCTION")
print("=" * 60)

print(f"Calibration folder: {calibration_folder}")
print(f"Bias folder:       {bias_folder}")
print(f"Dark folder:       {dark_folder}")
print(f"Flat folder:       {flat_folder}")
print(f"Output folder:     {output_folder}")
print()


output_folder.mkdir(exist_ok=True)


master_bias = bias_folder / "master_bias.fits"
master_dark = dark_folder / "master_dark.fits"


print("Loading master bias...")
bias_data = CCDData.read(
    master_bias,
    unit=u.adu
)
print(f"Master bias loaded: {master_bias.name}")
print()


print("Loading master dark...")
dark_data = CCDData.read(
    master_dark,
    unit=u.adu
)
print(f"Master dark loaded: {master_dark.name}")
print()


image_files = list(calibration_folder.rglob("*.fits"))

print(f"Found {len(image_files)} FITS files.")
print()


for number, filename in enumerate(image_files, start=1):

    print("=" * 60)
    print(f"IMAGE {number}/{len(image_files)}")
    print(f"File: {filename.name}")
    print(f"Path: {filename}")
    print("=" * 60)


    try:
        print("Reading FITS file...")

        with fits.open(filename) as hdul:
            data = hdul[0].data
            header = hdul[0].header.copy()

        print("FITS file read successfully.")

    except Exception as e:
        print(f"ERROR: Could not read {filename.name}")
        print(e)
        print("Skipping file.")
        continue


    if data is None:
        print("ERROR: No image data found.")
        print("Skipping file.")
        continue


    print(f"Image shape: {data.shape}")


    image_data = CCDData(
        data,
        unit=u.adu,
        meta=header
    )


    filter_name = image_data.meta.get("FILTER")

    if filter_name is None:
        print("ERROR: FILTER keyword not found.")
        print("Skipping file.")
        continue


    print(f"Filter: {filter_name}")


    if "EXPTIME" not in image_data.meta:
        print("ERROR: EXPTIME keyword not found.")
        print("Skipping file.")
        continue


    image_exposure = image_data.meta["EXPTIME"] * u.second

    print(f"Exposure time: {image_exposure}")


    flat_path = flat_folder / f"master_flat_{filter_name}.fits"

    print(f"Looking for flat: {flat_path.name}")


    if not flat_path.exists():
        print(
            f"ERROR: Master flat for filter "
            f"{filter_name} was not found."
        )
        print("Skipping file.")
        continue


    print(f"Master flat found: {flat_path.name}")


    try:
        flat_data = CCDData.read(
            flat_path,
            unit=u.adu
        )

        print("Master flat loaded successfully.")

    except Exception as e:
        print("ERROR: Could not read master flat.")
        print(e)
        print("Skipping file.")
        continue


    print()
    print("Step 1/3: Subtracting master bias...")

    try:
        reduced = ccdproc.subtract_bias(
            image_data,
            bias_data
        )

        print("Bias subtraction completed.")

    except Exception as e:
        print("ERROR during bias subtraction:")
        print(e)
        print("Skipping file.")
        continue


    print()
    print("Step 2/3: Subtracting dark...")

    print(f"Science exposure: {image_exposure}")
    print("Master dark exposure: 180 s")

    try:
        reduced = ccdproc.subtract_dark(
            reduced,
            dark_data,
            data_exposure=image_exposure,
            dark_exposure=180 * u.second
        )

        print("Dark subtraction completed.")

    except Exception as e:
        print("ERROR during dark subtraction:")
        print(e)
        print("Skipping file.")
        continue


    print()
    print("Step 3/3: Applying flat correction...")

    try:
        reduced = ccdproc.flat_correct(
            reduced,
            flat_data
        )

        print("Flat correction completed.")

    except Exception as e:
        print("ERROR during flat correction:")
        print(e)
        print("Skipping file.")
        continue


    relative_path = filename.relative_to(calibration_folder)

    output_path = output_folder / relative_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    print()
    print(f"Saving reduced image...")
    print(f"Output: {output_path}")


    try:
        reduced.write(
            output_path,
            overwrite=True
        )

        print("Image saved successfully.")

    except Exception as e:
        print("ERROR while saving image:")
        print(e)
        continue


    print()
    print(f"✓ FINISHED: {filename.name}")


print()
print("=" * 60)
print("IMAGE REDUCTION FINISHED")
print("=" * 60)