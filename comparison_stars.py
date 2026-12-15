from astropy.io import fits
from astropy.table import Table
from pathlib import Path
import numpy as np


data_folder = Path("/mnt/c/Data")

input_folder = data_folder / "Reduced"
output_folder = data_folder / "Photometry"

output_folder.mkdir(parents=True, exist_ok=True)


stars = {
    "TOI-4791b": {
        "x": 3170,
        "y": 2087
    },

    "Comparison_1": {
        "x": 4788,
        "y": 2489.89
    },

    "Comparison_2": {
        "x": 2390.56,
        "y": 1199.44
    }
}

aperture_radius = 8.0


background_inner_radius = 12.0
background_outer_radius = 18.0


filename = input_folder / (
    "reduced_2025-11-13_03-43-42_TOI-4791b_R_120.00s_1x1_0_0000.fits"
)

if not filename.exists():
    raise FileNotFoundError(
        f"File not found:\n{filename}"
    )

image_files = [filename]

print("=" * 60)
print("APERTURE PHOTOMETRY")
print("=" * 60)

print()
print("Using exactly one image:")
print(f"  {filename.name}")
print()


print("=" * 60)
print("APERTURE PHOTOMETRY")
print("=" * 60)

print()
print(f"Input folder:")
print(f"  {input_folder}")

print()
print(f"Output folder:")
print(f"  {output_folder}")

print()
print(f"Number of images: {len(image_files)}")

print()


if len(image_files) == 0:
    raise FileNotFoundError(
        f"No FITS files found in:\n{input_folder}"
    )


print("-" * 60)
print("STAR POSITIONS")
print("-" * 60)

for star_name, position in stars.items():

    print(
        f"{star_name}: "
        f"x={position['x']}, "
        f"y={position['y']}"
    )

print()

print(f"Aperture radius: {aperture_radius} pixels")
print(
    f"Background annulus: "
    f"{background_inner_radius} - "
    f"{background_outer_radius} pixels"
)

print()



def measure_star(
    data,
    x,
    y,
    aperture_radius,
    background_inner_radius,
    background_outer_radius
):

    height, width = data.shape


    y_min = max(
        0,
        int(np.floor(y - background_outer_radius))
    )

    y_max = min(
        height,
        int(np.ceil(y + background_outer_radius + 1))
    )

    x_min = max(
        0,
        int(np.floor(x - background_outer_radius))
    )

    x_max = min(
        width,
        int(np.ceil(x + background_outer_radius + 1))
    )

    yy, xx = np.mgrid[
        y_min:y_max,
        x_min:x_max
    ]

    distances = np.sqrt(
        (xx - x) ** 2 +
        (yy - y) ** 2
    )



    aperture_mask = (
        distances <= aperture_radius
    )


    background_mask = (
        (distances >= background_inner_radius)
        &
        (distances <= background_outer_radius)
    )


    aperture_pixels = data[
        y_min:y_max,
        x_min:x_max
    ][aperture_mask]

    background_pixels = data[
        y_min:y_max,
        x_min:x_max
    ][background_mask]


    aperture_pixels = aperture_pixels[
        np.isfinite(aperture_pixels)
    ]

    background_pixels = background_pixels[
        np.isfinite(background_pixels)
    ]


    if len(aperture_pixels) == 0:

        raise ValueError(
            "No valid pixels inside aperture."
        )


    if len(background_pixels) == 0:

        raise ValueError(
            "No valid pixels inside background annulus."
        )



    background_median = np.median(
        background_pixels
    )


    raw_flux = np.sum(
        aperture_pixels
    )


    background_flux = (
        background_median
        * len(aperture_pixels)
    )


    corrected_flux = (
        raw_flux
        - background_flux
    )


    return (
        raw_flux,
        corrected_flux,
        background_median,
        len(aperture_pixels)
    )




results = {
    star_name: {
        "image": [],
        "flux": [],
        "raw_flux": [],
        "background": [],
        "n_pixels": []
    }
    for star_name in stars
}



for image_number, filename in enumerate(
    image_files,
    start=1
):

    print("=" * 60)
    print(
        f"IMAGE {image_number}/{len(image_files)}"
    )
    print("=" * 60)

    print(filename.name)




    try:

        with fits.open(filename) as hdul:

            data = hdul[0].data
            header = hdul[0].header.copy()

    except Exception as error:

        print(
            f"ERROR reading {filename.name}: {error}"
        )

        continue


    if data is None:

        print("No image data.")
        continue


    data = np.asarray(
        data,
        dtype=np.float64
    )


   

    for star_name, position in stars.items():

        try:

            (
                raw_flux,
                corrected_flux,
                background,
                n_pixels
            ) = measure_star(
                data,
                position["x"],
                position["y"],
                aperture_radius,
                background_inner_radius,
                background_outer_radius
            )

        except Exception as error:

            print(
                f"ERROR measuring {star_name}: "
                f"{error}"
            )

            continue


        results[star_name]["image"].append(
            filename.name
        )

        results[star_name]["raw_flux"].append(
            raw_flux
        )

        results[star_name]["flux"].append(
            corrected_flux
        )

        results[star_name]["background"].append(
            background
        )

        results[star_name]["n_pixels"].append(
            n_pixels
        )


        print(
            f"{star_name}: "
            f"raw={raw_flux:.2f}, "
            f"corrected={corrected_flux:.2f}, "
            f"background={background:.2f}"
        )


    print()



print("=" * 60)
print("SAVING PHOTOMETRY")
print("=" * 60)


for star_name in stars:

    table = Table()

    table["IMAGE"] = results[
        star_name
    ]["image"]

    table["RAW_FLUX"] = results[
        star_name
    ]["raw_flux"]

    table["FLUX"] = results[
        star_name
    ]["flux"]

    table["BACKGROUND"] = results[
        star_name
    ]["background"]

    table["N_PIXELS"] = results[
        star_name
    ]["n_pixels"]


    output_file = (
        output_folder
        / f"{star_name}.fits"
    )


    table.write(
        output_file,
        overwrite=True
    )


    print(
        f"Saved: {output_file}"
    )




combined_table = Table()


combined_table["IMAGE"] = results[
    "TOI-4791b"
]["image"]


for star_name in stars:

    combined_table[
        f"{star_name}_FLUX"
    ] = results[
        star_name
    ]["flux"]


combined_output = (
    output_folder
    / "comparison_stars.fits"
)


combined_table.write(
    combined_output,
    overwrite=True
)


print()
print(
    f"Saved combined table:"
)
print(
    f"  {combined_output}"
)



print()
print("=" * 60)
print("PHOTOMETRY FINISHED")
print("=" * 60)

print()
print("Output files:")

for star_name in stars:

    print(
        f"  {star_name}.fits"
    )

print(
    "  comparison_stars.fits"
)

print()