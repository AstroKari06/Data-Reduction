from astropy.nddata import CCDData
from astropy import units as u
from pathlib import Path
from astropy.io import fits
import ccdproc

folder = Path(r"/mnt/c/Data/Flat/BIAS")
master_bias = folder / "master_bias.fits"

folder = Path(r"/mnt/c/Data/Flat/Dark")
master_dark = folder / "master_dark.fits"

bias_data = CCDData.read(master_bias, unit=u.adu)
dark_data = CCDData.read(master_dark, unit=u.adu)

normalized_dark = ccdproc.subtract_bias(dark_data, bias_data)

fits.writeto(folder / "normalized_dark.fits", normalized_dark.data, overwrite=True)

folder = Path(r"/mnt/c/Data/Flat/FLAT")
master_flat = folder / "master_flat.fits"

flat_data = CCDData.read(master_flat, unit=u.adu)

normalized_flat = ccdproc.subtract_bias(flat_data, bias_data)

fits.writeto(folder / "normalized_flat.fits", normalized_flat.data, overwrite=True)