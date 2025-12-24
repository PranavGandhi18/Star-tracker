from astroquery.gaia import Gaia
import numpy as np
import pandas as pd

# Sensor specifications
RA0 = 214.958
DEC0 = -47.909
FOV_x = 2.030
FOV_y = 1.409
mag_limit = 13.5

# Add margin to ensure edge stars are captured
margin = 1.2
fov_x_search = FOV_x * margin
fov_y_search = FOV_y * margin

# Apply cosine correction for RA at this declination
cos_dec = np.cos(np.deg2rad(DEC0))
ra_range = fov_x_search / cos_dec

ra_min = RA0 - ra_range / 2
ra_max = RA0 + ra_range / 2
dec_min = DEC0 - fov_y_search / 2
dec_max = DEC0 + fov_y_search / 2

# Query GAIA DR3
query = f"""
SELECT
    ra,
    dec,
    phot_g_mean_mag
FROM gaiadr3.gaia_source
WHERE
    ra BETWEEN {ra_min} AND {ra_max}
AND
    dec BETWEEN {dec_min} AND {dec_max}
AND
    phot_g_mean_mag < {mag_limit}
AND
    phot_g_mean_mag IS NOT NULL
"""

print("Querying GAIA DR3...")
job = Gaia.launch_job(query)
results = job.get_results()

df = results.to_pandas()
df = df.rename(columns={'phot_g_mean_mag': 'magnitude'})
df.to_csv("final_gaia_catalog_ra_dec_mag.csv", index=False)

print(f"Downloaded {len(df)} stars")
print(f"Search region: RA [{ra_min:.3f}, {ra_max:.3f}], DEC [{dec_min:.3f}, {dec_max:.3f}]")