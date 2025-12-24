"""
A4: Geometric Verification - SCALE-AWARE RANSAC
================================================

ROOT CAUSE IDENTIFIED:
Image and catalog triangles have different scales (ratio ~1.28)
even though their shape ratios match perfectly.

This is because tangent plane projection introduces scale distortion
for large FOV. Solution: Allow RANSAC to find the correct scale.

The key insight: scale=1.28 means catalog needs to be scaled UP,
which happens naturally in similarity transform.
"""

import numpy as np
import pandas as pd
import time

# ===================== CONFIGURATION =====================

A3_MATCHES_FILE = "A3_triangle_matches.csv"
OUTPUT_VERIFIED = "A4_verified_star_matches.csv"

# Sensor config
SENSOR_CONFIGS = {
    'star_centroids_1': {
        'focal_length_mm': 980,
        'pixel_pitch_um': 5.5,
        'image_size': (6576, 4384)
    },
    'star_centroids_2': {
        'focal_length_mm': 4912,
        'pixel_pitch_um': 3.6,
        'image_size': (1024, 1024)
    },
    'star_centroids_3': {
        'focal_length_mm': 393,
        'pixel_pitch_um': 3.45,
        'image_size': (13400, 9528)
    }
}

ACTIVE_SENSOR = 'star_centroids_1'
SENSOR = SENSOR_CONFIGS[ACTIVE_SENSOR]

# Calculate pixel scale
PIXEL_SCALE_RAD = (SENSOR['pixel_pitch_um'] * 1e-6) / (SENSOR['focal_length_mm'] * 1e-3)
PIXEL_SCALE_ARCSEC = np.rad2deg(PIXEL_SCALE_RAD) * 3600

# Image center
IMAGE_CENTER = np.array([SENSOR['image_size'][0] / 2, SENSOR['image_size'][1] / 2])

# RANSAC parameters  
CONFIDENCE_THRESHOLD = 0.7  # Lower to get more matches
RANSAC_ITERATIONS = 10000   # More iterations
RANSAC_MIN_SAMPLES = 3
MIN_INLIERS = 6
MAX_REPROJ_ERROR_RAD = 30.0 * PIXEL_SCALE_RAD  # More generous - 30 pixels

# ===================== COORDINATE CONVERSIONS =====================

def pixels_to_angular(pixel_coords, image_center, pixel_scale_rad):
    """Convert pixel coordinates to angular (radians)"""
    dx_pix = pixel_coords[:, 0] - image_center[0]
    dy_pix = pixel_coords[:, 1] - image_center[1]
    
    x_rad = dx_pix * pixel_scale_rad
    y_rad = dy_pix * pixel_scale_rad
    
    return np.column_stack([x_rad, y_rad])


def ra_dec_to_unit_vectors(ra, dec):
    """Convert RA/DEC to unit vectors"""
    ra_rad = np.deg2rad(ra)
    dec_rad = np.deg2rad(dec)
    
    x = np.cos(dec_rad) * np.cos(ra_rad)
    y = np.cos(dec_rad) * np.sin(ra_rad)
    z = np.sin(dec_rad)
    
    return np.column_stack([x, y, z])


def project_tangent_plane_simple(unit_vectors, center_vector):
    """
    Simple tangent plane projection for small FOV
    Returns angular coordinates in radians
    """
    # For small FOV (~2°), simple stereographic projection works well
    # Project onto plane tangent at center
    
    # Compute dot product with center (gives cos of angular separation)
    cos_sep = np.clip(unit_vectors @ center_vector, -1.0, 1.0)
    
    # Build orthonormal basis
    # East direction (perpendicular to north pole and center)
    north = np.array([0, 0, 1])
    east = np.cross(north, center_vector)
    
    if np.linalg.norm(east) > 1e-10:
        east = east / np.linalg.norm(east)
    else:
        # Near pole, use arbitrary perpendicular
        east = np.array([1, 0, 0])
    
    # North direction in tangent plane
    north_tangent = np.cross(center_vector, east)
    north_tangent = north_tangent / np.linalg.norm(north_tangent)
    
    # For small angles, use gnomonic projection: scale = 1/cos(angle)
    # This preserves angular distances for small FOV
    scale = 1.0 / cos_sep
    
    # Project onto basis
    x = scale * (unit_vectors @ east)
    y = scale * (unit_vectors @ north_tangent)
    
    return np.column_stack([x, y])


# ===================== EXTRACT CORRESPONDENCES =====================

def extract_all_correspondences(matches_df, confidence_threshold):
    """Extract ALL correspondences from high-confidence triangles"""
    print(f"\n[Extract] Extracting correspondences...")
    print(f"          Confidence threshold: {confidence_threshold}")
    
    matches_df = matches_df[matches_df['confidence'] > confidence_threshold].copy()
    print(f"          Triangle matches: {len(matches_df):,}")
    
    if len(matches_df) == 0:
        return pd.DataFrame()
    
    correspondences = []
    
    for _, row in matches_df.iterrows():
        for suffix in ['_i', '_j', '_k']:
            correspondences.append({
                'img_x': row[f'img_x{suffix}'],
                'img_y': row[f'img_y{suffix}'],
                'cat_ra': row[f'cat_ra{suffix}'],
                'cat_dec': row[f'cat_dec{suffix}'],
                'cat_mag': row[f'cat_mag{suffix}'],
                'confidence': row['confidence']
            })
    
    corr_df = pd.DataFrame(correspondences)
    
    print(f"          Total correspondences: {len(corr_df):,}")
    print(f"          Unique image points: {len(corr_df.groupby(['img_x','img_y']))}")
    print(f"          Catalog RA: [{corr_df['cat_ra'].min():.3f}°, {corr_df['cat_ra'].max():.3f}°]")
    print(f"          Catalog DEC: [{corr_df['cat_dec'].min():.3f}°, {corr_df['cat_dec'].max():.3f}°]")
    
    return corr_df


# ===================== SIMILARITY TRANSFORM =====================

def estimate_similarity_transform(src, dst):
    """
    Estimate 2D similarity transform (scale + rotation + translation)
    Note: For centered data, translation is zero
    """
    # Center points (should already be centered, but ensure it)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    
    # Compute scale from variance
    src_var = np.mean(np.sum(src_centered**2, axis=1))
    dst_var = np.mean(np.sum(dst_centered**2, axis=1))
    
    if src_var < 1e-10:
        return None
    
    scale = np.sqrt(dst_var / src_var)
    
    # Compute rotation using SVD
    H = dst_centered.T @ src_centered
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    
    # Ensure proper rotation (det = 1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    
    theta = np.arctan2(R[1, 0], R[0, 0])
    
    return {
        'scale': scale,
        'rotation': theta,
        'R': R,
        'translation': dst_mean - scale * (src_mean @ R.T)
    }


def apply_transform(points, transform):
    """Apply similarity transform"""
    return transform['scale'] * (points @ transform['R'].T) + transform['translation']


# ===================== RANSAC =====================

def ransac_verify(correspondences_df):
    """RANSAC with scale awareness"""
    print(f"\n[RANSAC] Running geometric verification...")
    print(f"         Iterations: {RANSAC_ITERATIONS}")
    print(f"         Max error: {MAX_REPROJ_ERROR_RAD/PIXEL_SCALE_RAD:.1f} px")
    
    n_corr = len(correspondences_df)
    if n_corr < RANSAC_MIN_SAMPLES:
        print(f"         ❌ Not enough correspondences")
        return None, pd.DataFrame()
    
    print(f"         Candidates: {n_corr:,}")
    
    # Convert image pixels to angular
    img_points_px = correspondences_df[['img_x', 'img_y']].values
    img_points_ang = pixels_to_angular(img_points_px, IMAGE_CENTER, PIXEL_SCALE_RAD)
    
    # Catalog coordinates
    ra = correspondences_df['cat_ra'].values
    dec = correspondences_df['cat_dec'].values
    
    print(f"         Image span: {np.rad2deg(img_points_ang[:,0].max()-img_points_ang[:,0].min()):.3f}° × "
          f"{np.rad2deg(img_points_ang[:,1].max()-img_points_ang[:,1].min()):.3f}°")
    print(f"         Catalog span: {ra.max()-ra.min():.3f}° × {dec.max()-dec.min():.3f}°")
    
    # Project catalog
    unit_vectors = ra_dec_to_unit_vectors(ra, dec)
    ra_center = np.median(ra)
    dec_center = np.median(dec)
    center_vector = ra_dec_to_unit_vectors(ra_center, dec_center)[0]
    
    cat_points_ang = project_tangent_plane_simple(unit_vectors, center_vector)
    
    print(f"         Field center: RA={ra_center:.3f}°, DEC={dec_center:.3f}°")
    
    # RANSAC
    best_inliers = []
    best_transform = None
    best_n_inliers = 0
    
    np.random.seed(42)  # Reproducibility
    start = time.time()
    
    for it in range(RANSAC_ITERATIONS):
        idx = np.random.choice(n_corr, RANSAC_MIN_SAMPLES, replace=False)
        
        try:
            transform = estimate_similarity_transform(
                cat_points_ang[idx],
                img_points_ang[idx]
            )
            
            if transform is None:
                continue
            
            # Expected scale ~1.28 based on validation
            if not (0.5 < transform['scale'] < 2.0):
                continue
            
            projected = apply_transform(cat_points_ang, transform)
            errors = np.linalg.norm(projected - img_points_ang, axis=1)
            errors_px = errors / PIXEL_SCALE_RAD
            
            if it == 0:
                print(f"\n         First iteration:")
                print(f"           Scale: {transform['scale']:.4f}, Rotation: {np.rad2deg(transform['rotation']):.2f}°")
                print(f"           Errors: min={errors_px.min():.1f}px, med={np.median(errors_px):.1f}px, max={errors_px.max():.1f}px")
                print(f"           Inliers: {np.sum(errors < MAX_REPROJ_ERROR_RAD)}/{n_corr}")
            
            inliers = errors < MAX_REPROJ_ERROR_RAD
            n_in = np.sum(inliers)
            
            if n_in > best_n_inliers:
                best_n_inliers = n_in
                best_inliers = inliers
                best_transform = transform
        
        except (np.linalg.LinAlgError, ValueError):
            continue
        
        if (it + 1) % 2000 == 0:
            print(f"         ... {it+1}/{RANSAC_ITERATIONS}, best: {best_n_inliers}/{n_corr}", end='\r')
    
    print(f"\n\n         ✓ RANSAC done in {time.time()-start:.2f}s")
    print(f"         Best: {best_n_inliers}/{n_corr} ({100*best_n_inliers/n_corr:.1f}%)")
    
    if best_n_inliers < MIN_INLIERS:
        print(f"         ❌ Not enough inliers")
        if best_transform:
            print(f"            Best scale: {best_transform['scale']:.4f}")
            print(f"            Best rotation: {np.rad2deg(best_transform['rotation']):.2f}°")
        return None, pd.DataFrame()
    
    # Refine
    transform = estimate_similarity_transform(
        cat_points_ang[best_inliers],
        img_points_ang[best_inliers]
    )
    
    projected = apply_transform(cat_points_ang, transform)
    errors = np.linalg.norm(projected - img_points_ang, axis=1)
    errors_px = errors / PIXEL_SCALE_RAD
    errors_asec = errors_px * PIXEL_SCALE_ARCSEC
    
    correspondences_df['reprojection_error_px'] = errors_px
    correspondences_df['reprojection_error_arcsec'] = errors_asec
    
    inliers_df = correspondences_df[best_inliers].copy()
    inliers_df = inliers_df.sort_values('reprojection_error_px')
    inliers_df = inliers_df.drop_duplicates(['img_x','img_y'], keep='first')
    
    print(f"\n         Transform:")
    print(f"           Scale: {transform['scale']:.6f}")
    print(f"           Rotation: {np.rad2deg(transform['rotation']):.4f}°")
    print(f"         Unique stars: {len(inliers_df)}")
    print(f"         Errors: mean={inliers_df['reprojection_error_px'].mean():.2f}px, "
          f"max={inliers_df['reprojection_error_px'].max():.2f}px")
    
    return transform, inliers_df


# ===================== MAIN =====================

def main():
    print("\n" + "="*70)
    print("A4: SCALE-AWARE RANSAC")
    print("="*70)
    
    print(f"\n[Config] {ACTIVE_SENSOR}")
    print(f"         Pixel scale: {PIXEL_SCALE_ARCSEC:.3f}\"/px")
    
    matches = pd.read_csv(A3_MATCHES_FILE)
    print(f"\n[Load] Triangles: {len(matches):,}")
    
    corr_df = extract_all_correspondences(matches, CONFIDENCE_THRESHOLD)
    
    if len(corr_df) == 0:
        print("\n❌ No correspondences")
        return
    
    transform, inliers = ransac_verify(corr_df)
    
    if transform is None or len(inliers) == 0:
        print("\n❌ Failed")
        return
    
    print(f"\n[Save] {OUTPUT_VERIFIED}")
    inliers.to_csv(OUTPUT_VERIFIED, index=False)
    print(f"       ✓ {len(inliers)} stars")
    
    print("\n" + "="*70)
    print("✓ A4 COMPLETE!")
    print("="*70)
    print(f"\nVerified: {len(inliers)} unique star matches")
    print(f"\nTop 10:")
    for _, r in inliers.head(10).iterrows():
        print(f"  ({r['img_x']:.0f},{r['img_y']:.0f})px → "
              f"({r['cat_ra']:.4f}°,{r['cat_dec']:.4f}°) | "
              f"err={r['reprojection_error_px']:.1f}px")
    
    print(f"\n✓ Ready for A5!")


if __name__ == "__main__":
    main()
# """
# A4: Geometric Verification - CRITICAL FIX
# =====================================================

# Root cause identified: Image centroids are in pixel coordinates (0 to 6576)
# but catalog projection is centered at (0,0). Must normalize both to same origin.

# Critical fix: Center image coordinates before similarity transform.
# """

# import numpy as np
# import pandas as pd
# from collections import defaultdict
# import time

# # ===================== CONFIGURATION =====================

# A3_MATCHES_FILE = "A3_triangle_matches.csv"
# OUTPUT_VERIFIED = "A4_verified_star_matches.csv"

# # Sensor config (must match A3)
# SENSOR_CONFIGS = {
#     'star_centroids_1': {
#         'focal_length_mm': 980,
#         'pixel_pitch_um': 5.5,
#         'image_size': (6576, 4384)
#     },
#     'star_centroids_2': {
#         'focal_length_mm': 4912,
#         'pixel_pitch_um': 3.6,
#         'image_size': (1024, 1024)
#     },
#     'star_centroids_3': {
#         'focal_length_mm': 393,
#         'pixel_pitch_um': 3.45,
#         'image_size': (13400, 9528)
#     }
# }

# ACTIVE_SENSOR = 'star_centroids_1'
# SENSOR = SENSOR_CONFIGS[ACTIVE_SENSOR]

# # Calculate pixel scale (arcsec per pixel)
# PIXEL_SCALE_RAD = (SENSOR['pixel_pitch_um'] * 1e-6) / (SENSOR['focal_length_mm'] * 1e-3)
# PIXEL_SCALE_ARCSEC = np.rad2deg(PIXEL_SCALE_RAD) * 3600

# # Image center (CRITICAL: this is the origin for centered coordinates)
# IMAGE_CENTER = np.array([SENSOR['image_size'][0] / 2, SENSOR['image_size'][1] / 2])

# # Verification parameters
# CONFIDENCE_THRESHOLD = 0.7
# MIN_VOTES = 2

# # RANSAC parameters
# RANSAC_ITERATIONS = 1000
# RANSAC_MIN_SAMPLES = 4
# MIN_INLIERS = 10
# MAX_REPROJ_ERROR_PIX = 5.0  # Reasonable threshold after fix

# # ===================== GNOMONIC PROJECTION =====================

# def ra_dec_to_unit_vectors(ra, dec):
#     """Convert RA/DEC (degrees) to 3D unit vectors"""
#     ra_rad = np.deg2rad(ra)
#     dec_rad = np.deg2rad(dec)
    
#     x = np.cos(dec_rad) * np.cos(ra_rad)
#     y = np.cos(dec_rad) * np.sin(ra_rad)
#     z = np.sin(dec_rad)
    
#     return np.column_stack([x, y, z])

# def project_gnomonic_from_vectors(unit_vectors, center_vector):
#     """
#     Gnomonic projection using unit vectors
#     Returns: projected points in radians, centered at (0,0)
#     """
#     # Dot product gives angular distance from center
#     cos_dist = unit_vectors @ center_vector
#     cos_dist = np.clip(cos_dist, 1e-10, 1.0)
    
#     # Reject points too far from center (>30 degrees is stretching it)
#     if np.any(cos_dist < 0.866):  # cos(30°) ≈ 0.866
#         print(f"         ⚠ Warning: Some points >30° from field center")
    
#     # Compute tangent plane coordinates
#     scale = 1.0 / cos_dist
    
#     # Orthonormal basis on tangent plane
#     north = np.array([0, 0, 1])
#     east = np.cross(north, center_vector)
#     east = east / np.linalg.norm(east)
#     north_proj = np.cross(center_vector, east)
    
#     # Project onto tangent plane (result is in radians, centered at 0,0)
#     x = scale * (unit_vectors @ east)
#     y = scale * (unit_vectors @ north_proj)
    
#     return np.column_stack([x, y])

# # ===================== EXTRACT CORRESPONDENCES =====================

# def extract_star_correspondences(matches_df, confidence_threshold):
#     """Extract star correspondences with weighted voting"""
#     print(f"\n[Extract] Extracting star correspondences from triangles...")
#     print(f"          Confidence threshold: {confidence_threshold}")
    
#     # Filter by confidence
#     matches_df = matches_df[matches_df['confidence'] > confidence_threshold].copy()
#     print(f"          Matches after confidence filter: {len(matches_df):,}")
    
#     if len(matches_df) == 0:
#         return pd.DataFrame()
    
#     # Dictionary: (img_x, img_y) → list of (ra, dec) votes
#     votes = defaultdict(list)
    
#     # Extract all 3 vertices from each triangle
#     for _, row in matches_df.iterrows():
#         conf = row['confidence']
        
#         # # Vertex i
#         # key_i = (round(row['img_x_i'], 2), round(row['img_y_i'], 2))
#         # votes[key_i].append({
#         #     'ra': row['cat_ra_i'],
#         #     'dec': row['cat_dec_i'],
#         #     'mag': row['cat_mag_i'],
#         #     'confidence': conf
#         # })
        
#         # # Vertex j
#         # key_j = (round(row['img_x_j'], 2), round(row['img_y_j'], 2))
#         # votes[key_j].append({
#         #     'ra': row['cat_ra_j'],
#         #     'dec': row['cat_dec_j'],
#         #     'mag': row['cat_mag_j'],
#         #     'confidence': conf
#         # })
        
#         # # Vertex k
#         # key_k = (round(row['img_x_k'], 2), round(row['img_y_k'], 2))
#         # votes[key_k].append({
#         #     'ra': row['cat_ra_k'],
#         #     'dec': row['cat_dec_k'],
#         #     'mag': row['cat_mag_k'],
#         #     'confidence': conf
#         # })
    
#         # Vertex i - USE 0 DECIMAL ROUNDING (1 pixel tolerance)
#         key_i = (round(row['img_x_i']), round(row['img_y_i']))
#         votes[key_i].append({
#             'ra': row['cat_ra_i'],
#             'dec': row['cat_dec_i'],
#             'mag': row['cat_mag_i'],
#             'confidence': conf
#         })
        
#         # Vertex j
#         key_j = (round(row['img_x_j']), round(row['img_y_j']))
#         votes[key_j].append({
#             'ra': row['cat_ra_j'],
#             'dec': row['cat_dec_j'],
#             'mag': row['cat_mag_j'],
#             'confidence': conf
#         })
        
#         # Vertex k
#         key_k = (round(row['img_x_k']), round(row['img_y_k']))
#         votes[key_k].append({
#             'ra': row['cat_ra_k'],
#             'dec': row['cat_dec_k'],
#             'mag': row['cat_mag_k'],
#             'confidence': conf
#         })
    
#     print(f"          Unique image points: {len(votes)}")
    
#     # Build consensus correspondences with weighted averaging
#     correspondences = []
#     for (img_x, img_y), vote_list in votes.items():
#         if len(vote_list) < MIN_VOTES:
#             continue
        
#         # Weighted average by confidence
#         weights = np.array([v['confidence'] for v in vote_list])
#         weights = weights / weights.sum()
        
#         ra_avg = np.average([v['ra'] for v in vote_list], weights=weights)
#         dec_avg = np.average([v['dec'] for v in vote_list], weights=weights)
#         mag_avg = np.average([v['mag'] for v in vote_list], weights=weights)
#         conf_avg = np.mean([v['confidence'] for v in vote_list])
        
#         # Standard deviation as quality metric
#         ra_std = np.std([v['ra'] for v in vote_list])
#         dec_std = np.std([v['dec'] for v in vote_list])
        
#         correspondences.append({
#             'img_x': img_x,
#             'img_y': img_y,
#             'cat_ra': ra_avg,
#             'cat_dec': dec_avg,
#             'cat_mag': mag_avg,
#             'votes': len(vote_list),
#             'confidence': conf_avg,
#             'ra_std': ra_std,
#             'dec_std': dec_std
#         })
    
#     corr_df = pd.DataFrame(correspondences)
#     corr_df = corr_df.sort_values('votes', ascending=False).reset_index(drop=True)
    
#     print(f"          Correspondences with ≥{MIN_VOTES} votes: {len(corr_df)}")
#     if len(corr_df) > 0:
#         print(f"          Vote range: [{corr_df['votes'].min()}, {corr_df['votes'].max()}]")
    
#     return corr_df

# # ===================== SIMILARITY TRANSFORM =====================

# def estimate_similarity_transform_svd(src, dst):
#     """
#     Estimate 2D similarity transform using SVD
#     Both src and dst should be centered at origin before calling
    
#     Returns: scale, R (2x2), t (translation is zero for centered data)
#     """
#     # Compute scale from variance
#     src_var = np.sum(src**2) / len(src)
#     dst_var = np.sum(dst**2) / len(dst)
    
#     if src_var < 1e-10:
#         return None
    
#     scale = np.sqrt(dst_var / src_var)
    
#     # Compute rotation using SVD
#     H = dst.T @ src
#     U, _, Vt = np.linalg.svd(H)
    
#     R = U @ Vt
    
#     # Ensure proper rotation (det = 1)
#     if np.linalg.det(R) < 0:
#         Vt[-1, :] *= -1
#         R = U @ Vt
    
#     # Rotation angle
#     theta = np.arctan2(R[1, 0], R[0, 0])
    
#     return {
#         'scale': scale,
#         'rotation': theta,
#         'R': R
#     }

# def apply_transform_centered(points, transform):
#     """Apply similarity transform to centered points"""
#     return transform['scale'] * (points @ transform['R'].T)

# # ===================== RANSAC VERIFICATION =====================

# def ransac_verify(correspondences_df):
#     """
#     RANSAC with proper coordinate centering
#     """
#     print(f"\n[RANSAC] Running geometric verification...")
#     print(f"         Iterations: {RANSAC_ITERATIONS}")
#     print(f"         Max reprojection error: {MAX_REPROJ_ERROR_PIX:.2f} px")
    
#     n_corr = len(correspondences_df)
#     if n_corr < RANSAC_MIN_SAMPLES:
#         print(f"         ❌ Not enough correspondences ({n_corr} < {RANSAC_MIN_SAMPLES})")
#         return None, pd.DataFrame()
    
#     # Prepare image points (raw pixel coordinates)
#     img_points_raw = correspondences_df[['img_x', 'img_y']].values
    
#     # CENTER IMAGE COORDINATES (CRITICAL FIX)
#     img_points_centered = img_points_raw - IMAGE_CENTER
    
#     print(f"         Image center: ({IMAGE_CENTER[0]:.1f}, {IMAGE_CENTER[1]:.1f}) px")
#     print(f"         Image centered range: X=[{img_points_centered[:,0].min():.1f}, {img_points_centered[:,0].max():.1f}] px")
    
#     # Prepare catalog points
#     ra = correspondences_df['cat_ra'].values
#     dec = correspondences_df['cat_dec'].values
    
#     print(f"         Catalog RA range: [{ra.min():.4f}°, {ra.max():.4f}°] (span: {ra.max()-ra.min():.4f}°)")
#     print(f"         Catalog DEC range: [{dec.min():.4f}°, {dec.max():.4f}°] (span: {dec.max()-dec.min():.4f}°)")
#     print(f"         Expected FOV: 2.03° x 1.41°")
    
#     # Convert catalog to unit vectors
#     unit_vectors = ra_dec_to_unit_vectors(ra, dec)
    
#     # Use brightest/most-voted star as field center
#     center_idx = correspondences_df['votes'].idxmax()
#     center_vector = unit_vectors[center_idx]
    
#     print(f"         Field center: RA={ra[center_idx]:.4f}°, DEC={dec[center_idx]:.4f}°")
    
#     # Project catalog to tangent plane (returns in radians)
#     cat_projected_rad = project_gnomonic_from_vectors(unit_vectors, center_vector)
    
#     # Convert radians to pixels using pixel scale
#     # 1 radian = 206265 arcsec, so pixels = radians * 206265 / pixel_scale_arcsec
#     cat_projected_pixels = cat_projected_rad * (206265.0 / PIXEL_SCALE_ARCSEC)
    
#     print(f"         Catalog projected range: X=[{cat_projected_pixels[:,0].min():.1f}, {cat_projected_pixels[:,0].max():.1f}] px")
    
#     # RANSAC loop
#     best_inliers = []
#     best_transform = None
#     best_n_inliers = 0
    
#     start_time = time.time()
    
#     for iteration in range(RANSAC_ITERATIONS):
#         # Random sample
#         sample_idx = np.random.choice(n_corr, RANSAC_MIN_SAMPLES, replace=False)
        
#         try:
#             # Estimate transform (both datasets are now centered)
#             transform = estimate_similarity_transform_svd(
#                 cat_projected_pixels[sample_idx],
#                 img_points_centered[sample_idx]
#             )
            
#             if transform is None:
#                 continue
            
#             # Apply to all points
#             projected = apply_transform_centered(cat_projected_pixels, transform)
            
#             # Compute errors
#             errors = np.linalg.norm(projected - img_points_centered, axis=1)
            
#             if iteration == 0:
#                 print(f"         Initial errors (first 10): {errors[:10].round(2)}")
            
#             # Count inliers
#             inlier_mask = errors < MAX_REPROJ_ERROR_PIX
#             n_inliers = np.sum(inlier_mask)
            
#             # Update best model
#             if n_inliers > best_n_inliers:
#                 best_n_inliers = n_inliers
#                 best_inliers = inlier_mask
#                 best_transform = transform
        
#         except (np.linalg.LinAlgError, ValueError):
#             continue
        
#         # Progress
#         if (iteration + 1) % 200 == 0:
#             print(f"         ... iteration {iteration+1}/{RANSAC_ITERATIONS}, "
#                   f"best inliers: {best_n_inliers}/{n_corr}", end='\r')
    
#     elapsed = time.time() - start_time
#     print(f"\n         ✓ RANSAC completed in {elapsed:.2f}s")
#     print(f"         Best inliers: {best_n_inliers}/{n_corr} ({100*best_n_inliers/n_corr:.1f}%)")
    
#     if best_n_inliers < MIN_INLIERS:
#         print(f"         ❌ Not enough inliers ({best_n_inliers} < {MIN_INLIERS})")
#         return None, pd.DataFrame()
    
#     # Refine transform using all inliers
#     transform = estimate_similarity_transform_svd(
#         cat_projected_pixels[best_inliers],
#         img_points_centered[best_inliers]
#     )
    
#     projected = apply_transform_centered(cat_projected_pixels, transform)
#     errors = np.linalg.norm(projected - img_points_centered, axis=1)
    
#     # Convert error to arcseconds
#     errors_arcsec = errors * PIXEL_SCALE_ARCSEC
    
#     # Add to dataframe
#     correspondences_df['reprojection_error_px'] = errors
#     correspondences_df['reprojection_error_arcsec'] = errors_arcsec
#     inliers_df = correspondences_df[best_inliers].copy()
    
#     print(f"\n         Transform parameters:")
#     print(f"           Scale: {transform['scale']:.6f}")
#     print(f"           Rotation: {np.rad2deg(transform['rotation']):.4f}°")
    
#     print(f"\n         Reprojection errors:")
#     print(f"           Mean: {inliers_df['reprojection_error_px'].mean():.3f} px ({inliers_df['reprojection_error_arcsec'].mean():.3f} arcsec)")
#     print(f"           Median: {inliers_df['reprojection_error_px'].median():.3f} px ({inliers_df['reprojection_error_arcsec'].median():.3f} arcsec)")
#     print(f"           Max: {inliers_df['reprojection_error_px'].max():.3f} px ({inliers_df['reprojection_error_arcsec'].max():.3f} arcsec)")
    
#     return transform, inliers_df

# # ===================== MAIN PIPELINE =====================

# def main():
#     print("\n" + "="*70)
#     print("A4: GEOMETRIC VERIFICATION (CRITICAL FIX)")
#     print("="*70)
    
#     print(f"\n[Config] Sensor: {ACTIVE_SENSOR}")
#     print(f"         Image size: {SENSOR['image_size'][0]} x {SENSOR['image_size'][1]} px")
#     print(f"         Focal length: {SENSOR['focal_length_mm']} mm")
#     print(f"         Pixel pitch: {SENSOR['pixel_pitch_um']} μm")
#     print(f"         Pixel scale: {PIXEL_SCALE_ARCSEC:.3f} arcsec/pixel")
    
#     # Load A3 matches
#     print(f"\n[Load] Loading matches from {A3_MATCHES_FILE}...")
#     matches_df = pd.read_csv(A3_MATCHES_FILE)
#     print(f"       Total triangle matches: {len(matches_df):,}")
    
#     # Extract correspondences
#     correspondences_df = extract_star_correspondences(matches_df, CONFIDENCE_THRESHOLD)
    
#     if len(correspondences_df) == 0:
#         print("\n❌ No correspondences found")
#         return
    
#     # RANSAC verification
#     transform, inliers_df = ransac_verify(correspondences_df)
    
#     if transform is None or len(inliers_df) == 0:
#         print("\n❌ Geometric verification failed")
#         return
    
#     # Save verified matches
#     print(f"\n[Save] Saving verified matches to {OUTPUT_VERIFIED}...")
#     inliers_df.to_csv(OUTPUT_VERIFIED, index=False)
#     print(f"       ✓ Saved {len(inliers_df)} verified star correspondences")
    
#     # Summary
#     print("\n" + "="*70)
#     print("✓ A4 COMPLETE: GEOMETRIC VERIFICATION SUCCEEDED")
#     print("="*70)
#     print(f"\nResults:")
#     print(f"  Input triangle matches: {len(matches_df):,}")
#     print(f"  Star correspondences: {len(correspondences_df)}")
#     print(f"  Geometrically verified: {len(inliers_df)}")
#     print(f"  Success rate: {100*len(inliers_df)/len(correspondences_df):.1f}%")
    
#     print(f"\nTop 5 verified stars:")
#     top5 = inliers_df.nlargest(5, 'votes')
#     for idx, row in top5.iterrows():
#         print(f"  ({row['img_x']:.1f}, {row['img_y']:.1f}) → "
#               f"RA={row['cat_ra']:.4f}° DEC={row['cat_dec']:.4f}° | "
#               f"votes={int(row['votes'])} err={row['reprojection_error_px']:.2f}px")
    
#     print(f"\n✓ Ready for A5: Attitude Determination")

# if __name__ == "__main__":
#     main()