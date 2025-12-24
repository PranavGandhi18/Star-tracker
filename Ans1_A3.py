"""
A3: Image → Catalog Star Matching (CORRECTED)
==============================================

CRITICAL FIX: Uses angular distances (same as A2) instead of Euclidean pixel distances
This ensures triangle ratios are compatible between image and catalog patterns.

Method:
1. Convert pixel coordinates → tangent plane (angular radians)
2. Compute angular distances between stars
3. Create triangle ratios (same as A2: small/large, mid/large)
4. Match using KD-tree

This produces geometrically consistent matches for A4 verification.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.spatial import KDTree
import time

# ===================== CONFIGURATION =====================

# File paths
CENTROID_CSV = "star_centroids_1.csv"
A2_PATTERN_FILE = "A2_catalog_patterns.npz"
OUTPUT_MATCHES = "A3_triangle_matches.csv"
TOP_TRIANGLE_FILE = "A3_top_triangle.csv"

# Sensor configurations (select one)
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

# Active sensor (CHANGE THIS as needed)
ACTIVE_SENSOR = 'star_centroids_1'
SENSOR = SENSOR_CONFIGS[ACTIVE_SENSOR]

# Calculate pixel scale
PIXEL_SCALE_RAD = (SENSOR['pixel_pitch_um'] * 1e-6) / (SENSOR['focal_length_mm'] * 1e-3)
PIXEL_SCALE_ARCSEC = np.rad2deg(PIXEL_SCALE_RAD) * 3600

# Image center (for tangent plane projection)
IMAGE_CENTER = np.array([SENSOR['image_size'][0] / 2, SENSOR['image_size'][1] / 2])

# Matching parameters
MAX_CENTROIDS = 100
MIN_TRIANGLE_ARCSEC = 60.0      # Minimum triangle side in arcseconds
MATCH_RADIUS = 0.001           # Feature space tolerance (0.1%)

# ===================== PRINT CONFIG =====================

def print_config():
    """Print configuration for validation"""
    print("\n" + "="*70)
    print(f"A3: IMAGE → CATALOG MATCHING (ANGULAR DISTANCE FIX)")
    print("="*70)
    print(f"\n[Config] Sensor: {ACTIVE_SENSOR}")
    print(f"         Focal length: {SENSOR['focal_length_mm']} mm")
    print(f"         Pixel pitch: {SENSOR['pixel_pitch_um']} μm")
    print(f"         Image size: {SENSOR['image_size'][0]} x {SENSOR['image_size'][1]} px")
    print(f"         Image center: ({IMAGE_CENTER[0]:.1f}, {IMAGE_CENTER[1]:.1f}) px")
    print(f"         Pixel scale: {PIXEL_SCALE_ARCSEC:.3f} arcsec/pixel")
    print(f"         Pixel scale: {PIXEL_SCALE_RAD:.6e} rad/pixel")
    print(f"\n[Params] Max centroids: {MAX_CENTROIDS}")
    print(f"         Min triangle: {MIN_TRIANGLE_ARCSEC:.1f} arcsec")
    print(f"         Match radius: {MATCH_RADIUS}")

# ===================== LOAD CATALOG =====================

def load_catalog_patterns():
    """Load A2 catalog patterns and star data"""
    print(f"\n[Load] Loading catalog from {A2_PATTERN_FILE}...")
    
    data = np.load(A2_PATTERN_FILE, allow_pickle=True)
    
    features = data["features"]
    indices = data["indices"]
    ra = data["star_ra"]
    dec = data["star_dec"]
    mag = data["star_mag"]
    
    kdtree = KDTree(features)
    
    print(f"       ✓ Catalog patterns: {len(features):,}")
    print(f"       ✓ Catalog stars: {len(ra)}")
    print(f"       ✓ Catalog RA range: [{ra.min():.3f}°, {ra.max():.3f}°]")
    print(f"       ✓ Catalog DEC range: [{dec.min():.3f}°, {dec.max():.3f}°]")
    print(f"       ✓ KD-tree built")
    
    return features, indices, ra, dec, mag, kdtree

# ===================== LOAD CENTROIDS =====================

def load_centroids():
    """Load image centroids, prioritizing brightest"""
    print(f"\n[Load] Reading centroids from {CENTROID_CSV}...")
    
    df = pd.read_csv(CENTROID_CSV)
    
    print(f"       Total centroids: {len(df)}")
    print(f"       X range: [{df['x_centroid'].min():.1f}, {df['x_centroid'].max():.1f}] px")
    print(f"       Y range: [{df['y_centroid'].min():.1f}, {df['y_centroid'].max():.1f}] px")
    
    # Prioritize brightest stars
    if "brightness" in df.columns:
        df = df.nlargest(MAX_CENTROIDS, "brightness").reset_index(drop=True)
        print(f"       Using {len(df)} brightest centroids")
        print(f"       Brightness: [{df['brightness'].min():.0f}, {df['brightness'].max():.0f}]")
    else:
        df = df.head(MAX_CENTROIDS).reset_index(drop=True)
        print(f"       Using first {len(df)} centroids (no brightness column)")
    
    return df

# ===================== CONVERT TO ANGULAR COORDINATES =====================

def pixels_to_angular(pixel_coords, image_center, pixel_scale_rad):
    """
    Convert pixel coordinates to angular tangent plane coordinates
    
    Parameters:
    -----------
    pixel_coords : Nx2 array of (x, y) pixel coordinates
    image_center : (x_center, y_center) in pixels
    pixel_scale_rad : radians per pixel
    
    Returns:
    --------
    angular_coords : Nx2 array of (x, y) in radians (tangent plane)
    """
    # Offset from image center
    dx_pix = pixel_coords[:, 0] - image_center[0]
    dy_pix = pixel_coords[:, 1] - image_center[1]
    
    # Convert to angular coordinates (radians)
    # This is a tangent plane (gnomonic) projection approximation
    # Valid for small FOV (<10°)
    x_rad = dx_pix * pixel_scale_rad
    y_rad = dy_pix * pixel_scale_rad
    
    return np.column_stack([x_rad, y_rad])

# ===================== CREATE IMAGE PATTERNS =====================

def create_image_patterns_angular(pixel_coords, image_center, pixel_scale_rad, 
                                   min_triangle_arcsec):
    """
    Create triangle patterns using angular distances (CRITICAL FIX)
    
    This ensures compatibility with A2 catalog patterns which also use
    angular distances on the celestial sphere.
    
    Parameters:
    -----------
    pixel_coords : Nx2 array of pixel coordinates
    image_center : image center in pixels
    pixel_scale_rad : radians per pixel
    min_triangle_arcsec : minimum triangle side in arcseconds
    
    Returns:
    --------
    features : Mx2 array of [ratio_1, ratio_2]
    indices : Mx3 array of star indices for each triangle
    """
    print(f"\n[Patterns] Creating image triangle patterns...")
    print(f"           Converting {len(pixel_coords)} centroids to angular coordinates...")
    
    # CRITICAL: Convert pixels to angular coordinates (radians)
    angular_coords = pixels_to_angular(pixel_coords, image_center, pixel_scale_rad)
    
    # Calculate angular span of image
    x_span_rad = angular_coords[:, 0].max() - angular_coords[:, 0].min()
    y_span_rad = angular_coords[:, 1].max() - angular_coords[:, 1].min()
    x_span_deg = np.rad2deg(x_span_rad)
    y_span_deg = np.rad2deg(y_span_rad)
    
    print(f"           Angular span: {x_span_deg:.3f}° × {y_span_deg:.3f}°")
    
    n_possible = len(pixel_coords) * (len(pixel_coords)-1) * (len(pixel_coords)-2) // 6
    print(f"           Possible triangles: {n_possible:,}")
    
    min_angle_rad = np.deg2rad(min_triangle_arcsec / 3600.0)
    print(f"           Minimum triangle side: {min_triangle_arcsec:.1f} arcsec ({min_angle_rad:.6e} rad)")
    
    features = []
    indices = []
    
    start_time = time.time()
    count = 0
    
    for (i, j, k) in combinations(range(len(angular_coords)), 3):
        p1 = angular_coords[i]
        p2 = angular_coords[j]
        p3 = angular_coords[k]
        
        # Compute angular distances (radians) using Euclidean distance
        # in tangent plane (valid for small FOV)
        d12 = np.linalg.norm(p1 - p2)
        d23 = np.linalg.norm(p2 - p3)
        d31 = np.linalg.norm(p3 - p1)
        
        sides = np.array([d12, d23, d31])
        sides.sort()  # d1 ≤ d2 ≤ d3
        
        # Filter 1: Minimum size
        if sides[0] < min_angle_rad:
            continue
        
        # Filter 2: Collinearity check
        if sides[0] + sides[1] < 1.01 * sides[2]:
            continue
        
        # Create bounded ratios (SAME AS A2)
        # Divide by largest side → ratios in [0, 1]
        r1 = sides[0] / sides[2]  # small / large
        r2 = sides[1] / sides[2]  # mid / large
        
        features.append([r1, r2])
        indices.append([i, j, k])
        
        count += 1
        
        if count % 1000 == 0:
            print(f"           ... {count:,} patterns created", end='\r')
    
    elapsed = time.time() - start_time
    print(f"\n           ✓ Created {len(features):,} valid patterns in {elapsed:.2f}s")
    
    if len(features) > 0:
        features_array = np.array(features)
        print(f"           Ratio 1 range: [{features_array[:,0].min():.3f}, {features_array[:,0].max():.3f}]")
        print(f"           Ratio 2 range: [{features_array[:,1].min():.3f}, {features_array[:,1].max():.3f}]")
    
    return np.array(features), np.array(indices)

# ===================== PATTERN MATCHING =====================

def match_patterns(img_features, img_indices, 
                   cat_features, cat_indices, ra, dec, mag, kdtree,
                   centroids_df, match_radius):
    """Match image patterns to catalog using KD-tree"""
    
    print(f"\n[Match] Matching {len(img_features):,} image patterns to catalog...")
    print(f"        Match radius: {match_radius}")
    
    matches = []
    start_time = time.time()
    
    for idx, feat in enumerate(img_features):
        # Progress indicator
        if (idx + 1) % 500 == 0 or idx == 0:
            print(f"        ... {idx+1}/{len(img_features)} patterns processed", end='\r')
        
        # Query KD-tree for nearby catalog patterns
        candidates = kdtree.query_ball_point(feat, r=match_radius)
        
        if len(candidates) == 0:
            continue
        
        # For each catalog match, store detailed info
        for cid in candidates:
            cat_feat = cat_features[cid]
            
            # Calculate match quality with physics-based confidence
            feature_error = np.linalg.norm(feat - cat_feat)
            confidence = np.exp(-feature_error / match_radius)
            
            i, j, k = img_indices[idx]
            ci, cj, ck = cat_indices[cid]
            
            match = {
                # Image triangle vertices
                "img_i": i, "img_j": j, "img_k": k,
                "img_x_i": centroids_df.iloc[i]["x_centroid"],
                "img_y_i": centroids_df.iloc[i]["y_centroid"],
                "img_x_j": centroids_df.iloc[j]["x_centroid"],
                "img_y_j": centroids_df.iloc[j]["y_centroid"],
                "img_x_k": centroids_df.iloc[k]["x_centroid"],
                "img_y_k": centroids_df.iloc[k]["y_centroid"],
                
                # Catalog triangle vertices
                "cat_i": ci, "cat_j": cj, "cat_k": ck,
                "cat_ra_i": ra[ci], "cat_dec_i": dec[ci], "cat_mag_i": mag[ci],
                "cat_ra_j": ra[cj], "cat_dec_j": dec[cj], "cat_mag_j": mag[cj],
                "cat_ra_k": ra[ck], "cat_dec_k": dec[ck], "cat_mag_k": mag[ck],
                
                # Feature values
                "ratio1_img": feat[0], "ratio2_img": feat[1],
                "ratio1_cat": cat_feat[0], "ratio2_cat": cat_feat[1],
                
                # Match quality
                "feature_error": feature_error,
                "confidence": confidence
            }
            
            # Add brightness if available
            if "brightness" in centroids_df.columns:
                match["img_brightness_i"] = centroids_df.iloc[i]["brightness"]
                match["img_brightness_j"] = centroids_df.iloc[j]["brightness"]
                match["img_brightness_k"] = centroids_df.iloc[k]["brightness"]
            
            matches.append(match)
    
    elapsed = time.time() - start_time
    print()  # New line after progress
    print(f"        ✓ Found {len(matches):,} candidate matches in {elapsed:.2f}s")
    
    return pd.DataFrame(matches)

# ===================== ANALYZE MATCHES =====================

def analyze_matches(matches_df):
    """Analyze match quality and catalog coverage"""
    print(f"\n[Analyze] Match quality analysis...")
    
    if len(matches_df) == 0:
        print("          No matches to analyze")
        return
    
    # Extract matched catalog stars
    matched_ras = []
    matched_decs = []
    
    for _, row in matches_df.iterrows():
        matched_ras.extend([row['cat_ra_i'], row['cat_ra_j'], row['cat_ra_k']])
        matched_decs.extend([row['cat_dec_i'], row['cat_dec_j'], row['cat_dec_k']])
    
    matched_ras = np.array(matched_ras)
    matched_decs = np.array(matched_decs)
    
    # Calculate spans
    ra_span = matched_ras.max() - matched_ras.min()
    dec_span = matched_decs.max() - matched_decs.min()
    
    print(f"          Match error: [{matches_df['feature_error'].min():.4f}, "
          f"{matches_df['feature_error'].max():.4f}]")
    print(f"          Confidence: [{matches_df['confidence'].min():.3f}, "
          f"{matches_df['confidence'].max():.3f}]")
    print(f"\n          Matched catalog coverage:")
    print(f"            RA:  [{matched_ras.min():.4f}°, {matched_ras.max():.4f}°] (span: {ra_span:.4f}°)")
    print(f"            DEC: [{matched_decs.min():.4f}°, {matched_decs.max():.4f}°] (span: {dec_span:.4f}°)")
    
    # Check if span is reasonable
    if ra_span < 0.5 or dec_span < 0.5:
        print(f"\n          ⚠ WARNING: Catalog span is very small!")
        print(f"            Expected ~2° × 1.4° FOV")
        print(f"            This may cause A4 verification to fail")
    else:
        print(f"\n          ✓ Catalog coverage looks good for A4 verification")

# ===================== MAIN PIPELINE =====================

def main():
    # Print configuration
    print_config()
    
    # Load catalog
    cat_features, cat_indices, ra, dec, mag, kdtree = load_catalog_patterns()
    
    # Load image centroids
    centroids_df = load_centroids()
    pixel_coords = centroids_df[["x_centroid", "y_centroid"]].values
    
    # Create image patterns using ANGULAR distances (CRITICAL FIX)
    img_features, img_indices = create_image_patterns_angular(
        pixel_coords,
        IMAGE_CENTER,
        PIXEL_SCALE_RAD,
        MIN_TRIANGLE_ARCSEC
    )
    
    if len(img_features) == 0:
        print("\n❌ No valid image patterns created!")
        print("   Check MIN_TRIANGLE_ARCSEC and centroid quality")
        return
    
    # Match patterns
    matches_df = match_patterns(
        img_features, img_indices,
        cat_features, cat_indices, ra, dec, mag, kdtree,
        centroids_df, MATCH_RADIUS
    )
    
    # Analyze matches
    analyze_matches(matches_df)

    # Pick the highest-confidence triangle
    top_triangle = matches_df.sort_values("confidence", ascending=False).head(1)
    top_triangle.to_csv(TOP_TRIANGLE_FILE, index=False)

    print("\n[Export] Top triangle hypothesis saved for A4")
    print(top_triangle[[
        "img_x_i", "img_y_i", "img_x_j", "img_y_j", "img_x_k", "img_y_k",
        "cat_ra_i", "cat_dec_i", "cat_ra_j", "cat_dec_j", "cat_ra_k", "cat_dec_k",
        "confidence"
    ]])
    
    # Save results
    print(f"\n[Save] Saving matches to {OUTPUT_MATCHES}...")
    matches_df.to_csv(OUTPUT_MATCHES, index=False)
    print(f"       ✓ Saved {len(matches_df):,} matches")
    
    # Summary statistics
    print("\n" + "="*70)
    print("✓ A3 COMPLETE")
    print("="*70)
    print(f"\nSummary:")
    print(f"  Centroids used: {len(pixel_coords)}")
    print(f"  Image patterns: {len(img_features):,}")
    print(f"  Catalog patterns: {len(cat_features):,}")
    print(f"  Triangle matches: {len(matches_df):,}")
    
    if len(matches_df) > 0:
        print(f"\n  Top 5 matches:")
        top5 = matches_df.nlargest(5, 'confidence')
        for idx, row in top5.iterrows():
            print(f"    Match {idx}: error={row['feature_error']:.4f}, "
                  f"conf={row['confidence']:.3f}, "
                  f"RA≈{row['cat_ra_i']:.2f}°")
    else:
        print(f"\n  ⚠ No matches found!")
        print(f"    Try adjusting:")
        print(f"      - MATCH_RADIUS (currently {MATCH_RADIUS})")
        print(f"      - MIN_TRIANGLE_ARCSEC (currently {MIN_TRIANGLE_ARCSEC})")
    
    print(f"\n✓ Ready for A4: Geometric Verification")

if __name__ == "__main__":
    main()