"""
A2: Create Geometric Patterns from Star Catalog (FIXED PARAMETERS)
===================================================================

Key changes to prevent false matches:
1. Use fewer stars (30 instead of 50) - reduces combinatorial explosion
2. Larger minimum triangle size (60 arcsec) - more distinctive patterns
3. Stricter collinearity filter - better triangle quality
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import KDTree
import time

# ==================== CONFIGURATION ====================

CATALOG_CSV = "final_gaia_catalog_ra_dec_mag.csv"
N_STARS = 30                    # REDUCED from 50 - fewer false matches
MIN_TRIANGLE_ARCSEC = 60.0      # INCREASED from 20 - more distinctive patterns
MAX_TRIANGLES = None            # Use all valid triangles
COLLINEARITY_THRESHOLD = 1.05   # Stricter: d1 + d2 > 1.05 * d3 (was 1.01)

# ==================== LOAD CATALOG ====================

def load_catalog(catalog_file, n_stars):
    """Load GAIA catalog and select brightest stars"""
    print("="*70)
    print("STEP A2: CREATE CATALOG PATTERNS (FIXED PARAMETERS)")
    print("="*70)
    
    print(f"\n[Load] Reading catalog from {catalog_file}...")
    df = pd.read_csv(catalog_file)
    print(f"       Total stars in catalog: {len(df)}")
    
    # Sort by brightness
    df = df.sort_values("magnitude").reset_index(drop=True)
    df = df.iloc[:n_stars].copy()
    
    print(f"       Using {len(df)} brightest stars (REDUCED for better matching)")
    print(f"       Magnitude range: [{df['magnitude'].min():.2f}, {df['magnitude'].max():.2f}]")
    print(f"       RA range: [{df['ra'].min():.3f}°, {df['ra'].max():.3f}°]")
    print(f"       DEC range: [{df['dec'].min():.3f}°, {df['dec'].max():.3f}°]")
    
    return df


# ==================== UNIT VECTOR CONVERSION ====================

def convert_to_unit_vectors(df):
    """Convert RA/DEC to 3D Cartesian unit vectors"""
    print(f"\n[Convert] Converting {len(df)} stars to unit vectors...")
    
    coords = SkyCoord(
        ra=df["ra"].values * u.deg,
        dec=df["dec"].values * u.deg,
        frame="icrs"
    )
    
    unit_vectors = np.vstack([
        coords.cartesian.x.value,
        coords.cartesian.y.value,
        coords.cartesian.z.value
    ]).T
    
    norms = np.linalg.norm(unit_vectors, axis=1)
    assert np.allclose(norms, 1.0), "Unit vectors must have norm=1"
    
    print(f"          ✓ Converted to unit vectors (shape: {unit_vectors.shape})")
    
    return unit_vectors


# ==================== TRIANGLE PATTERN CREATION ====================

def create_triangle_patterns(unit_vectors, df, min_angle_arcsec, collinearity_thresh, max_triangles=None):
    """Create triangle patterns with stricter quality filters"""
    print(f"\n[Patterns] Generating triangle patterns...")
    print(f"           Minimum triangle side: {min_angle_arcsec:.1f} arcsec (INCREASED)")
    print(f"           Collinearity threshold: {collinearity_thresh:.2f} (STRICTER)")
    
    n_stars = len(unit_vectors)
    n_possible = n_stars * (n_stars - 1) * (n_stars - 2) // 6
    print(f"           Possible triangles: {n_possible:,} (from {n_stars} stars)")
    
    if max_triangles:
        print(f"           Limiting to: {max_triangles:,} triangles")
    
    min_angle_rad = np.deg2rad(min_angle_arcsec / 3600.0)
    
    triangle_features = []
    triangle_indices = []
    triangle_sides = []
    
    start_time = time.time()
    count = 0
    rejected_small = 0
    rejected_collinear = 0
    
    for (i, j, k) in combinations(range(n_stars), 3):
        if max_triangles and count >= max_triangles:
            break
        
        v1 = unit_vectors[i]
        v2 = unit_vectors[j]
        v3 = unit_vectors[k]
        
        # Compute angular distances
        d12 = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
        d23 = np.arccos(np.clip(np.dot(v2, v3), -1.0, 1.0))
        d31 = np.arccos(np.clip(np.dot(v3, v1), -1.0, 1.0))
        
        sides = np.array([d12, d23, d31])
        sides.sort()
        
        # Filter 1: Minimum size
        if sides[0] < min_angle_rad:
            rejected_small += 1
            continue
        
        # Filter 2: Collinearity (STRICTER)
        if sides[0] + sides[1] < collinearity_thresh * sides[2]:
            rejected_collinear += 1
            continue
        
        # Create bounded ratios (divide by largest side)
        ratio_1 = sides[0] / sides[2]  # small / large
        ratio_2 = sides[1] / sides[2]  # mid / large
        
        triangle_features.append([ratio_1, ratio_2])
        triangle_indices.append([i, j, k])
        triangle_sides.append(sides)
        
        count += 1
        
        if count % 1000 == 0:
            print(f"           ... {count:,} patterns created", end='\r')
    
    elapsed = time.time() - start_time
    
    triangle_features = np.array(triangle_features)
    triangle_indices = np.array(triangle_indices)
    triangle_sides = np.array(triangle_sides)
    
    print(f"\n           ✓ Created {len(triangle_features):,} valid patterns in {elapsed:.2f}s")
    print(f"           Rejected: {rejected_small:,} too small, {rejected_collinear:,} collinear")
    
    # Statistics
    metadata = {
        'n_patterns': len(triangle_features),
        'n_stars_used': n_stars,
        'min_side_arcsec': np.rad2deg(triangle_sides[:, 0].min()) * 3600,
        'max_side_arcsec': np.rad2deg(triangle_sides[:, 2].max()) * 3600,
        'mean_ratio_1': triangle_features[:, 0].mean(),
        'mean_ratio_2': triangle_features[:, 1].mean(),
    }
    
    print(f"           Side lengths: [{metadata['min_side_arcsec']:.1f}, {metadata['max_side_arcsec']:.1f}] arcsec")
    print(f"           Mean ratios: [{metadata['mean_ratio_1']:.3f}, {metadata['mean_ratio_2']:.3f}]")
    
    return triangle_features, triangle_indices, triangle_sides, metadata


# ==================== BUILD KD-TREE ====================

def build_kdtree(triangle_features):
    """Build KD-tree for efficient pattern matching"""
    print(f"\n[KDTree] Building KD-tree for fast pattern matching...")
    
    start_time = time.time()
    kdtree = KDTree(triangle_features)
    elapsed = time.time() - start_time
    
    print(f"         ✓ KD-tree built in {elapsed:.3f}s")
    print(f"         Ready for A3 matching (use smaller MATCH_RADIUS)")
    
    return kdtree


# ==================== VISUALIZATION ====================

def visualize_patterns(triangle_features, df, unit_vectors, triangle_indices, triangle_sides):
    """Create visualization of pattern generation"""
    print(f"\n[Visualize] Creating visualization plots...")
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Plot 1: Feature space
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.hexbin(triangle_features[:, 0], triangle_features[:, 1], 
               gridsize=50, cmap='Blues', mincnt=1)
    ax1.set_xlabel('Ratio 1 (d_small / d_large)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Ratio 2 (d_mid / d_large)', fontsize=12, fontweight='bold')
    ax1.set_title(f'Triangle Feature Space ({len(triangle_features):,} patterns)', 
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    
    # Plot 2: Star brightness
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(df['magnitude'], bins=20, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Magnitude', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax2.set_title('Star Brightness', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Sky coverage
    ax3 = fig.add_subplot(gs[1, :], projection='aitoff')
    ra_rad = np.deg2rad(df['ra'].values - 180)
    dec_rad = np.deg2rad(df['dec'].values)
    scatter = ax3.scatter(ra_rad, dec_rad, c=df['magnitude'], s=50, 
                          cmap='viridis_r', edgecolors='black', linewidths=0.5)
    ax3.set_title('Star Distribution on Sky (ICRS)', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax3, label='Magnitude', orientation='horizontal', pad=0.05)
    
    # Plot 4: Triangle side lengths
    ax4 = fig.add_subplot(gs[2, 0])
    sides_arcsec = np.rad2deg(triangle_sides.flatten()) * 3600
    ax4.hist(sides_arcsec, bins=50, color='coral', edgecolor='black', alpha=0.7)
    ax4.set_xlabel('Side Length (arcsec)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax4.set_title('Triangle Side Lengths', fontsize=12, fontweight='bold')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Plot 5: Ratio distributions
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.hist(triangle_features[:, 0], bins=50, alpha=0.6, label='Ratio 1', color='blue', edgecolor='black')
    ax5.hist(triangle_features[:, 1], bins=50, alpha=0.6, label='Ratio 2', color='red', edgecolor='black')
    ax5.set_xlabel('Ratio Value', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax5.set_title('Ratio Distributions', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Plot 6: Sample triangles
    ax6 = fig.add_subplot(gs[2, 2])
    x_plot = unit_vectors[:, 0]
    y_plot = unit_vectors[:, 1]
    ax6.scatter(x_plot, y_plot, c='lightgray', s=30, alpha=0.5, zorder=1)
    
    for idx in range(min(10, len(triangle_indices))):
        i, j, k = triangle_indices[idx]
        pts = np.array([[x_plot[i], y_plot[i]],
                       [x_plot[j], y_plot[j]],
                       [x_plot[k], y_plot[k]]])
        triangle = plt.Polygon(pts, fill=False, edgecolor=plt.cm.tab20(idx % 20),
                              linewidth=2, alpha=0.8, zorder=2)
        ax6.add_patch(triangle)
    
    ax6.set_xlabel('Unit Vector X', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Unit Vector Y', fontsize=11, fontweight='bold')
    ax6.set_title('Sample Triangles (first 10)', fontsize=12, fontweight='bold')
    ax6.set_aspect('equal')
    ax6.grid(True, alpha=0.3)
    
    plt.savefig('A2_catalog_patterns_fixed.png', dpi=150, bbox_inches='tight')
    print(f"         ✓ Saved: A2_catalog_patterns_fixed.png")
    plt.show()


# ==================== SAVE OUTPUTS ====================

def save_outputs(df, triangle_features, triangle_indices, kdtree, metadata):
    """Save outputs for A3"""
    print(f"\n[Save] Saving outputs for A3...")
    
    df.to_csv("A2_catalog_stars_used.csv", index=False)
    print(f"       ✓ A2_catalog_stars_used.csv ({len(df)} stars)")
    
    tri_df = pd.DataFrame({
        'ratio_1': triangle_features[:, 0],
        'ratio_2': triangle_features[:, 1],
        'star_i': triangle_indices[:, 0],
        'star_j': triangle_indices[:, 1],
        'star_k': triangle_indices[:, 2]
    })
    tri_df.to_csv("A2_catalog_triangle_features.csv", index=False)
    print(f"       ✓ A2_catalog_triangle_features.csv ({len(tri_df):,} patterns)")
    
    np.savez_compressed(
        'A2_catalog_patterns.npz',
        features=triangle_features,
        indices=triangle_indices,
        star_ra=df['ra'].values,
        star_dec=df['dec'].values,
        star_mag=df['magnitude'].values,
        metadata=metadata
    )
    print(f"       ✓ A2_catalog_patterns.npz")
    
    with open('A2_metadata.txt', 'w') as f:
        f.write("A2 PATTERN GENERATION METADATA (FIXED PARAMETERS)\n")
        f.write("="*50 + "\n\n")
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")
    print(f"       ✓ A2_metadata.txt")


# ==================== MAIN ====================

def main():
    df = load_catalog(CATALOG_CSV, N_STARS)
    unit_vectors = convert_to_unit_vectors(df)
    
    triangle_features, triangle_indices, triangle_sides, metadata = create_triangle_patterns(
        unit_vectors, df, MIN_TRIANGLE_ARCSEC, COLLINEARITY_THRESHOLD, MAX_TRIANGLES
    )
    
    kdtree = build_kdtree(triangle_features)
    visualize_patterns(triangle_features, df, unit_vectors, triangle_indices, triangle_sides)
    save_outputs(df, triangle_features, triangle_indices, kdtree, metadata)
    
    print("\n" + "="*70)
    print("✓ STEP A2 COMPLETE (FIXED PARAMETERS)")
    print("="*70)
    print(f"\nSummary:")
    print(f"  Stars used: {len(df)}")
    print(f"  Patterns created: {len(triangle_features):,}")
    print(f"  Min triangle side: {MIN_TRIANGLE_ARCSEC:.1f} arcsec")
    print(f"\n⚠ IMPORTANT: In A3, use MATCH_RADIUS = 0.001 or 0.002")
    print(f"              (Much stricter than before!)")


if __name__ == "__main__":
    main()


# """
# A2: Create Geometric Patterns from Star Catalog 
# ===================================================================

# This combines the best aspects of both approaches:
# - Unit vector geometry (accurate angular distances)
# - Optimal ratio definition (divide by smallest side)
# - KD-tree for fast matching
# - Comprehensive visualization and validation

# """

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from itertools import combinations
# from astropy.coordinates import SkyCoord
# import astropy.units as u
# from scipy.spatial import KDTree
# import time

# # ==================== CONFIGURATION ====================

# CATALOG_CSV = "final_gaia_catalog_ra_dec_mag.csv"
# N_STARS = 50                    # Brightest stars to use
# MIN_TRIANGLE_ARCSEC = 20.0      # Reject very small triangles (arcsec)
# MAX_TRIANGLES = 15000           # None = use all, or set limit (e.g., 10000)


# # ==================== LOAD CATALOG ====================

# def load_catalog(catalog_file, n_stars):
#     """Load GAIA catalog and select brightest stars"""
#     print("="*70)
#     print("STEP A2: CREATE CATALOG PATTERNS (IMPROVED)")
#     print("="*70)
    
#     print(f"\n[Load] Reading catalog from {catalog_file}...")
#     df = pd.read_csv(catalog_file)
#     print(f"       Total stars in catalog: {len(df)}")
    
#     # Sort by brightness (lower magnitude = brighter)
#     df = df.sort_values("magnitude").reset_index(drop=True)
#     df = df.iloc[:n_stars].copy()
    
#     print(f"       Using {len(df)} brightest stars")
#     print(f"       Magnitude range: [{df['magnitude'].min():.2f}, {df['magnitude'].max():.2f}]")
#     print(f"       RA range: [{df['ra'].min():.3f}°, {df['ra'].max():.3f}°]")
#     print(f"       DEC range: [{df['dec'].min():.3f}°, {df['dec'].max():.3f}°]")
    
#     return df


# # ==================== UNIT VECTOR CONVERSION ====================

# def convert_to_unit_vectors(df):
#     """
#     Convert RA/DEC to 3D Cartesian unit vectors
    
#     This is the CORRECT way to compute angular distances on a sphere.
#     Unit vectors live on the celestial sphere and angular distance = arccos(v1·v2)
    
#     Advantages over tangent plane projection:
#     - Exact angular distances (no approximation)
#     - Works for large FOV
#     - No singularities at poles
#     """
#     print(f"\n[Convert] Converting {len(df)} stars to unit vectors...")
    
#     coords = SkyCoord(
#         ra=df["ra"].values * u.deg,
#         dec=df["dec"].values * u.deg,
#         frame="icrs"
#     )
    
#     # Extract Cartesian unit vectors
#     unit_vectors = np.vstack([
#         coords.cartesian.x.value,
#         coords.cartesian.y.value,
#         coords.cartesian.z.value
#     ]).T
    
#     # Verify they're unit vectors
#     norms = np.linalg.norm(unit_vectors, axis=1)
#     assert np.allclose(norms, 1.0), "Unit vectors must have norm=1"
    
#     print(f"          ✓ Converted to unit vectors (shape: {unit_vectors.shape})")
    
#     return unit_vectors


# # ==================== TRIANGLE PATTERN CREATION ====================

# def create_triangle_patterns(unit_vectors, df, min_angle_arcsec, max_triangles=None):
#     """
#     Create triangle patterns with scale-invariant features
    
#     Uses bounded ratios (small/large, mid/large) as standard in
#     star tracker literature. Bounded [0,1] features are:
#     - More noise-stable (don't amplify errors)
#     - KD-tree friendly (bounded search space)
#     - Standard in NASA/ESA flight systems
    
#     Returns:
#     --------
#     features : Nx2 array of [ratio_1, ratio_2]
#     indices : Nx3 array of star indices for each triangle
#     metadata : dict with additional info
#     """
#     print(f"\n[Patterns] Generating triangle patterns...")
#     print(f"           Minimum triangle side: {min_angle_arcsec:.1f} arcsec")
    
#     n_stars = len(unit_vectors)
#     n_possible = n_stars * (n_stars - 1) * (n_stars - 2) // 6
#     print(f"           Possible triangles: {n_possible:,} (from {n_stars} stars)")
    
#     if max_triangles:
#         print(f"           Limiting to: {max_triangles:,} triangles")
    
#     min_angle_rad = np.deg2rad(min_angle_arcsec / 3600.0)
    
#     triangle_features = []
#     triangle_indices = []
#     triangle_sides = []
    
#     start_time = time.time()
#     count = 0
    
#     for (i, j, k) in combinations(range(n_stars), 3):
#         if max_triangles and count >= max_triangles:
#             break
        
#         v1 = unit_vectors[i]
#         v2 = unit_vectors[j]
#         v3 = unit_vectors[k]
        
#         # Compute angular distances (radians) using dot product
#         # Angular distance = arccos(v1 · v2)
#         d12 = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
#         d23 = np.arccos(np.clip(np.dot(v2, v3), -1.0, 1.0))
#         d31 = np.arccos(np.clip(np.dot(v3, v1), -1.0, 1.0))
        
#         sides = np.array([d12, d23, d31])
#         sides.sort()  # d1 ≤ d2 ≤ d3
        
#         # Filter 1: Reject very small triangles
#         if sides[0] < min_angle_rad:
#             continue
        
#         # Filter 2: Reject nearly collinear triangles
#         # For a valid triangle: d1 + d2 > d3 (triangle inequality)
#         # We require: d1 + d2 > 1.01 * d3 (at least 1% margin)
#         if sides[0] + sides[1] < 1.01 * sides[2]:
#             continue
        
#         # Divide by LARGEST side to get bounded ratios [0, 1]
#         # This is standard in star tracker literature (NASA/ESA)
#         # Bounded features are more KD-tree friendly and noise-stable
#         ratio_1 = sides[0] / sides[2]  # small / large ∈ (0, 1]
#         ratio_2 = sides[1] / sides[2]  # mid / large ∈ (0, 1]
        
#         triangle_features.append([ratio_1, ratio_2])
#         triangle_indices.append([i, j, k])
#         triangle_sides.append(sides)
        
#         count += 1
        
#         # Progress indicator
#         if count % 5000 == 0:
#             print(f"           ... {count:,} patterns created", end='\r')
    
#     elapsed = time.time() - start_time
    
#     triangle_features = np.array(triangle_features)
#     triangle_indices = np.array(triangle_indices)
#     triangle_sides = np.array(triangle_sides)
    
#     print(f"\n           ✓ Created {len(triangle_features):,} valid patterns in {elapsed:.2f}s")
    
#     # Compute statistics
#     metadata = {
#         'n_patterns': len(triangle_features),
#         'n_stars_used': n_stars,
#         'min_side_arcsec': np.rad2deg(triangle_sides[:, 0].min()) * 3600,
#         'max_side_arcsec': np.rad2deg(triangle_sides[:, 2].max()) * 3600,
#         'mean_ratio_1': triangle_features[:, 0].mean(),
#         'mean_ratio_2': triangle_features[:, 1].mean(),
#     }
    
#     print(f"           Side lengths: [{metadata['min_side_arcsec']:.1f}, {metadata['max_side_arcsec']:.1f}] arcsec")
#     print(f"           Mean ratios: [{metadata['mean_ratio_1']:.2f}, {metadata['mean_ratio_2']:.2f}]")
    
#     return triangle_features, triangle_indices, triangle_sides, metadata


# # ==================== BUILD KD-TREE ====================

# def build_kdtree(triangle_features):
#     """
#     Build KD-tree for efficient nearest-neighbor search in feature space
    
#     KD-tree enables:
#     - O(log N) search time (vs O(N) linear search)
#     - Continuous tolerance (vs discrete hash bins)
#     - Guaranteed to find all matches within radius
#     """
#     print(f"\n[KDTree] Building KD-tree for fast pattern matching...")
    
#     start_time = time.time()
#     kdtree = KDTree(triangle_features)
#     elapsed = time.time() - start_time
    
#     print(f"         ✓ KD-tree built in {elapsed:.3f}s")
#     print(f"         Ready for A3 matching with query_radius()")
    
#     return kdtree


# # ==================== VISUALIZATION ====================

# def visualize_patterns(triangle_features, df, unit_vectors, triangle_indices, triangle_sides):
#     """Create comprehensive visualization of pattern generation"""
#     print(f"\n[Visualize] Creating visualization plots...")
    
#     fig = plt.figure(figsize=(16, 12))
#     gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
#     # Plot 1: Feature space distribution
#     ax1 = fig.add_subplot(gs[0, :2])
#     ax1.hexbin(triangle_features[:, 0], triangle_features[:, 1], 
#                gridsize=50, cmap='Blues', mincnt=1)
#     ax1.set_xlabel('Ratio 1 (d_small / d_large)', fontsize=12, fontweight='bold')
#     ax1.set_ylabel('Ratio 2 (d_mid / d_large)', fontsize=12, fontweight='bold')
#     ax1.set_title(f'Triangle Feature Space ({len(triangle_features):,} patterns)', 
#                   fontsize=14, fontweight='bold')
#     ax1.grid(True, alpha=0.3)
#     ax1.set_xlim(0.0, 1.0)
#     ax1.set_ylim(0.0, 1.0)
    
#     # Plot 2: Star brightness distribution
#     ax2 = fig.add_subplot(gs[0, 2])
#     ax2.hist(df['magnitude'], bins=30, color='skyblue', edgecolor='black')
#     ax2.set_xlabel('Magnitude', fontsize=11, fontweight='bold')
#     ax2.set_ylabel('Count', fontsize=11, fontweight='bold')
#     ax2.set_title('Star Brightness', fontsize=12, fontweight='bold')
#     ax2.grid(True, alpha=0.3, axis='y')
    
#     # Plot 3: Sky coverage (Aitoff projection)
#     ax3 = fig.add_subplot(gs[1, :], projection='aitoff')
#     ra_rad = np.deg2rad(df['ra'].values - 180)  # Center at 0
#     dec_rad = np.deg2rad(df['dec'].values)
#     scatter = ax3.scatter(ra_rad, dec_rad, c=df['magnitude'], s=50, 
#                           cmap='viridis_r', edgecolors='black', linewidths=0.5)
#     ax3.set_title('Star Distribution on Sky (ICRS)', fontsize=14, fontweight='bold')
#     ax3.grid(True, alpha=0.3)
#     plt.colorbar(scatter, ax=ax3, label='Magnitude', orientation='horizontal', pad=0.05)
    
#     # Plot 4: Triangle side length distribution
#     ax4 = fig.add_subplot(gs[2, 0])
#     sides_arcsec = np.rad2deg(triangle_sides.flatten()) * 3600
#     ax4.hist(sides_arcsec, bins=50, color='coral', edgecolor='black', alpha=0.7)
#     ax4.set_xlabel('Side Length (arcsec)', fontsize=11, fontweight='bold')
#     ax4.set_ylabel('Count', fontsize=11, fontweight='bold')
#     ax4.set_title('Triangle Side Lengths', fontsize=12, fontweight='bold')
#     ax4.set_yscale('log')
#     ax4.grid(True, alpha=0.3, axis='y')
    
#     # Plot 5: Ratio distributions
#     ax5 = fig.add_subplot(gs[2, 1])
#     ax5.hist(triangle_features[:, 0], bins=50, alpha=0.6, label='Ratio 1', color='blue', edgecolor='black')
#     ax5.hist(triangle_features[:, 1], bins=50, alpha=0.6, label='Ratio 2', color='red', edgecolor='black')
#     ax5.set_xlabel('Ratio Value', fontsize=11, fontweight='bold')
#     ax5.set_ylabel('Count', fontsize=11, fontweight='bold')
#     ax5.set_title('Ratio Distributions', fontsize=12, fontweight='bold')
#     ax5.legend()
#     ax5.grid(True, alpha=0.3, axis='y')
    
#     # Plot 6: Sample triangles visualization
#     ax6 = fig.add_subplot(gs[2, 2])
#     # Project to 2D for visualization (simple orthographic)
#     x_plot = unit_vectors[:, 0]
#     y_plot = unit_vectors[:, 1]
#     ax6.scatter(x_plot, y_plot, c='lightgray', s=30, alpha=0.5, zorder=1)
    
#     # Draw first 15 triangles
#     for idx in range(min(15, len(triangle_indices))):
#         i, j, k = triangle_indices[idx]
#         pts = np.array([[x_plot[i], y_plot[i]],
#                        [x_plot[j], y_plot[j]],
#                        [x_plot[k], y_plot[k]]])
#         triangle = plt.Polygon(pts, fill=False, edgecolor=plt.cm.tab20(idx % 20),
#                               linewidth=1.5, alpha=0.7, zorder=2)
#         ax6.add_patch(triangle)
    
#     ax6.set_xlabel('Unit Vector X', fontsize=11, fontweight='bold')
#     ax6.set_ylabel('Unit Vector Y', fontsize=11, fontweight='bold')
#     ax6.set_title('Sample Triangles (first 15)', fontsize=12, fontweight='bold')
#     ax6.set_aspect('equal')
#     ax6.grid(True, alpha=0.3)
    
#     plt.savefig('A2_catalog_patterns_visualization.png', dpi=150, bbox_inches='tight')
#     print(f"         ✓ Saved: A2_catalog_patterns_visualization.png")
#     plt.show()


# # ==================== SAVE OUTPUTS ====================

# def save_outputs(df, triangle_features, triangle_indices, kdtree, metadata):
#     """Save all outputs required for A3"""
#     print(f"\n[Save] Saving outputs for A3...")
    
#     # 1. Save star catalog used
#     df.to_csv("A2_catalog_stars_used.csv", index=False)
#     print(f"       ✓ A2_catalog_stars_used.csv ({len(df)} stars)")
    
#     # 2. Save triangle feature table
#     tri_df = pd.DataFrame({
#         'ratio_1': triangle_features[:, 0],
#         'ratio_2': triangle_features[:, 1],
#         'star_i': triangle_indices[:, 0],
#         'star_j': triangle_indices[:, 1],
#         'star_k': triangle_indices[:, 2]
#     })
#     tri_df.to_csv("A2_catalog_triangle_features.csv", index=False)
#     print(f"       ✓ A2_catalog_triangle_features.csv ({len(tri_df):,} patterns)")
    
#     # 3. Save binary format (faster loading in A3)
#     np.savez_compressed(
#         'A2_catalog_patterns.npz',
#         features=triangle_features,
#         indices=triangle_indices,
#         star_ra=df['ra'].values,
#         star_dec=df['dec'].values,
#         star_mag=df['magnitude'].values,
#         metadata=metadata
#     )
#     print(f"       ✓ A2_catalog_patterns.npz (binary, fast loading)")
    
#     # 4. Save metadata summary
#     with open('A2_metadata.txt', 'w') as f:
#         f.write("A2 PATTERN GENERATION METADATA\n")
#         f.write("="*50 + "\n\n")
#         for key, value in metadata.items():
#             f.write(f"{key}: {value}\n")
#     print(f"       ✓ A2_metadata.txt")


# # ==================== MAIN EXECUTION ====================

# def main():
#     # Load catalog
#     df = load_catalog(CATALOG_CSV, N_STARS)
    
#     # Convert to unit vectors (CRITICAL: use sphere geometry)
#     unit_vectors = convert_to_unit_vectors(df)
    
#     # Generate triangle patterns
#     triangle_features, triangle_indices, triangle_sides, metadata = create_triangle_patterns(
#         unit_vectors, df, MIN_TRIANGLE_ARCSEC, MAX_TRIANGLES
#     )
    
#     # Build KD-tree for A3 matching
#     kdtree = build_kdtree(triangle_features)
    
#     # Visualize results
#     visualize_patterns(triangle_features, df, unit_vectors, triangle_indices, triangle_sides)
    
#     # Save outputs
#     save_outputs(df, triangle_features, triangle_indices, kdtree, metadata)
    
#     print("\n" + "="*70)
#     print("✓ STEP A2 COMPLETE!")
#     print("="*70)
#     print(f"\nSummary:")
#     print(f"  Stars used: {len(df)}")
#     print(f"  Patterns created: {len(triangle_features):,}")
#     print(f"  Feature range: Ratio1=[{triangle_features[:,0].min():.2f}, {triangle_features[:,0].max():.2f}]")
#     print(f"                 Ratio2=[{triangle_features[:,1].min():.2f}, {triangle_features[:,1].max():.2f}]")
#     print(f"\nFiles generated:")
#     print(f"  1. A2_catalog_stars_used.csv")
#     print(f"  2. A2_catalog_triangle_features.csv")
#     print(f"  3. A2_catalog_patterns.npz")
#     print(f"  4. A2_catalog_patterns_visualization.png")
#     print(f"  5. A2_metadata.txt")
#     print(f"\n✓ Ready for A3: Star Matching!")


# if __name__ == "__main__":
#     main()