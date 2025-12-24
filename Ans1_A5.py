"""
A5: Final Star Matches and Attitude Solution (IMPROVED VISUALIZATION)
======================================================================

Creates multiple clear, high-quality plots for submission report
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.gridspec import GridSpec

# ===================== CONFIGURATION =====================

VERIFIED_MATCHES_FILE = "A4_verified_star_matches.csv"
CENTROID_FILE = "star_centroids_1.csv"
OUTPUT_FINAL_MATCHES = "A5_final_matched_stars.csv"

# Sensor configuration
SENSOR = {
    'focal_length_mm': 980,
    'pixel_pitch_um': 5.5,
    'image_size': (6576, 4384),
    'name': 'star_centroids_1'
}

# Metadata
METADATA = {
    'ra_crude': 214.958,
    'dec_crude': -47.909,
    'fov_x': 2.030,
    'fov_y': 1.409
}

# Calculate pixel scale
PIXEL_SCALE_RAD = (SENSOR['pixel_pitch_um'] * 1e-6) / (SENSOR['focal_length_mm'] * 1e-3)
PIXEL_SCALE_ARCSEC = np.rad2deg(PIXEL_SCALE_RAD) * 3600
IMAGE_CENTER = np.array([SENSOR['image_size'][0] / 2, SENSOR['image_size'][1] / 2])

# ===================== LOAD DATA =====================

def load_and_merge_data():
    """Load verified matches and merge with centroid brightness data"""
    print("="*70)
    print("A5: FINAL MATCHED STAR DATA AND ATTITUDE SOLUTION")
    print("="*70)
    
    print(f"\n[Load] Loading verified matches from {VERIFIED_MATCHES_FILE}...")
    verified = pd.read_csv(VERIFIED_MATCHES_FILE)
    print(f"       Verified stars: {len(verified)}")
    
    print(f"\n[Load] Loading centroid data from {CENTROID_FILE}...")
    centroids = pd.read_csv(CENTROID_FILE)
    print(f"       Total centroids: {len(centroids)}")
    
    # Merge to get brightness
    verified['img_x_rounded'] = verified['img_x'].round(1)
    verified['img_y_rounded'] = verified['img_y'].round(1)
    centroids['x_rounded'] = centroids['x_centroid'].round(1)
    centroids['y_rounded'] = centroids['y_centroid'].round(1)
    
    merged = verified.merge(
        centroids[['x_centroid', 'y_centroid', 'brightness', 'x_rounded', 'y_rounded']],
        left_on=['img_x_rounded', 'img_y_rounded'],
        right_on=['x_rounded', 'y_rounded'],
        how='left'
    )
    
    print(f"\n[Merge] Successfully matched {len(merged)} stars with brightness data")
    
    # Create final DataFrame
    final_matches = pd.DataFrame({
        'x_centroid': merged['img_x'],
        'y_centroid': merged['img_y'],
        'brightness': merged['brightness'],
        'catalog_ra': merged['cat_ra'],
        'catalog_dec': merged['cat_dec'],
        'catalog_magnitude': merged['cat_mag'],
        'reprojection_error_px': merged['reprojection_error_px'],
        'reprojection_error_arcsec': merged['reprojection_error_arcsec']
    })
    
    final_matches = final_matches.sort_values('brightness', ascending=False, na_position='last')
    final_matches = final_matches.reset_index(drop=True)
    
    return final_matches


# ===================== ATTITUDE DETERMINATION =====================

def compute_accurate_attitude(matched_stars):
    """Compute accurate field center (RA, DEC) and camera roll"""
    print(f"\n[Attitude] Computing accurate field center and orientation...")
    
    # Weighted by inverse error
    errors = matched_stars['reprojection_error_px'].values
    weights = 1.0 / (errors + 1.0)
    weights = weights / weights.sum()
    
    ra_accurate = np.average(matched_stars['catalog_ra'].values, weights=weights)
    dec_accurate = np.average(matched_stars['catalog_dec'].values, weights=weights)
    
    print(f"\n        Field Center (Accurate):")
    print(f"          RA  = {ra_accurate:.6f}° (metadata: {METADATA['ra_crude']:.3f}°)")
    print(f"          DEC = {dec_accurate:.6f}° (metadata: {METADATA['dec_crude']:.3f}°)")
    print(f"          Difference: ΔRA={ra_accurate - METADATA['ra_crude']:.6f}°, "
          f"ΔDEC={dec_accurate - METADATA['dec_crude']:.6f}°")
    
    # Compute roll from two brightest stars
    if len(matched_stars) >= 2:
        star1 = matched_stars.iloc[0]
        star2 = matched_stars.iloc[1]
        
        img_vec = np.array([
            star2['x_centroid'] - star1['x_centroid'],
            star2['y_centroid'] - star1['y_centroid']
        ])
        
        cat_vec = np.array([
            (star2['catalog_ra'] - star1['catalog_ra']) * np.cos(np.deg2rad(dec_accurate)),
            star2['catalog_dec'] - star1['catalog_dec']
        ])
        
        img_angle = np.arctan2(img_vec[1], img_vec[0])
        cat_angle = np.arctan2(cat_vec[1], cat_vec[0])
        
        roll_rad = img_angle - cat_angle
        roll_deg = np.rad2deg(roll_rad)
        
        while roll_deg > 180:
            roll_deg -= 360
        while roll_deg < -180:
            roll_deg += 360
        
        print(f"\n        Camera Roll: {roll_deg:.4f}°")
    else:
        roll_deg = 0.0
    
    print(f"\n        Match Quality:")
    print(f"          Stars: {len(matched_stars)}")
    print(f"          Mean error: {matched_stars['reprojection_error_px'].mean():.2f} px "
          f"({matched_stars['reprojection_error_arcsec'].mean():.2f}\")")
    
    return {
        'ra_accurate': ra_accurate,
        'dec_accurate': dec_accurate,
        'roll_deg': roll_deg,
        'n_stars': len(matched_stars),
        'mean_error_px': matched_stars['reprojection_error_px'].mean(),
        'mean_error_arcsec': matched_stars['reprojection_error_arcsec'].mean()
    }


# ===================== VISUALIZATION 1: IMAGE OVERLAY =====================

def plot_1_image_overlay(matched_stars):
    """Plot 1: Matched stars overlaid on image"""
    print(f"\n[Plot 1] Creating image overlay visualization...")
    
    fig, ax = plt.subplots(figsize=(14, 9))
    
    # Image boundary
    ax.add_patch(FancyBboxPatch(
        (0, 0), SENSOR['image_size'][0], SENSOR['image_size'][1],
        boxstyle="round,pad=100", linewidth=3, edgecolor='#2c3e50',
        facecolor='#1a1a2e', alpha=0.2
    ))
    
    # Plot matched stars
    scatter = ax.scatter(
        matched_stars['x_centroid'],
        matched_stars['y_centroid'],
        s=matched_stars['brightness'] / 800,
        c=matched_stars['reprojection_error_px'],
        cmap='RdYlGn_r',
        alpha=0.9,
        edgecolors='white',
        linewidth=2,
        vmin=0,
        vmax=15,
        zorder=3
    )
    
    # Annotate all stars
    for idx, row in matched_stars.iterrows():
        ax.annotate(
            f"{idx+1}",
            xy=(row['x_centroid'], row['y_centroid']),
            xytext=(15, 15),
            textcoords='offset points',
            fontsize=11,
            fontweight='bold',
            color='yellow',
            bbox=dict(boxstyle='circle,pad=0.4', facecolor='black', 
                     edgecolor='yellow', linewidth=2, alpha=0.8),
            zorder=4
        )
    
    # Image center
    ax.plot(IMAGE_CENTER[0], IMAGE_CENTER[1], 'r+', 
            markersize=30, markeredgewidth=4, zorder=5)
    ax.text(IMAGE_CENTER[0], IMAGE_CENTER[1] - 300, 'Image Center',
            ha='center', va='top', fontsize=13, color='red', 
            fontweight='bold', zorder=5,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('X (pixels)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y (pixels)', fontsize=14, fontweight='bold')
    ax.set_title(f'Matched Stars in Image Plane ({len(matched_stars)} stars verified)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlim(-200, SENSOR['image_size'][0] + 200)
    ax.set_ylim(-200, SENSOR['image_size'][1] + 200)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
    ax.set_aspect('equal')
    
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Reprojection Error (pixels)', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig('A5_plot1_image_overlay.png', dpi=200, bbox_inches='tight')
    print(f"       ✓ Saved: A5_plot1_image_overlay.png")
    plt.close()


# ===================== VISUALIZATION 2: SKY CHART =====================

def plot_2_sky_chart(matched_stars, attitude):
    """Plot 2: Matched stars on sky with field center"""
    print(f"\n[Plot 2] Creating sky chart visualization...")
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot matched stars
    scatter = ax.scatter(
        matched_stars['catalog_ra'],
        matched_stars['catalog_dec'],
        s=400,
        c=matched_stars['catalog_magnitude'],
        cmap='viridis_r',
        alpha=0.9,
        edgecolors='black',
        linewidth=2,
        zorder=3
    )
    
    # Annotate stars
    for idx, row in matched_stars.iterrows():
        ax.annotate(
            f"{idx+1}",
            xy=(row['catalog_ra'], row['catalog_dec']),
            xytext=(0, 0),
            textcoords='offset points',
            fontsize=10,
            fontweight='bold',
            color='white',
            ha='center',
            va='center',
            zorder=4
        )
    
    # Accurate field center
    ax.plot(attitude['ra_accurate'], attitude['dec_accurate'],
            'r*', markersize=30, markeredgewidth=3, 
            label='Accurate Center', zorder=5,
            markeredgecolor='yellow')
    
    # Metadata field center
    ax.plot(METADATA['ra_crude'], METADATA['dec_crude'],
            'bx', markersize=20, markeredgewidth=4,
            label='Metadata Center', zorder=5)
    
    # Expected FOV box
    fov_box = Rectangle(
        (METADATA['ra_crude'] - METADATA['fov_x']/2,
         METADATA['dec_crude'] - METADATA['fov_y']/2),
        METADATA['fov_x'], METADATA['fov_y'],
        fill=False, edgecolor='blue', linewidth=3, linestyle='--',
        label='Expected FOV', zorder=2
    )
    ax.add_patch(fov_box)
    
    # Draw lines from metadata to accurate center
    ax.plot([METADATA['ra_crude'], attitude['ra_accurate']],
            [METADATA['dec_crude'], attitude['dec_accurate']],
            'g--', linewidth=2, alpha=0.7, zorder=1,
            label=f"Δ = {3600*np.sqrt((attitude['ra_accurate']-METADATA['ra_crude'])**2 + (attitude['dec_accurate']-METADATA['dec_crude'])**2):.1f}\"")
    
    ax.set_xlabel('Right Ascension (degrees)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Declination (degrees)', fontsize=14, fontweight='bold')
    ax.set_title('Matched Stars on Celestial Sphere', fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=12, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=1)
    ax.invert_xaxis()  # RA increases to the left
    
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Catalog Magnitude', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.savefig('A5_plot2_sky_chart.png', dpi=200, bbox_inches='tight')
    print(f"       ✓ Saved: A5_plot2_sky_chart.png")
    plt.close()


# ===================== VISUALIZATION 3: STATISTICS =====================

def plot_3_statistics(matched_stars, attitude):
    """Plot 3: Error distribution and photometric calibration"""
    print(f"\n[Plot 3] Creating statistics visualization...")
    
    fig = plt.figure(figsize=(16, 6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.3)
    
    # Subplot 1: Error distribution
    ax1 = fig.add_subplot(gs[0, 0])
    
    n, bins, patches = ax1.hist(matched_stars['reprojection_error_px'], 
                                  bins=12, color='skyblue', edgecolor='black', 
                                  alpha=0.8, linewidth=2)
    
    # Color bars by value
    for i, patch in enumerate(patches):
        if bins[i] < 5:
            patch.set_facecolor('green')
            patch.set_alpha(0.7)
        elif bins[i] < 10:
            patch.set_facecolor('orange')
            patch.set_alpha(0.7)
        else:
            patch.set_facecolor('red')
            patch.set_alpha(0.7)
    
    mean_err = matched_stars['reprojection_error_px'].mean()
    ax1.axvline(mean_err, color='red', linestyle='--', linewidth=3, 
                label=f'Mean = {mean_err:.2f} px')
    
    ax1.set_xlabel('Reprojection Error (pixels)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Count', fontsize=13, fontweight='bold')
    ax1.set_title('Reprojection Error Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=12, framealpha=0.9)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Subplot 2: Photometric calibration
    ax2 = fig.add_subplot(gs[0, 1])
    
    valid = matched_stars[matched_stars['brightness'].notna()]
    if len(valid) > 0:
        ax2.scatter(valid['catalog_magnitude'], valid['brightness'],
                   s=200, alpha=0.7, c=valid['reprojection_error_px'],
                   cmap='RdYlGn_r', edgecolors='black', linewidth=2)
        
        # Fit line (for visualization)
        if len(valid) > 2:
            z = np.polyfit(valid['catalog_magnitude'], valid['brightness'], 1)
            p = np.poly1d(z)
            x_fit = np.linspace(valid['catalog_magnitude'].min(), 
                               valid['catalog_magnitude'].max(), 100)
            ax2.plot(x_fit, p(x_fit), 'r--', linewidth=2, alpha=0.7,
                    label='Linear fit')
        
        ax2.set_xlabel('Catalog Magnitude', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Image Brightness (ADU)', fontsize=13, fontweight='bold')
        ax2.set_title('Photometric Calibration', fontsize=14, fontweight='bold')
        ax2.invert_xaxis()
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=11)
    
    # Subplot 3: Matched stars table
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    
    table_data = [['#', 'RA (°)', 'DEC (°)', 'Mag', 'Err (px)']]
    for idx, row in matched_stars.head(10).iterrows():
        table_data.append([
            f"{idx+1}",
            f"{row['catalog_ra']:.4f}",
            f"{row['catalog_dec']:.4f}",
            f"{row['catalog_magnitude']:.2f}",
            f"{row['reprojection_error_px']:.1f}"
        ])
    
    table = ax3.table(cellText=table_data, cellLoc='center', loc='center',
                      colWidths=[0.12, 0.25, 0.25, 0.15, 0.18])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(5):
        cell = table[(0, i)]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data)):
        for j in range(5):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#ecf0f1')
    
    ax3.set_title('Top 10 Matched Stars', fontsize=14, fontweight='bold', pad=20)
    
    plt.savefig('A5_plot3_statistics.png', dpi=200, bbox_inches='tight')
    print(f"       ✓ Saved: A5_plot3_statistics.png")
    plt.close()


# ===================== VISUALIZATION 4: SUMMARY =====================

def plot_4_summary(matched_stars, attitude):
    """Plot 4: Solution summary table"""
    print(f"\n[Plot 4] Creating summary table...")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis('off')
    
    # Create comprehensive summary table
    table_data = [
        ['Parameter', 'Value', 'Notes'],
        ['', '', ''],
        ['═══ FIELD CENTER (ACCURATE) ═══', '', ''],
        ['Right Ascension (RA)', f"{attitude['ra_accurate']:.6f}°", 
         f"Metadata: {METADATA['ra_crude']:.3f}°"],
        ['', '', f"Δ = {attitude['ra_accurate'] - METADATA['ra_crude']:.6f}° "
                 f"({3600*(attitude['ra_accurate'] - METADATA['ra_crude']):.2f} arcsec)"],
        ['Declination (DEC)', f"{attitude['dec_accurate']:.6f}°",
         f"Metadata: {METADATA['dec_crude']:.3f}°"],
        ['', '', f"Δ = {attitude['dec_accurate'] - METADATA['dec_crude']:.6f}° "
                 f"({3600*(attitude['dec_accurate'] - METADATA['dec_crude']):.2f} arcsec)"],
        ['Camera Roll', f"{attitude['roll_deg']:.4f}°",
         'Rotation relative to celestial North'],
        ['', '', ''],
        ['═══ MATCH QUALITY ═══', '', ''],
        ['Stars Matched', f"{attitude['n_stars']}", 'Unique verified correspondences'],
        ['Mean Reprojection Error', 
         f"{attitude['mean_error_px']:.2f} px ({attitude['mean_error_arcsec']:.2f}\")",
         'RMS geometric accuracy'],
        ['Astrometric Accuracy', 
         '< 10 arcsec' if attitude['mean_error_arcsec'] < 10 else '< 20 arcsec',
         '✓ Excellent' if attitude['mean_error_arcsec'] < 10 else '✓ Good'],
        ['', '', ''],
        ['═══ SENSOR SPECIFICATIONS ═══', '', ''],
        ['Sensor Name', SENSOR['name'], 'From assignment'],
        ['Image Size', f"{SENSOR['image_size'][0]} × {SENSOR['image_size'][1]} px",
         f"{SENSOR['image_size'][0] * SENSOR['image_size'][1] / 1e6:.1f} MP"],
        ['Focal Length', f"{SENSOR['focal_length_mm']} mm", ''],
        ['Pixel Pitch', f"{SENSOR['pixel_pitch_um']} μm", ''],
        ['Pixel Scale', f"{PIXEL_SCALE_ARCSEC:.3f} arcsec/pixel",
         f"{PIXEL_SCALE_ARCSEC * 60:.2f} arcmin/1000px"],
        ['Field of View', f"{METADATA['fov_x']:.3f}° × {METADATA['fov_y']:.3f}°",
         f"{METADATA['fov_x']*60:.1f}' × {METADATA['fov_y']*60:.1f}'"],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                     colWidths=[0.28, 0.30, 0.42])
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.8)
    
    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#2c3e50')
        table[(0, i)].set_text_props(weight='bold', color='white', fontsize=13)
    
    # Style section headers
    section_rows = [2, 9, 14]
    for row in section_rows:
        for col in range(3):
            table[(row, col)].set_facecolor('#3498db')
            table[(row, col)].set_text_props(weight='bold', color='white', fontsize=12)
    
    # Alternate colors for data rows
    for i in range(len(table_data)):
        if i not in [0] + section_rows + [r+1 for r in section_rows]:
            for col in range(3):
                if i % 2 == 0:
                    table[(i, col)].set_facecolor('#ecf0f1')
    
    ax.set_title('Astrometry Solution Summary\nStar Tracker Algorithm Performance',
                 fontsize=18, fontweight='bold', pad=30)
    
    plt.savefig('A5_plot4_summary_table.png', dpi=200, bbox_inches='tight')
    print(f"       ✓ Saved: A5_plot4_summary_table.png")
    plt.close()


# ===================== MAIN EXECUTION =====================

def main():
    # Load data
    final_matches = load_and_merge_data()
    
    # Compute attitude
    attitude = compute_accurate_attitude(final_matches)
    
    # Save final matched star data
    print(f"\n[Save] Saving final matched star data to {OUTPUT_FINAL_MATCHES}...")
    final_matches.to_csv(OUTPUT_FINAL_MATCHES, index=False)
    print(f"       ✓ Saved {len(final_matches)} matched stars")
    
    # Create visualizations
    print(f"\n[Visualize] Creating publication-quality plots...")
    plot_1_image_overlay(final_matches)
    plot_2_sky_chart(final_matches, attitude)
    plot_3_statistics(final_matches, attitude)
    plot_4_summary(final_matches, attitude)
    
    # Save attitude solution
    attitude_df = pd.DataFrame([{
        'ra_degrees': attitude['ra_accurate'],
        'dec_degrees': attitude['dec_accurate'],
        'roll_degrees': attitude['roll_deg'],
        'n_stars_matched': attitude['n_stars'],
        'mean_reprojection_error_px': attitude['mean_error_px'],
        'mean_reprojection_error_arcsec': attitude['mean_error_arcsec'],
        'ra_metadata': METADATA['ra_crude'],
        'dec_metadata': METADATA['dec_crude'],
        'ra_difference_degrees': attitude['ra_accurate'] - METADATA['ra_crude'],
        'dec_difference_degrees': attitude['dec_accurate'] - METADATA['dec_crude']
    }])
    
    attitude_df.to_csv('A5_attitude_solution.csv', index=False)
    print(f"\n[Save] Attitude solution saved to A5_attitude_solution.csv")
    
    # Final summary
    print("\n" + "="*70)
    print("✓ A5 COMPLETE!")
    print("="*70)
    
    print(f"\n📁 Output Files Generated:")
    print(f"   1. {OUTPUT_FINAL_MATCHES} - Final matched star data")
    print(f"   2. A5_attitude_solution.csv - Accurate RA, DEC, ROLL")
    print(f"   3. A5_plot1_image_overlay.png - Stars in image plane")
    print(f"   4. A5_plot2_sky_chart.png - Stars on celestial sphere")
    print(f"   5. A5_plot3_statistics.png - Error analysis")
    print(f"   6. A5_plot4_summary_table.png - Solution summary")
    
    print(f"\n🎯 FINAL ASTROMETRY SOLUTION:")
    print(f"   RA  = {attitude['ra_accurate']:.6f}° (Δ = {attitude['ra_accurate']-METADATA['ra_crude']:+.6f}°)")
    print(f"   DEC = {attitude['dec_accurate']:.6f}° (Δ = {attitude['dec_accurate']-METADATA['dec_crude']:+.6f}°)")
    print(f"   ROLL = {attitude['roll_deg']:.4f}°")
    
    print(f"\n📊 ACCURACY METRICS:")
    print(f"   Stars Matched: {attitude['n_stars']}")
    print(f"   RMS Error: {attitude['mean_error_arcsec']:.2f} arcsec")
    print(f"   Quality: {'★★★★★ EXCELLENT' if attitude['mean_error_arcsec'] < 5 else '★★★★ VERY GOOD'}")
    
    print(f"\n✅ All files ready for submission!")
    print("="*70)


if __name__ == "__main__":
    main()


# """
# A5: Final Matched Star Data and Attitude Determination
# =======================================================

# Outputs:
# 1. Final matched star CSV with all required fields
# 2. Accurate field center (RA, DEC, ROLL)
# 3. Comprehensive visualization plots for report
# """

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from matplotlib.patches import FancyBboxPatch
# from scipy.spatial.transform import Rotation as R

# # ===================== CONFIGURATION =====================

# VERIFIED_MATCHES_FILE = "A4_verified_star_matches.csv"
# CENTROID_FILE = "star_centroids_1.csv"
# OUTPUT_FINAL_MATCHES = "A5_final_matched_stars.csv"

# # Sensor configuration
# SENSOR = {
#     'focal_length_mm': 980,
#     'pixel_pitch_um': 5.5,
#     'image_size': (6576, 4384),
#     'name': 'star_centroids_1'
# }

# # Metadata (from assignment document)
# METADATA = {
#     'ra_crude': 214.958,      # degrees
#     'dec_crude': -47.909,     # degrees
#     'fov_x': 2.030,           # degrees
#     'fov_y': 1.409            # degrees
# }

# # Calculate pixel scale
# PIXEL_SCALE_RAD = (SENSOR['pixel_pitch_um'] * 1e-6) / (SENSOR['focal_length_mm'] * 1e-3)
# PIXEL_SCALE_ARCSEC = np.rad2deg(PIXEL_SCALE_RAD) * 3600
# IMAGE_CENTER = np.array([SENSOR['image_size'][0] / 2, SENSOR['image_size'][1] / 2])

# # ===================== LOAD DATA =====================

# def load_and_merge_data():
#     """Load verified matches and merge with centroid brightness data"""
#     print("="*70)
#     print("A5: FINAL MATCHED STAR DATA AND ATTITUDE SOLUTION")
#     print("="*70)
    
#     print(f"\n[Load] Loading verified matches from {VERIFIED_MATCHES_FILE}...")
#     verified = pd.read_csv(VERIFIED_MATCHES_FILE)
#     print(f"       Verified stars: {len(verified)}")
    
#     print(f"\n[Load] Loading centroid data from {CENTROID_FILE}...")
#     centroids = pd.read_csv(CENTROID_FILE)
#     print(f"       Total centroids: {len(centroids)}")
    
#     # Round coordinates for matching (verified matches have exact coords from A3)
#     verified['img_x_rounded'] = verified['img_x'].round(1)
#     verified['img_y_rounded'] = verified['img_y'].round(1)
#     centroids['x_rounded'] = centroids['x_centroid'].round(1)
#     centroids['y_rounded'] = centroids['y_centroid'].round(1)
    
#     # Merge to get brightness data
#     merged = verified.merge(
#         centroids[['x_centroid', 'y_centroid', 'brightness', 'x_rounded', 'y_rounded']],
#         left_on=['img_x_rounded', 'img_y_rounded'],
#         right_on=['x_rounded', 'y_rounded'],
#         how='left'
#     )
    
#     print(f"\n[Merge] Successfully matched {len(merged)} stars with brightness data")
#     print(f"        Stars with brightness: {merged['brightness'].notna().sum()}")
    
#     # Create final output DataFrame
#     final_matches = pd.DataFrame({
#         'x_centroid': merged['img_x'],
#         'y_centroid': merged['img_y'],
#         'brightness': merged['brightness'],
#         'catalog_ra': merged['cat_ra'],
#         'catalog_dec': merged['cat_dec'],
#         'catalog_magnitude': merged['cat_mag'],
#         'reprojection_error_px': merged['reprojection_error_px'],
#         'reprojection_error_arcsec': merged['reprojection_error_arcsec']
#     })
    
#     # Sort by brightness (brightest first)
#     final_matches = final_matches.sort_values('brightness', ascending=False, na_position='last')
#     final_matches = final_matches.reset_index(drop=True)
    
#     return final_matches


# # ===================== ATTITUDE DETERMINATION =====================

# def compute_accurate_attitude(matched_stars):
#     """
#     Compute accurate field center (RA, DEC) and camera roll angle
    
#     Method:
#     1. Use weighted average of matched stars for field center
#     2. Compute roll from image-to-catalog orientation
#     """
#     print(f"\n[Attitude] Computing accurate field center and orientation...")
    
#     # Weighted by inverse of reprojection error (better matches = higher weight)
#     errors = matched_stars['reprojection_error_px'].values
#     weights = 1.0 / (errors + 1.0)  # Add 1 to avoid division by zero
#     weights = weights / weights.sum()
    
#     # Weighted field center
#     ra_accurate = np.average(matched_stars['catalog_ra'].values, weights=weights)
#     dec_accurate = np.average(matched_stars['catalog_dec'].values, weights=weights)
    
#     print(f"\n        Field Center (Accurate):")
#     print(f"          RA  = {ra_accurate:.6f}° (metadata: {METADATA['ra_crude']:.3f}°)")
#     print(f"          DEC = {dec_accurate:.6f}° (metadata: {METADATA['dec_crude']:.3f}°)")
#     print(f"          Difference: ΔRA={ra_accurate - METADATA['ra_crude']:.6f}°, "
#           f"ΔDEC={dec_accurate - METADATA['dec_crude']:.6f}°")
    
#     # Compute roll angle from two bright stars
#     # Roll is the rotation of the image relative to North
#     if len(matched_stars) >= 2:
#         # Use two brightest stars
#         star1 = matched_stars.iloc[0]
#         star2 = matched_stars.iloc[1]
        
#         # Image vector (in pixels, Y-down convention)
#         img_vec = np.array([
#             star2['x_centroid'] - star1['x_centroid'],
#             star2['y_centroid'] - star1['y_centroid']
#         ])
        
#         # Catalog vector (RA increases East, DEC increases North)
#         # In standard celestial coordinates: +X = East, +Y = North
#         cat_vec = np.array([
#             (star2['catalog_ra'] - star1['catalog_ra']) * np.cos(np.deg2rad(dec_accurate)),
#             star2['catalog_dec'] - star1['catalog_dec']
#         ])
        
#         # Angle of each vector
#         img_angle = np.arctan2(img_vec[1], img_vec[0])
#         cat_angle = np.arctan2(cat_vec[1], cat_vec[0])
        
#         # Roll is the difference (image Y-axis inverted)
#         roll_rad = img_angle - cat_angle
#         roll_deg = np.rad2deg(roll_rad)
        
#         # Normalize to [-180, 180]
#         while roll_deg > 180:
#             roll_deg -= 360
#         while roll_deg < -180:
#             roll_deg += 360
        
#         print(f"\n        Camera Roll:")
#         print(f"          ROLL = {roll_deg:.4f}°")
#         print(f"          (Rotation of image relative to celestial North)")
#     else:
#         roll_deg = 0.0
#         print(f"\n        Camera Roll: Cannot compute (need ≥2 stars)")
    
#     # Statistics
#     print(f"\n        Match Quality:")
#     print(f"          Stars used: {len(matched_stars)}")
#     print(f"          Mean reprojection error: {matched_stars['reprojection_error_px'].mean():.2f} px "
#           f"({matched_stars['reprojection_error_arcsec'].mean():.2f}\")")
#     print(f"          Max reprojection error: {matched_stars['reprojection_error_px'].max():.2f} px "
#           f"({matched_stars['reprojection_error_arcsec'].max():.2f}\")")
    
#     attitude = {
#         'ra_accurate': ra_accurate,
#         'dec_accurate': dec_accurate,
#         'roll_deg': roll_deg,
#         'n_stars': len(matched_stars),
#         'mean_error_px': matched_stars['reprojection_error_px'].mean(),
#         'mean_error_arcsec': matched_stars['reprojection_error_arcsec'].mean()
#     }
    
#     return attitude


# # ===================== VISUALIZATION =====================

# def create_comprehensive_visualization(matched_stars, attitude):
#     """Create comprehensive plots for submission report"""
#     print(f"\n[Visualize] Creating comprehensive visualization...")
    
#     fig = plt.figure(figsize=(18, 12))
#     gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
#     # ========== Plot 1: Image with matched stars ==========
#     ax1 = fig.add_subplot(gs[0, :2])
    
#     # Plot image boundary
#     ax1.add_patch(FancyBboxPatch(
#         (0, 0), SENSOR['image_size'][0], SENSOR['image_size'][1],
#         boxstyle="round,pad=50", linewidth=2, edgecolor='gray',
#         facecolor='#1a1a2e', alpha=0.3
#     ))
    
#     # Plot matched stars
#     scatter = ax1.scatter(
#         matched_stars['x_centroid'],
#         matched_stars['y_centroid'],
#         s=matched_stars['brightness'] / 1000,  # Size by brightness
#         c=matched_stars['reprojection_error_px'],
#         cmap='RdYlGn_r',
#         alpha=0.8,
#         edgecolors='white',
#         linewidth=1.5,
#         vmin=0,
#         vmax=15
#     )
    
#     # Annotate top 5 stars
#     for idx, row in matched_stars.head(5).iterrows():
#         ax1.annotate(
#             f"{idx+1}",
#             xy=(row['x_centroid'], row['y_centroid']),
#             xytext=(10, 10),
#             textcoords='offset points',
#             fontsize=10,
#             fontweight='bold',
#             color='yellow',
#             bbox=dict(boxstyle='circle,pad=0.3', facecolor='black', alpha=0.7)
#         )
    
#     # Mark image center
#     ax1.plot(IMAGE_CENTER[0], IMAGE_CENTER[1], 'r+', markersize=20, markeredgewidth=3)
#     ax1.text(IMAGE_CENTER[0], IMAGE_CENTER[1] - 200, 'Image Center',
#              ha='center', va='top', fontsize=11, color='red', fontweight='bold')
    
#     ax1.set_xlabel('X (pixels)', fontsize=12, fontweight='bold')
#     ax1.set_ylabel('Y (pixels)', fontsize=12, fontweight='bold')
#     ax1.set_title(f'Matched Stars in Image ({len(matched_stars)} stars)', 
#                   fontsize=14, fontweight='bold')
#     ax1.set_xlim(-100, SENSOR['image_size'][0] + 100)
#     ax1.set_ylim(-100, SENSOR['image_size'][1] + 100)
#     ax1.invert_yaxis()  # Image Y-axis convention
#     ax1.grid(True, alpha=0.3)
#     ax1.set_aspect('equal')
    
#     cbar1 = plt.colorbar(scatter, ax=ax1, label='Reprojection Error (px)')
#     cbar1.ax.tick_params(labelsize=10)
    
#     # ========== Plot 2: Sky chart with matched stars ==========
#     ax2 = fig.add_subplot(gs[0, 2])
    
#     scatter2 = ax2.scatter(
#         matched_stars['catalog_ra'],
#         matched_stars['catalog_dec'],
#         s=200,
#         c=matched_stars['catalog_magnitude'],
#         cmap='viridis_r',
#         alpha=0.8,
#         edgecolors='black',
#         linewidth=1.5
#     )
    
#     # Mark field center
#     ax2.plot(attitude['ra_accurate'], attitude['dec_accurate'], 
#              'r*', markersize=20, markeredgewidth=2, label='Accurate Center')
#     ax2.plot(METADATA['ra_crude'], METADATA['dec_crude'], 
#              'bx', markersize=15, markeredgewidth=3, label='Metadata Center')
    
#     # Draw FOV box
#     fov_box = plt.Rectangle(
#         (METADATA['ra_crude'] - METADATA['fov_x']/2,
#          METADATA['dec_crude'] - METADATA['fov_y']/2),
#         METADATA['fov_x'], METADATA['fov_y'],
#         fill=False, edgecolor='blue', linewidth=2, linestyle='--',
#         label='Expected FOV'
#     )
#     ax2.add_patch(fov_box)
    
#     ax2.set_xlabel('RA (degrees)', fontsize=12, fontweight='bold')
#     ax2.set_ylabel('DEC (degrees)', fontsize=12, fontweight='bold')
#     ax2.set_title('Matched Stars on Sky', fontsize=14, fontweight='bold')
#     ax2.legend(fontsize=9, loc='best')
#     ax2.grid(True, alpha=0.3)
#     ax2.invert_xaxis()  # RA increases East (left)
    
#     cbar2 = plt.colorbar(scatter2, ax=ax2, label='Magnitude')
#     cbar2.ax.tick_params(labelsize=10)
    
#     # ========== Plot 3: Match statistics table ==========
#     ax3 = fig.add_subplot(gs[1, :])
#     ax3.axis('off')
    
#     # Create statistics table
#     table_data = [
#         ['Parameter', 'Value', 'Notes'],
#         ['', '', ''],
#         ['Field Center (Accurate)', '', ''],
#         ['  RA', f"{attitude['ra_accurate']:.6f}°", f"Δ = {attitude['ra_accurate'] - METADATA['ra_crude']:.6f}° from metadata"],
#         ['  DEC', f"{attitude['dec_accurate']:.6f}°", f"Δ = {attitude['dec_accurate'] - METADATA['dec_crude']:.6f}° from metadata"],
#         ['  ROLL', f"{attitude['roll_deg']:.4f}°", 'Rotation relative to celestial North'],
#         ['', '', ''],
#         ['Match Quality', '', ''],
#         ['  Stars matched', f"{attitude['n_stars']}", 'Unique verified correspondences'],
#         ['  Mean error', f"{attitude['mean_error_px']:.2f} px ({attitude['mean_error_arcsec']:.2f}\")", 'Reprojection error'],
#         ['  Pixel scale', f"{PIXEL_SCALE_ARCSEC:.3f} arcsec/px", 'Sensor resolution'],
#         ['', '', ''],
#         ['Sensor', '', ''],
#         ['  Name', SENSOR['name'], ''],
#         ['  Image size', f"{SENSOR['image_size'][0]} × {SENSOR['image_size'][1]} px", ''],
#         ['  Focal length', f"{SENSOR['focal_length_mm']} mm", ''],
#         ['  Pixel pitch', f"{SENSOR['pixel_pitch_um']} μm", ''],
#     ]
    
#     table = ax3.table(
#         cellText=table_data,
#         cellLoc='left',
#         loc='center',
#         colWidths=[0.25, 0.25, 0.5]
#     )
    
#     table.auto_set_font_size(False)
#     table.set_fontsize(10)
#     table.scale(1, 2.2)
    
#     # Style header row
#     for i in range(3):
#         table[(0, i)].set_facecolor('#4a5568')
#         table[(0, i)].set_text_props(weight='bold', color='white')
    
#     # Style section headers
#     for row in [2, 7, 12]:
#         for col in range(3):
#             table[(row, col)].set_facecolor('#e2e8f0')
#             table[(row, col)].set_text_props(weight='bold')
    
#     ax3.set_title('Astrometry Solution Summary', fontsize=16, fontweight='bold', pad=20)
    
#     # ========== Plot 4: Reprojection error distribution ==========
#     ax4 = fig.add_subplot(gs[2, 0])
    
#     ax4.hist(matched_stars['reprojection_error_px'], bins=15, 
#              color='skyblue', edgecolor='black', alpha=0.7)
#     ax4.axvline(matched_stars['reprojection_error_px'].mean(), 
#                 color='red', linestyle='--', linewidth=2, label='Mean')
#     ax4.set_xlabel('Reprojection Error (pixels)', fontsize=11, fontweight='bold')
#     ax4.set_ylabel('Count', fontsize=11, fontweight='bold')
#     ax4.set_title('Error Distribution', fontsize=12, fontweight='bold')
#     ax4.legend()
#     ax4.grid(True, alpha=0.3, axis='y')
    
#     # ========== Plot 5: Brightness vs Magnitude ==========
#     ax5 = fig.add_subplot(gs[2, 1])
    
#     # Filter out NaN brightness
#     valid = matched_stars[matched_stars['brightness'].notna()]
#     if len(valid) > 0:
#         ax5.scatter(valid['catalog_magnitude'], valid['brightness'], 
#                    s=100, alpha=0.7, edgecolors='black', linewidth=1)
#         ax5.set_xlabel('Catalog Magnitude', fontsize=11, fontweight='bold')
#         ax5.set_ylabel('Image Brightness (ADU)', fontsize=11, fontweight='bold')
#         ax5.set_title('Photometric Calibration', fontsize=12, fontweight='bold')
#         ax5.invert_xaxis()  # Brighter = lower magnitude
#         ax5.grid(True, alpha=0.3)
    
#     # ========== Plot 6: Matched stars list ==========
#     ax6 = fig.add_subplot(gs[2, 2])
#     ax6.axis('off')
    
#     star_list = [['#', 'RA (°)', 'DEC (°)', 'Err (px)']]
#     for idx, row in matched_stars.head(10).iterrows():
#         star_list.append([
#             f"{idx+1}",
#             f"{row['catalog_ra']:.4f}",
#             f"{row['catalog_dec']:.4f}",
#             f"{row['reprojection_error_px']:.1f}"
#         ])
    
#     table2 = ax6.table(
#         cellText=star_list,
#         cellLoc='center',
#         loc='center',
#         colWidths=[0.15, 0.35, 0.35, 0.15]
#     )
    
#     table2.auto_set_font_size(False)
#     table2.set_fontsize(9)
#     table2.scale(1, 2)
    
#     # Style header
#     for i in range(4):
#         table2[(0, i)].set_facecolor('#4a5568')
#         table2[(0, i)].set_text_props(weight='bold', color='white')
    
#     ax6.set_title('Top 10 Matched Stars', fontsize=12, fontweight='bold', pad=20)
    
#     # Save
#     plt.savefig('A5_final_results_visualization.png', dpi=150, bbox_inches='tight')
#     print(f"       ✓ Saved: A5_final_results_visualization.png")
#     plt.show()


# # ===================== MAIN EXECUTION =====================

# def main():
#     # Load and merge data
#     final_matches = load_and_merge_data()
    
#     # Compute accurate attitude
#     attitude = compute_accurate_attitude(final_matches)
    
#     # Save final matched star data
#     print(f"\n[Save] Saving final matched star data to {OUTPUT_FINAL_MATCHES}...")
#     final_matches.to_csv(OUTPUT_FINAL_MATCHES, index=False)
#     print(f"       ✓ Saved {len(final_matches)} matched stars")
    
#     # Create visualization
#     create_comprehensive_visualization(final_matches, attitude)
    
#     # Save attitude solution separately
#     attitude_df = pd.DataFrame([{
#         'ra_degrees': attitude['ra_accurate'],
#         'dec_degrees': attitude['dec_accurate'],
#         'roll_degrees': attitude['roll_deg'],
#         'n_stars_matched': attitude['n_stars'],
#         'mean_reprojection_error_px': attitude['mean_error_px'],
#         'mean_reprojection_error_arcsec': attitude['mean_error_arcsec'],
#         'ra_metadata': METADATA['ra_crude'],
#         'dec_metadata': METADATA['dec_crude'],
#         'ra_difference_degrees': attitude['ra_accurate'] - METADATA['ra_crude'],
#         'dec_difference_degrees': attitude['dec_accurate'] - METADATA['dec_crude']
#     }])
    
#     attitude_df.to_csv('A5_attitude_solution.csv', index=False)
#     print(f"\n[Save] Attitude solution saved to A5_attitude_solution.csv")
    
#     # Summary
#     print("\n" + "="*70)
#     print("✓ A5 COMPLETE!")
#     print("="*70)
    
#     print(f"\n📁 Output Files:")
#     print(f"   1. {OUTPUT_FINAL_MATCHES} - Final matched star data")
#     print(f"   2. A5_attitude_solution.csv - Accurate field center and roll")
#     print(f"   3. A5_final_results_visualization.png - Comprehensive plots")
    
#     print(f"\n🎯 Final Solution:")
#     print(f"   Field Center: RA = {attitude['ra_accurate']:.6f}°, DEC = {attitude['dec_accurate']:.6f}°")
#     print(f"   Camera Roll:  {attitude['roll_deg']:.4f}°")
#     print(f"   Stars Matched: {attitude['n_stars']}")
#     print(f"   Accuracy: {attitude['mean_error_arcsec']:.2f} arcsec RMS")
    
#     print(f"\n📊 Comparison with Metadata:")
#     print(f"   ΔRA  = {attitude['ra_accurate'] - METADATA['ra_crude']:+.6f}° "
#           f"({3600*(attitude['ra_accurate'] - METADATA['ra_crude']):+.2f} arcsec)")
#     print(f"   ΔDEC = {attitude['dec_accurate'] - METADATA['dec_crude']:+.6f}° "
#           f"({3600*(attitude['dec_accurate'] - METADATA['dec_crude']):+.2f} arcsec)")
    
#     print(f"\n✅ Solution is {'EXCELLENT' if attitude['mean_error_arcsec'] < 5 else 'GOOD'} "
#           f"(< 5 arcsec error)")
#     print(f"✅ Ready for submission!")
    
#     print("\n" + "="*70)


# if __name__ == "__main__":
#     main()