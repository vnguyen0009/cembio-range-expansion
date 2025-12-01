#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   segment_2species_RE
@Time    :   2025/06/26 08:10:12
@Author  :   Vy Nguyen 
@Desc    :   None
'''
import pickle
import os
import tifffile as tiff
import numpy as np
import cv2

from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

color_dict = {1: 'g', 2: 'r', 3:'b'}

def profile(img, r, pos=None, n_points=None):
    """
    Extract intensity profile along a circle in a grayscale image.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Grayscale image (2D array)
    r : float
        Radius of the circle
    pos : tuple or None
        Center position (x, y) of the circle. If None, uses image center
    
    Returns:
    --------
    angles : numpy.ndarray
        Array of angles in radians (0 to 2π)
    intensities : numpy.ndarray
        Intensity values along the circle
    """
    # Get image dimensions
    height, width = img.shape
    
    # Set center position if not provided
    if pos is None:
        pos = (width / 2.0, height / 2.0)
    
    # Center coordinates
    cx, cy = pos
    
    # Number of points to sample along the circle
    # Use enough points to ensure we don't miss pixels
    if n_points is None:
        # Calculate number of points based on radius
        # Assuming we want approximately 2 points per pixel along the circle
        # This is a heuristic; adjust as needed for your application
        n_points = int(2 * np.pi * r * 2)  # Approximately 2 points per pixel
        n_points = max(n_points, 360)  # At least 360 points
    
    # Generate angles from 0 to 2π
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    
    # Calculate x and y coordinates along the circle
    x_coords = cx + r * np.cos(angles)
    y_coords = cy + r * np.sin(angles)
    
    # Stack coordinates for map_coordinates (note: scipy uses row, col order)
    coords = np.vstack([y_coords, x_coords])
    
    # Interpolate image values at these coordinates
    # Using cubic interpolation for smooth results
    intensities = ndimage.map_coordinates(img, coords, order=3, mode='constant', cval=0)
    
    return angles, intensities

def smooth_circular_simple(intensities, sigma=2):
    """
    Simple circular smoothing using scipy's wrap mode.
    """
    return gaussian_filter1d(intensities, sigma, mode='wrap')


def profile2binary(intensities1, intensities2, sigma=10):
    """
    Compare two intensity profiles and return a binary profile.
    
    Parameters:
    -----------
    intensities1 : numpy.ndarray
        First intensity profile
    intensities2 : numpy.ndarray
        Second intensity profile
    sigma : float
        Standard deviation for Gaussian smoothing
    
    Returns:
    --------
    binary_profile : numpy.ndarray
        Binary profile indicating where intensities1 > intensities2
    """
    smoothed1 = smooth_circular_simple(intensities1, sigma)
    smoothed2 = smooth_circular_simple(intensities2, sigma)
    
    return smoothed1 > smoothed2

def colony_profiles(img, cx, cy, r1=10,r2=1000,dr=100, plot=False, color_dict=color_dict): 
    center = (cx, cy)  # Convert to (x, y) format
    chan_num, _, _ = img.shape
    
    pr = dict()
    
    if plot:
        fig, ax = plt.subplots(4, chan_num-1, figsize=(8, 12))
        # show image
        for i in range(1, chan_num):
            ax[0,i-1].imshow(img[i], cmap='gray')
            ax[0,i-1].imshow(img[i], cmap='gray')
            ax[0,i-1].axis('equal')
            ax[0,i-1].axis('equal')
        
            # Show image with circle overlay
            ax[1,i-1].imshow(img[i], cmap='gray')
            ax[1,i-1].plot(center[0], center[1], f'{color_dict[i]}+', markersize=10)
            ax[1,i-1].axis('equal')
            
    for i, r in enumerate(range(r1, r2, dr)):
        angles1, intensities1 = profile(img[1], r, center)
        _, intensities2 = profile(img[2], r, center)
        
        if chan_num > 3:
            _, intensities3 = profile(img[3], r, center)
        
        
        # window_size = 1 + r/r1
        # sigma = window_size/4
        
        
        if chan_num > 3:
            dat_arr = np.array([angles1, intensities1, intensities2, intensities3])
        else:
            dat_arr =np.array([angles1, intensities1, intensities2])
            
        pr[r] = dat_arr
        
        if plot:
            # Draw the circle
            circle_x = center[0] + r * np.cos(angles1)
            circle_y = center[1] + r * np.sin(angles1)
            for j in range(1, chan_num):
                ax[1,j-1].plot(circle_x, circle_y, f'{color_dict[j]}-', linewidth=2)

                # Plot the profile
                ax[2,j-1].plot(np.degrees(angles1), i+dat_arr[j], f'{color_dict[j]}-')
                ax[2,j-1].set_xlabel('Angle (degrees)')
                ax[2,j-1].grid(True, alpha=0.3)
                ax[2,j-1].set_xlim(0, 360)

                # Plot the profile
                ax[3,0].plot(np.degrees(angles1), i+dat_arr[j], f'{color_dict[j]}-')
                ax[3,0].set_xlabel('Angle (degrees)')
                ax[3,0].grid(True, alpha=0.3)
                ax[3,0].set_xlim(0, 360)
                
                # # Normalize intensities to [0, 1]
                # norm_intensities = (dat_arr[j] - np.percentile(dat_arr[j], 1)) / (np.percentile(dat_arr[j], 99) - np.percentile(dat_arr[j], 1))
                
                # seg1 = smooth_circular_simple(intensities1, sigma=sigma)>smooth_circular_simple(intensities2, sigma=sigma)
                # seg2 = smooth_circular_simple(intensities2, sigma=sigma)>smooth_circular_simple(intensities1, sigma=sigma)

                # ax[3,1].fill_between(np.degrees(angles1), seg1 * i, seg1*(i+1), color='green',alpha=0.4)
                # ax[3,1].fill_between(np.degrees(angles1), seg2 * i, seg2*(1+1),color='red',alpha=0.4)
                # ax[3,1].set_xlabel('Angle (degrees)')
                # ax[3,1].grid(True, alpha=0.3)
                # ax[3,1].set_xlim(0, 360)

    if plot:
        plt.tight_layout()
        plt.show()
        plt.close('all')
    return pr

# def colony_profiles(img, cx, cy, r1=10,r2=1000,dr=100, plot=False): 
#     center = (cx, cy)  # Convert to (x, y) format

#     pr = dict()
    
#     if plot:
#         fig, ax = plt.subplots(4, 2, figsize=(8, 12))
#         # show image
#         ax[0,0].imshow(img[1], cmap='gray')
#         ax[0,1].imshow(img[2], cmap='gray')
#         ax[0,0].axis('equal')
#         ax[0,1].axis('equal')
        
#         # Show image with circle overlay
#         ax[1,0].imshow(img[1], cmap='gray')
#         ax[1,1].imshow(img[2], cmap='gray')
#         ax[1,0].plot(center[0], center[1], 'g+', markersize=10)
#         ax[1,1].plot(center[0], center[1], 'r+', markersize=10)
#         ax[1,0].axis('equal')
#         ax[1,1].axis('equal')
#     for i, r in enumerate(range(r1, r2, dr)):
#         angles1, intensities1 = profile(img[1], r, center)
#         angles2, intensities2 = profile(img[2], r, center)
        
#         # Normalize intensities to [0, 1]
#         # intensities1, intensities2 = intensities1 - np.percentile(intensities1,1), intensities2 - np.percentile(intensities2, 1)
#         # intensities1, intensities2 = intensities1 / np.percentile(intensities1, 99), intensities2 / np.percentile(intensities2, 99)
    
#         window_size = 1 + r/r1
#         sigma = window_size/4
#         pr[r]=np.array([angles1, intensities1, intensities2])
#         '''
#         pr[r]={1: np.array([angles1, intensities1]),
#                2: np.array([angles2, intensities2])
#                }
#         '''
        
#         if plot:
#             # Draw the circle
#             circle_x = center[0] + r * np.cos(angles1)
#             circle_y = center[1] + r * np.sin(angles1)
#             ax[1,0].plot(circle_x, circle_y, 'g-', linewidth=2)
#             ax[1,1].plot(circle_x, circle_y, 'r-', linewidth=2)
            
#             # Plot the profile
#             ax[2,0].plot(np.degrees(angles1), i+intensities1, 'g-')
#             ax[2,0].set_xlabel('Angle (degrees)')
#             ax[2,0].grid(True, alpha=0.3)
#             ax[2,0].set_xlim(0, 360)
            
#             ax[2,1].plot(np.degrees(angles2), i+intensities2, 'r-')
#             ax[2,1].set_xlabel('Angle (degrees)')
#             ax[2,1].grid(True, alpha=0.3)
#             ax[2,1].set_xlim(0, 360)

#             # Plot the profile
#             ax[3,0].plot(np.degrees(angles1), i+intensities1, 'g-')
#             ax[3,0].set_xlabel('Angle (degrees)')
#             ax[3,0].grid(True, alpha=0.3)
#             ax[3,0].set_xlim(0, 360)

#             ax[3,0].plot(np.degrees(angles2), i+intensities2, 'r-')
#             ax[3,0].set_xlabel('Angle (degrees)')
#             ax[3,0].grid(True, alpha=0.3)
#             ax[3,0].set_xlim(0, 360)
            
#             intensities1, intensities2 = intensities1 - min1, intensities2 - min2
#             intensities1, intensities2 = intensities1 / (max1-min1), intensities2 / (max2-min2)
        
#             seg1 = smooth_circular_simple(intensities1, sigma=sigma)>smooth_circular_simple(intensities2, sigma=sigma)
#             seg2 = smooth_circular_simple(intensities2, sigma=sigma)>smooth_circular_simple(intensities1, sigma=sigma)

#             ax[3,1].fill_between(np.degrees(angles1), seg1 * i, seg1*(i+1), color='green',alpha=0.4)
#             ax[3,1].fill_between(np.degrees(angles1), seg2 * i, seg2*(1+1),color='red',alpha=0.4)
#             ax[3,1].set_xlabel('Angle (degrees)')
#             ax[3,1].grid(True, alpha=0.3)
#             ax[3,1].set_xlim(0, 360)

#     if plot:
#         plt.tight_layout()
#         plt.show()
#         plt.close('all')
#     return pr



def get_colony(img):
    norm_img = cv2.normalize(img, None, 0, 255,cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    colony_mask = np.zeros(img.shape, dtype=np.uint8)
    contours, _ = cv2.findContours(norm_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    areas = [cv2.contourArea(c) for c in contours]
    
    if len(areas) == 0:
        return(colony_mask, 0)
    
    argmax_area = np.argmax(areas)
    max_contour = contours[argmax_area]
    
    (x,y),radius = cv2.minEnclosingCircle(max_contour)
    cv2.drawContours(colony_mask, [max_contour], -1, 255, -1)
    
    return(colony_mask, radius)

def find_center_of_mass(binary_image):
    """
    Find the center of mass (centroid) of a binary image.
    
    Args:
        binary_image: Binary image (numpy array) where white pixels (255) 
                     represent the object and black pixels (0) represent background
    
    Returns:
        tuple: (x, y) coordinates of the center of mass, or None if no white pixels found
    """
    # Ensure the image is binary (0 or 255)
    if len(binary_image.shape) == 3:
        binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
    
    # Threshold to ensure binary image
    _, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
    
    # Calculate moments
    moments = cv2.moments(binary_image)
    
    # Check if any white pixels exist
    if moments["m00"] == 0:
        return None
    
    # Calculate center of mass coordinates
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    
    return (cx, cy)

# Function to subtract background value from channel image
def bg_subtract(colony_mask, chan_img, percentile=99):
    chan_bg = chan_img[colony_mask == 0]
    bg = np.percentile(chan_bg,q=percentile)
    sub = chan_img - bg
    sub[sub < 0] = 0
    return(sub)

def process_sample(s, io_dict):
    # Set output fh and check that file exists
    sample = os.path.basename(s)
    sample_dir = os.path.split(os.path.split(s)[0])[0]
    out_dir = os.path.join(sample_dir, 'FP')
    out_fh = os.path.join(out_dir, f"{sample}.pkl")
    
    combo, _ = sample.split('_T=')
    sample_split = combo.split(' x ')
    
    os.makedirs(out_dir, exist_ok=True)

    # Read in image
    base_dir = os.path.split(os.path.split(os.path.split(s)[0])[0])[0]
    cropped_dir = os.path.join(base_dir, 'cropped')
    
    mask_fh = io_dict.get(s)
    
    if mask_fh != s:
        mask = tiff.imread(mask_fh)
        colony_mask,radius=get_colony(mask[1])
    else:
        mask = tiff.imread(s)
        colony_mask,radius=get_colony(mask[0])
        
    if radius == 0:
        print(f"Warning: No colony detected in {s}. Skipping sample.")
        return
            
    cx, cy = find_center_of_mass(colony_mask)
    
    img = tiff.imread(os.path.join(cropped_dir, sample))
    # img[1] = bg_subtract(colony_mask, img[1])
    # img[2] = bg_subtract(colony_mask, img[2])
    
    # if len(sample_split) > 2:
    #     img[3] = bg_subtract(colony_mask, img[3])
    
    colony_prof = colony_profiles(img, cx=cx, cy=cy, r1=int(radius)-100, r2=int(radius),dr=50, plot=False)
    with open(out_fh, 'wb') as f:
        pickle.dump(colony_prof, f)
        
# def process_sample(s, io_dict):
#     # Set output fh and check that file exists
#     sample = os.path.basename(s)
#     sample_dir = os.path.split(os.path.split(s)[0])[0]
#     out_dir = os.path.join(sample_dir, 'FP')
#     out_fh = os.path.join(out_dir, f"{sample}.pkl")

#     os.makedirs(out_dir, exist_ok=True)

#     # Read in image
#     base_dir = os.path.split(os.path.split(os.path.split(s)[0])[0])[0]
#     cropped_dir = os.path.join(base_dir, 'cropped')
    
#     mask_fh = io_dict.get(s)
    
#     if mask_fh != s:
#         mask = tiff.imread(mask_fh)
#         colony_mask,radius=get_colony(mask[1])
#     else:
#         mask = tiff.imread(s)
#         colony_mask,radius=get_colony(mask[0])
            
#     cx, cy = find_center_of_mass(colony_mask)
    
#     img = tiff.imread(os.path.join(cropped_dir, sample))
#     
#     colony_prof = colony_profiles(img, cx=cx, cy=cy, r1=int(radius)-100, r2=int(radius),dr=50, plot=False)
#     with open(out_fh, 'wb') as f:
#         pickle.dump(colony_prof, f)