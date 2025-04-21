import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from skimage import measure
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import os
import tifffile
import napari
from pathlib import Path

def segment_cells(frame, min_size=50, max_size=300):
    """Segment individual cells in a single frame.
    
    Parameters:
    -----------
    frame : ndarray
        Input image frame
    min_size : int
        Minimum cell size in pixels
    max_size : int
        Maximum cell size in pixels
        
    Returns:
    --------
    labels : ndarray
        Labeled image where each cell has a unique integer label
    properties : list
        List of cell properties (centroid, area, etc.)
    """
    # Normalize and convert to 8-bit
    frame_norm = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(frame_norm, (3, 3), 0)
    
    # Threshold using Otsu's method
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Label connected components
    labels = measure.label(closing)
    
    # Filter by size
    properties = measure.regionprops(labels)
    valid_labels = [prop.label for prop in properties 
                   if min_size <= prop.area <= max_size]
    
    # Create new labels image with only valid cells
    labels_filtered = np.zeros_like(labels)
    for i, label in enumerate(valid_labels, 1):
        labels_filtered[labels == label] = i
    
    # Get properties of valid cells
    properties = measure.regionprops(labels_filtered)
    
    return labels_filtered, properties

def track_cells(frames, max_distance=50):
    """Track cells across multiple frames.
    
    Parameters:
    -----------
    frames : list of ndarray
        List of image frames
    max_distance : float
        Maximum distance between cell centroids in consecutive frames
        
    Returns:
    --------
    tracks : dict
        Dictionary containing cell tracks, where each track is a list of
        (frame_number, cell_label) tuples
    """
    tracks = {}
    next_track_id = 0
    
    # Process first frame
    labels_prev = frames[0]
    props_prev = measure.regionprops(labels_prev)
    
    # Initialize tracks for first frame
    for i, prop in enumerate(props_prev, 1):
        tracks[next_track_id] = [(0, i)]
        next_track_id += 1
    
    # Process remaining frames
    for frame_idx in range(1, len(frames)):
        labels_curr, props_curr = segment_cells(frames[frame_idx])
        
        if not props_curr:  # Skip if no cells detected
            continue
            
        # Get centroids of current cells
        centroids_curr = np.array([prop.centroid for prop in props_curr])
        
        # Get centroids of previous cells
        centroids_prev = np.array([prop.centroid for prop in props_prev])
        
        # Calculate distances between all pairs of centroids
        distances = cdist(centroids_curr, centroids_prev)
        
        # Find matches using Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(distances)
        
        # Update existing tracks and create new ones
        matched_curr = set()
        matched_prev = set()
        
        for i, j in zip(row_ind, col_ind):
            if distances[i, j] <= max_distance:
                # Find track containing previous cell
                for track_id, track in tracks.items():
                    if track[-1][1] == j + 1:  # +1 because labels start at 1
                        track.append((frame_idx, i + 1))
                        matched_curr.add(i)
                        matched_prev.add(j)
                        break
        
        # Create new tracks for unmatched cells
        for i in range(len(props_curr)):
            if i not in matched_curr:
                tracks[next_track_id] = [(frame_idx, i + 1)]
                next_track_id += 1
        
        # Update previous frame data
        labels_prev = labels_curr
        props_prev = props_curr
    
    return tracks

def detect_division(tracks, frames, area_threshold=1.5):
    """Detect cell division events in tracks.
    
    Parameters:
    -----------
    tracks : dict
        Dictionary of cell tracks
    frames : list of ndarray
        List of image frames
    area_threshold : float
        Threshold for area increase to detect division
        
    Returns:
    --------
    divisions : list
        List of (track_id, frame) tuples where divisions occurred
    """
    divisions = []
    
    for track_id, track in tracks.items():
        for i in range(1, len(track)):
            frame_prev, label_prev = track[i-1]
            frame_curr, label_curr = track[i]
            
            if frame_curr - frame_prev > 1:  # Skip if frames are not consecutive
                continue
                
            # Get cell areas
            _, props_prev = segment_cells(frames[frame_prev])
            _, props_curr = segment_cells(frames[frame_curr])
            
            area_prev = props_prev[label_prev - 1].area
            area_curr = props_curr[label_curr - 1].area
            
            # Check if area increased significantly
            if area_curr > area_prev * area_threshold:
                divisions.append((track_id, frame_curr))
                break
    
    return divisions

def visualize_tracks(frames, tracks, divisions, output_path):
    """Create a visualization of cell tracks and divisions.
    
    Parameters:
    -----------
    frames : list of ndarray
        List of image frames
    tracks : dict
        Dictionary of cell tracks
    divisions : list
        List of division events
    output_path : str
        Path to save visualization
    """
    # Create a video writer
    height, width = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 5.0, (width, height))
    
    # Generate random colors for tracks
    colors = np.random.randint(0, 255, (len(tracks), 3))
    
    # Process each frame
    for frame_idx in range(len(frames)):
        # Convert frame to RGB
        frame_rgb = cv2.cvtColor(frames[frame_idx], cv2.COLOR_GRAY2RGB)
        
        # Draw tracks
        for track_id, track in tracks.items():
            # Get points up to current frame
            points = [(p[1], p[0]) for p in track if p[0] <= frame_idx]
            
            if len(points) > 1:
                # Draw track line
                for i in range(len(points) - 1):
                    cv2.line(frame_rgb, points[i], points[i+1], 
                            colors[track_id].tolist(), 2)
                
                # Draw current position
                cv2.circle(frame_rgb, points[-1], 3, 
                          colors[track_id].tolist(), -1)
        
        # Draw division events
        for track_id, div_frame in divisions:
            if div_frame == frame_idx:
                # Find cell position at division
                for p in tracks[track_id]:
                    if p[0] == div_frame:
                        pos = (p[1], p[0])
                        cv2.circle(frame_rgb, pos, 5, (0, 255, 0), -1)
                        break
        
        # Write frame
        out.write(frame_rgb)
    
    # Release video writer
    out.release()

if __name__ == "__main__":
    # Define input/output paths
    data_dir = "data/raw/2024-04-11_measure cell size of cembio strains/exported"
    output_dir = "data/interim/cell_tracking"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load time-lapse data
    sample_file = "2024-04-12_Myb11-mClover-OME TIFF-Export-07.ome.tiff"
    frames = tifffile.imread(os.path.join(data_dir, sample_file))
    
    # Extract GFP channel (assuming it's channel 1)
    frames_gfp = frames[:, 1, :, :]  # Adjust indices based on your data structure
    
    # Track cells
    tracks = track_cells(frames_gfp)
    
    # Detect divisions
    divisions = detect_division(tracks, frames_gfp)
    
    # Save tracking results
    tracking_results = {
        'tracks': tracks,
        'divisions': divisions
    }
    
    np.save(os.path.join(output_dir, 'tracking_results.npy'), tracking_results)
    
    # Create visualization
    visualize_tracks(frames_gfp, tracks, divisions, 
                    os.path.join(output_dir, 'tracking_visualization.mp4')) 