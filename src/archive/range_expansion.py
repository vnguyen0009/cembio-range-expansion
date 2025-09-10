#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sept  21 13:03:00 2023

@author: vynguyen
"""
from src.archive import helpful_funs
import numpy as np
from aicsimageio.readers import CziReader
import cv2
import tifffile
import os


class experiment():
    def __init__(self, darkfield_path, gfp_flat_path, rfp_flat_path, blank_path):
        self.darkfield_path = darkfield_path
        self.gfp_flat_path = gfp_flat_path
        self.rfp_flat_path = rfp_flat_path
        self.blank_path = blank_path
        
        self.samples = {}
    
    # Read in CZI files
    def read_in_czis(self):
        self.darkfield = CziReader(self.darkfield_path)
        self.rfp_flat = CziReader(self.rfp_flat_path)
        self.gfp_flat = CziReader(self.gfp_flat_path)
        self.bf_flat = CziReader(self.blank_path)
    
    # Darkfield correction on fluorescent flatfield channels
    def correct_FP_flat(self):
        self.darkfield_dask = self.darkfield.get_image_dask_data("CYX")
        self.rfp_flat_dask = self.rfp_flat.get_image_dask_data("YX", C=2)
        self.gfp_flat_dask = self.gfp_flat.get_image_dask_data("YX", C=1)
        
        self.darkfield_img = self.darkfield_dask.compute()
        self.rfp_flat_img = self.rfp_flat_dask.compute()
        self.gfp_flat_img = self.gfp_flat_dask.compute()
        
        self.rfp_corrected = cv2.subtract(self.rfp_flat_img, self.darkfield_img[2])
        self.gfp_corrected = cv2.subtract(self.gfp_flat_img, self.darkfield_img[1])
    
    # Darkfield correction on bright field flatfield channels
    def correct_BF_flat(self):
        self.t_end = self.bf_flat.shape[0]

        self.bf_dask = self.bf_flat.get_image_dask_data("TCMYX", C=0)
        self.bf_img = self.bf_dask.compute()

        med_tile = np.median(self.bf_img, axis=2)
        self.sub_BF = np.subtract(med_tile, self.darkfield_img[0])
    
    # Concatenate flatfield images into one array
    def create_flatfield_3chan(self):
        rfp_tile = np.tile(self.rfp_corrected, (49,1,1,1))
        gfp_tile = np.tile(self.gfp_corrected, (49,1,1,1))
        
        self.flatfield_all_chan = np.concatenate([self.sub_BF, rfp_tile, gfp_tile], axis=1)
    
    # Add sample to experiment object
    def add_sample(self, img_path):
        img_id = os.path.basename(img_path)
        s = sample(img_path)
        self.samples[img_id] = s
    
    # Export tiles for stitching
    def export_all_tiles_for_stitch(self, img_path,out_dir):
        img_id = os.path.basename(img_path)
        s = self.samples[img_id]
        s.remap_coord()
        s.correct_all_tiles(self.darkfield_img, self.flatfield_all_chan, out_dir)
    
    # Export Bright Field of final time point
    def export_tiles_for_stitch(self, img_path, out_dir):
        img_id = os.path.basename(img_path)
        s = self.samples[img_id]
        s.remap_coord()
        s.correct_final_tiles(self.darkfield_img, self.flatfield_all_chan, out_dir, t=s.t_end-1)

class sample():
    def __init__(self, img_path):
        self.img_path = img_path
        self.reader = CziReader(img_path)
        self.t_end = self.reader.shape[0]
        self.M_total = self.reader.shape[2]
        self.tiles = {}
        self.map_coord = {}
    
    # Map x-y coordinates to row-major indices
    def remap_coord(self):
        x_coord = []
        y_coord = []

        for t in range(0,self.M_total):
            y_start_index, x_start_index = self.reader.get_mosaic_tile_position(t)

            if x_start_index not in x_coord:
                x_coord.append(x_start_index)
            if y_start_index not in y_coord:
                y_coord.append(y_start_index)

            self.map_coord[t] = y_start_index, x_start_index
            
        self.map_y, self.map_x = np.meshgrid(y_coord, x_coord)
    
    # Perform darkfield and flatfield correction on all tiles and time points
    def correct_all_tiles(self, darkfield_img, flatfield_all_chan, out_dir):
        for m in range(0,self.M_total):
            dask_2 = self.reader.get_image_dask_data("TCYX", M=m)
            #y_start_index, x_start_index = self.reader.get_mosaic_tile_position(m)
            samp_t = dask_2.compute()

            sub_img = np.subtract(samp_t, np.expand_dims(darkfield_img, axis=0))

            # Perform flatfield correction
            #chan_max = np.array(flatfield_all_chan, axis=(2,3)).reshape(49,3,1,1)
            percentile_95 = np.percentile(flatfield_all_chan, 95, axis=(2,3)).reshape(49,3,1,1)

            flat_correct = np.true_divide(sub_img, flatfield_all_chan)
            clipped_img = np.clip(flat_correct, 0, 1)
            
            corrected_img = (percentile_95 * clipped_img).astype(np.uint16)
            img_8bit = cv2.normalize(corrected_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            self.tiles[m] = img_8bit
            # Get row-major indices to use in output path
            #Mx, My = np.argwhere((self.map_x==x_start_index) & (self.map_y==y_start_index))[0]

            # Write out each tile
            #sample_dir = f"{out_dir}/{os.path.basename(self.img_path)}"
            #helpful_funs.make_dir(sample_dir)
            #tifffile.imwrite(f"{sample_dir}/X_{Mx}_Y_{My}.tif", data=img_8bit, metadata={"axes": "TCYX"}, imagej=True)
    
    # Perform darkfield and flatfield correction on all tiles and for final time point
    def correct_time_point_tiles(self, darkfield_img, flatfield_all_chan, out_dir, t):
        for m in range(0,self.M_total):
            dask_2 = self.reader.get_image_dask_data("YX", T=t, M=m, C=0)
            y_start_index, x_start_index = self.reader.get_mosaic_tile_position(m)
            samp_t = dask_2.compute()

            sub_img = np.subtract(samp_t, darkfield_img[0])

            bf_flat = flatfield_all_chan[t,0,:,:]
            
            percentile_95 = np.percentile(bf_flat, 95)
            
            # Perform flatfield correction
            flat_correct = np.true_divide(sub_img, bf_flat)
            clipped_img = np.clip(flat_correct, 0, 1)
            
            corrected_img = (percentile_95 * clipped_img).astype(np.uint16)
            img_8bit = cv2.normalize(corrected_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # Get row-major indices to use in output path
            Mx, My = np.argwhere((self.map_x==x_start_index) & (self.map_y==y_start_index))[0]

            # Write out each tile
            sample_dir = f"{out_dir}/{os.path.basename(self.img_path)}"
            helpful_funs.make_dir(sample_dir)
            tifffile.imwrite(f"{sample_dir}/X_{Mx}_Y_{My}.tif", data=corrected_img, metadata={"axes": "YX"}, imagej=True)
