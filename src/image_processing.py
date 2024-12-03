#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   image_processing.py
@Time    :   2024/02/23 14:23:10
@Author  :   Vy Nguyen 
@Desc    :   None
'''

#from aicspylibczi import CziFile
import numpy as np
import tifffile
#import os
import struct
from skimage import exposure
import matplotlib.pyplot as plt

# get histogram for pixel intensity values
def img_hist(img):
    #self.im_slice_norm = self.norm_im(self.im_slice)
    hist, bins = exposure.histogram(img)
    img_cdf, bins_cdf = exposure.cumulative_distribution(img)
    
    ax1 = plt.subplot()
    l1, = ax1.plot(bins_cdf, img_cdf, 'r-.', alpha=0.6)
    
    ax2 = ax1.twinx()
    l2, = ax2.plot(bins, hist, 'k')

    plt.legend([l1, l2], ["CDF", "Histogram"])

    plt.show()
    plt.close()

def get_tile_pos(reader):    
    tile_info = reader.get_all_mosaic_tile_bounding_boxes(T=0, C=0)
    map_coord = {tle.dimension_coordinates['M'] : [bbox.y, bbox.x] for (tle , bbox) in tile_info.items()}

    tile_x = set([val.x for val in tile_info.values()])
    tile_y = set([val.y for val in tile_info.values()])

    x_coord = sorted(list(tile_x))
    y_coord = sorted(list(tile_y))

    map_x, map_y  = np.meshgrid(x_coord, y_coord)

    remap_coord = {k: np.argwhere((map_x==v[1]) & (map_y==v[0]))[0] for k,v in map_coord.items()}
    return(remap_coord)


def rescale_and_clip(im, clip_percentile=0.1):
    '''
    Function to rescale and clip a percentile of pixel intensities in an image
    for visualization purposes.
    '''
    # Check that we do just have a 1D image
    if im.ndim > 2 and im.shape[2] != 1:
        raise ValueError('This function expects a single-channel image!')
        
    # Rescale the image according to how we want to display it
    im_sub = im.astype(np.float32) - np.percentile(im, clip_percentile)
    clip = np.percentile(im_sub, 100 - clip_percentile)
    #print(clip)
    if clip <= 0:
        im_scaled = np.zeros(im_sub.shape,  dtype=np.uint8)
    else:
        im_scaled = im_sub / clip
        im_scaled = np.clip(im_scaled, 0, 1)
    
    return(im_scaled)


# Crop images so we don't need to deal with the black borders that are a result of stitching
def crop_image_percent(img, p):
    C, Y, X = img.shape
    
    crop_x = int((X * p)/2)
    crop_y = int((Y * p)/2)
    
    bottom_X = X - crop_x
    bottom_Y = Y - crop_y
    
    new_img = img[:, crop_y:bottom_Y, crop_x:bottom_X]
    
    return(new_img)


def imagej_metadata_tags(metadata, byteorder):
    """Return IJMetadata and IJMetadataByteCounts tags from metadata dict.

    The tags can be passed to the TiffWriter.save function as extratags.

    """
    header = [{'>': b'IJIJ', '<': b'JIJI'}[byteorder]]
    bytecounts = [0]
    body = []

    def writestring(data, byteorder):
        return data.encode('utf-16' + {'>': 'be', '<': 'le'}[byteorder])

    def writedoubles(data, byteorder):
        return struct.pack(byteorder + ('d' * len(data)), *data)

    def writebytes(data, byteorder):
        return data.tobytes()

    metadata_types = (
        ('Info', b'info', 1, writestring),
        ('Labels', b'labl', None, writestring),
        ('Ranges', b'rang', 1, writedoubles),
        ('LUTs', b'luts', None, writebytes),
        ('Plot', b'plot', 1, writebytes),
        ('ROI', b'roi ', 1, writebytes),
        ('Overlays', b'over', None, writebytes))

    for key, mtype, count, func in metadata_types:
        if key not in metadata:
            continue
        if byteorder == '<':
            mtype = mtype[::-1]
        values = metadata[key]
        if count is None:
            count = len(values)
        else:
            values = [values]
        header.append(mtype + struct.pack(byteorder + 'I', count))
        for value in values:
            data = func(value, byteorder)
            body.append(data)
            bytecounts.append(len(data))

    body = b''.join(body)
    header = b''.join(header)
    data = header + body
    bytecounts[0] = len(header)
    bytecounts = struct.pack(byteorder + ('I' * len(bytecounts)), *bytecounts)
    return ((50839, 'B', len(data), data, True),
            (50838, 'I', len(bytecounts) // 4, bytecounts, True))


def get_graygreenred_lut(): 
    grays = np.tile(np.arange(256, dtype='uint8'), (3, 1)) 
    red = np.zeros((3, 256), dtype='uint8') 
    red[0] = np.arange(256, dtype='uint8') 
    green = np.zeros((3, 256), dtype='uint8') 
    green[1] = np.arange(256, dtype='uint8')
    return [grays, green, red]

def save_tiff_ijmeta_graygreenred(fname, array): 
    ijtags = imagej_metadata_tags({'LUTs': get_graygreenred_lut()}, '>') 
    tifffile.imsave(fname, array, byteorder='>', imagej=True, metadata={'mode': 'composite'}, extratags=ijtags)

