#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   image_processing.py
@Time    :   2024/02/23 14:23:10
@Author  :   Vy Nguyen 
@Desc    :   None
'''

from aicspylibczi import CziFile
import numpy as np
import tifffile
import os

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
