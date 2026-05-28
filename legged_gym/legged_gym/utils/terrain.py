# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import numpy as np
from numpy.random import choice
from scipy import interpolate

from isaacgym import terrain_utils
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg

class Terrain:
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots) -> None:

        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", 'plane']:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.proportions = [np.sum(cfg.terrain_proportions[:i+1]) for i in range(len(cfg.terrain_proportions))]

        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))

        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)

        self.border = int(cfg.border_size/self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows , self.tot_cols), dtype=np.int16)
        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:
            self.randomized_terrain()
        
        self.heightsamples = self.height_field_raw
        if self.type=="trimesh":
            self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(   self.height_field_raw,
                                                                                            self.cfg.horizontal_scale,
                                                                                            self.cfg.vertical_scale,
                                                                                            self.cfg.slope_treshold)
    
    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            terrain = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j)
        
    def curiculum(self):
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                difficulty = i / self.cfg.num_rows
                choice = j / self.cfg.num_cols + 0.001

                terrain = self.make_terrain(choice, difficulty)
                self.add_terrain_to_map(terrain, i, j)

    def selected_terrain(self):
        terrain_type = self.cfg.terrain_kwargs.pop('type')
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            terrain = terrain_utils.SubTerrain("terrain",
                              width=self.width_per_env_pixels,
                              length=self.width_per_env_pixels,
                              vertical_scale=self.vertical_scale,
                              horizontal_scale=self.horizontal_scale)

            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)
    
    def make_terrain(self, choice, difficulty):
        terrain = terrain_utils.SubTerrain(   "terrain",
                                width=self.width_per_env_pixels,
                                length=self.width_per_env_pixels,
                                vertical_scale=self.cfg.vertical_scale,
                                horizontal_scale=self.cfg.horizontal_scale)
        slope = difficulty * 0.4
        step_height = 0.05 + 0.18 * difficulty
        discrete_obstacles_height =  0.05 + difficulty * 0.2 #0.05
        stepping_stones_size = 1.5 * (1.05 - difficulty)
        stone_distance = 0.05 if difficulty==0 else 0.1
        gap_size = 1. * difficulty
        pit_depth = 1. * difficulty
        if choice < self.proportions[0]:
            if choice < self.proportions[0]/ 2:
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
        elif choice < self.proportions[1]:
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.05, max_height=0.05, step=0.005, downsampled_scale=0.2)
        elif choice < self.proportions[3]:
            if choice<self.proportions[2]:
                step_height *= -1
            terrain_utils.pyramid_stairs_terrain(terrain, step_width=0.31, step_height=step_height, platform_size=3.)
        elif choice < self.proportions[4]:
            num_rectangles = 20
            rectangle_min_size = 1.
            rectangle_max_size = 2.
            terrain_utils.discrete_obstacles_terrain(terrain, discrete_obstacles_height, rectangle_min_size, rectangle_max_size, num_rectangles, platform_size=3.)
        elif choice < self.proportions[5]:
            terrain_utils.stepping_stones_terrain(terrain, stone_size=stepping_stones_size, stone_distance=stone_distance, max_height=0., platform_size=4.)
        elif choice < self.proportions[6]:
            gap_terrain(terrain, gap_size=gap_size, platform_size=3.)
        elif choice < self.proportions[7]:
            pit_terrain(terrain, depth=pit_depth, platform_size=4.)
        else:
            uniform_box_terrain(terrain, box_width=0.4, box_length=0.4, box_height=0.5,
                                num_rows=5, num_cols=5, platform_size=1.2)        
        return terrain

    def add_terrain_to_map(self, terrain, row, col):
        i = row
        j = col
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x: end_x, start_y:end_y] = terrain.height_field_raw

        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length/2. - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length/2. + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width/2. - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width/2. + 1) / terrain.horizontal_scale)
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2])*terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]

def gap_terrain(terrain, gap_size, platform_size=1.):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size
   
    terrain.height_field_raw[center_x-x2 : center_x + x2, center_y-y2 : center_y + y2] = -1000
    terrain.height_field_raw[center_x-x1 : center_x + x1, center_y-y1 : center_y + y1] = 0

def pit_terrain(terrain, depth, platform_size=1.):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth


def uniform_box_terrain(terrain, box_width=0.4, box_length=0.4, box_height=0.5,
                        num_rows=5, num_cols=5, platform_size=1.0):

    h_scale = terrain.horizontal_scale
    v_scale = terrain.vertical_scale

    width_px = max(1, int(round(box_width / h_scale)))
    length_px = max(1, int(round(box_length / h_scale)))
    height_px = max(1, int(round(box_height / v_scale)))
    platform_px = int(platform_size / h_scale)

    terrain.height_field_raw[:, :] = 0

    margin_px = max(width_px, length_px) // 2 + 5
    usable_width = terrain.width - 2 * margin_px
    usable_length = terrain.length - 2 * margin_px

    if usable_width <= 0 or usable_length <= 0:
        raise ValueError("Terrain too small")

    step_x = usable_width // (num_rows - 1) if num_rows > 1 else 0
    step_y = usable_length // (num_cols - 1) if num_cols > 1 else 0

    center_x = terrain.width // 2
    center_y = terrain.length // 2
    half_platform = platform_px // 2

    for i in range(num_rows):
        for j in range(num_cols):

            # ✅ 基础位置
            cx = margin_px + i * step_x
            cy = margin_px + j * step_y

            # 🔥 核心：交错（每一行偏移半个step_y）
            if i % 2 == 1:
                cy += step_y // 2

            # 防止越界
            cy = min(cy, terrain.length - margin_px)

            # 跳过中心平台
            if (abs(cx - center_x) < half_platform and
                abs(cy - center_y) < half_platform):
                continue

            half_w = width_px // 2
            half_l = length_px // 2

            x_min = max(0, cx - half_w)
            x_max = min(terrain.width, cx + half_w + (width_px % 2))
            y_min = max(0, cy - half_l)
            y_max = min(terrain.length, cy + half_l + (length_px % 2))

            terrain.height_field_raw[x_min:x_max, y_min:y_max] = height_px

    # 中心平台
    x1 = (terrain.width - platform_px) // 2
    x2 = (terrain.width + platform_px) // 2
    y1 = (terrain.length - platform_px) // 2
    y2 = (terrain.length + platform_px) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0

    return terrain

# def uniform_box_terrain(terrain, box_width=0.4, box_length=0.4, box_height=0.5,
#                         num_rows=5, num_cols=5, platform_size=1.0):
#     """
#     Generate a terrain with uniformly distributed rectangular box obstacles.
#     All boxes have the same size and are placed on a grid pattern.
#     The center of the terrain is flattened to provide a safe starting platform.

#     Parameters:
#         terrain (SubTerrain): the terrain
#         box_width (float): width of each box (x-direction) [meters]
#         box_length (float): length of each box (y-direction) [meters]
#         box_height (float): height of each box [meters]
#         num_rows (int): number of box rows along terrain width
#         num_cols (int): number of box columns along terrain length
#         platform_size (float): size of the flat platform at the center [meters]
#     Returns:
#         terrain (SubTerrain): updated terrain
#     """
#     # Convert to discrete units
#     h_scale = terrain.horizontal_scale
#     v_scale = terrain.vertical_scale

#     width_px = max(1, int(round(box_width / h_scale)))
#     length_px = max(1, int(round(box_length / h_scale)))
#     height_px = max(1, int(round(box_height / v_scale)))
#     platform_px = int(platform_size / h_scale)

#     # Start with flat ground
#     terrain.height_field_raw[:, :] = 0

#     # Determine margin to prevent boxes from going out of bounds
#     margin_px = max(width_px, length_px) // 2 + 5
#     usable_width = terrain.width - 2 * margin_px
#     usable_length = terrain.length - 2 * margin_px

#     if usable_width <= 0 or usable_length <= 0:
#         raise ValueError("Terrain too small for given box dimensions and margin")

#     # Compute grid spacing
#     if num_rows > 1:
#         step_x = usable_width // (num_rows - 1)
#     else:
#         step_x = 0
#     if num_cols > 1:
#         step_y = usable_length // (num_cols - 1)
#     else:
#         step_y = 0


#     # Place boxes at grid positions
#     for i in range(num_rows):
#         for j in range(num_cols):
#             # Box center in pixel coordinates
#             cx = margin_px + i * step_x
#             cy = margin_px + j * step_y

#             # Skip if box overlaps with center platform
#             center_x = terrain.width // 2
#             center_y = terrain.length // 2
#             half_platform = platform_px // 2
#             half_box_w = width_px // 2
#             half_box_l = length_px // 2
#             if (abs(cx - center_x) < half_platform + half_box_w and
#                 abs(cy - center_y) < half_platform + half_box_l):
#                 continue

#             # Compute box boundaries (axis-aligned rectangle)
#             x_min = max(0, cx - half_box_w)
#             x_max = min(terrain.width, cx + half_box_w + (width_px % 2))
#             y_min = max(0, cy - half_box_l)
#             y_max = min(terrain.length, cy + half_box_l + (length_px % 2))

#             # Fill the rectangle with box height
#             terrain.height_field_raw[x_min:x_max, y_min:y_max] = height_px

#     # Flatten center platform (ensure it's zero)
#     x1 = (terrain.width - platform_px) // 2
#     x2 = (terrain.width + platform_px) // 2
#     y1 = (terrain.length - platform_px) // 2
#     y2 = (terrain.length + platform_px) // 2
#     terrain.height_field_raw[x1:x2, y1:y2] = 0

#     return terrain

