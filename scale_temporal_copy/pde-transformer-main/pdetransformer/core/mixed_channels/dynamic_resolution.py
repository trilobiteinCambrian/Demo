# Copyright (c) 2026 Applied Intuition, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""金字塔 RoPE 的尺度表。

结构与 RayNova ``infinity/utils/dynamic_resolution.py`` 的尺度分级一致，
只保留正方形，共 11 级、四档。时间维全部为 1。第一档 ``0.06M`` 给瓶颈使用。
"""

import numpy as np

vae_stride = 16
ratio2hws = {
    1.000: [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64)],
}
predefined_t = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

full_ratio2hws = {}
for ratio, hws in ratio2hws.items():
    full_ratio2hws[ratio] = hws
    if ratio != 1.000:
        full_ratio2hws[int(1 / ratio * 1000) / 1000] = [(item[1], item[0]) for item in hws]

dynamic_resolution_h_w = {}
for ratio in full_ratio2hws:
    dynamic_resolution_h_w[ratio] = {}
    for ind, leng in enumerate([5, 8, 10, 11]):
        h_div_w = full_ratio2hws[ratio][leng - 1][0] / full_ratio2hws[ratio][leng - 1][1]
        assert np.abs(h_div_w - ratio) < 0.01, f'{full_ratio2hws[ratio][leng - 1]}: {h_div_w} != {ratio}'
        pixel = (full_ratio2hws[ratio][leng - 1][0] * vae_stride, full_ratio2hws[ratio][leng - 1][1] * vae_stride)
        if ind == 0:
            total_pixels = '0.06M'
        elif ind == 1:
            total_pixels = '0.25M'
        elif ind == 2:
            total_pixels = '0.60M'
        else:
            total_pixels = '1M'

        scales = full_ratio2hws[ratio][:leng]
        scales = [(t, h, w) for t, (h, w) in zip(predefined_t, scales)]
        dynamic_resolution_h_w[ratio][total_pixels] = {
            'pixel': pixel,
            'scales': scales
        }

h_div_w_templates = []
for h_div_w in dynamic_resolution_h_w.keys():
    h_div_w_templates.append(h_div_w)
h_div_w_templates = np.array(h_div_w_templates)
