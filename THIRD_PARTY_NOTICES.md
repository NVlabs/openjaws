# Third-party notices

OpenJaws's NVIDIA-authored source code is licensed under Apache-2.0; see
[LICENSE](LICENSE). Upstream copyright and license notices are preserved where
code has been adapted. External dependencies retain their own licenses.

## NVIDIA code: ChArUco detection

- Local file: [openjaws/fiducial/targets.py](openjaws/fiducial/targets.py),
  `CharucoBoardTarget`.
- Upstream: NVIDIA Isaac ROS Manipulation,
  [`CharucoBoardDetector` in validate_calibration_accuracy_test.py](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_manipulation/blob/f5c47880e42ec10aa2e94c856d9992bc6b936fb3/isaac_ros_manipulation_bringup/test/validate_calibration_accuracy_test.py).
- Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- Licensed under Apache-2.0; see the
  [upstream license](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_manipulation/blob/f5c47880e42ec10aa2e94c856d9992bc6b936fb3/LICENSE)
  and [LICENSE](LICENSE).

This is NVIDIA-owned source under Apache-2.0. The local file carries the
NVIDIA copyright for 2025–2026 and the `Apache-2.0` SPDX identifier. Detection
uses OpenCV's `CharucoBoard` and `CharucoDetector` APIs and returns this
project's `Detection` data structure. The upstream reference above was
inspected to verify the copyright and license; the original adaptation's
revision was not recorded. No upstream NOTICE file was found at the inspected
revision.

## Dependency assessment

These notices cover the direct Python requirements in [pyproject.toml](pyproject.toml)
and [data-collection/pyproject.toml](data-collection/pyproject.toml), supported
extras, documented external runtimes, firmware dependencies and build tools.
The dependencies are installed separately; their source, binaries and weights
are not bundled with the OpenJaws source release.

Assessed versions identify the source or distribution license material
inspected for these notices. They do not add pins or lockfiles, and they do not
establish runtime qualification. Installed versions can vary with the user's
platform, Python version and selected extras.

The material below reproduces the direct components' copyright and license
notices. For NumPy, SciPy, Pillow and Matplotlib, it reproduces their own
license block; additional components of separately installed binary builds
retain their complete notices in those distributions. This is not an inventory
of every transitive package or native library. Apache-2.0 terms are reproduced
in the root [LICENSE](LICENSE), without transferring OpenJaws's NVIDIA
copyright to external components.

### Capture and runtime

| Component | Assessed version | License | Notices |
|---|---|---|---|
| numpy | 2.4.6 | BSD-3-Clause | [Source and attribution](#numpy) |
| Pillow | 13.0.0 | MIT-CMU | [Source and attribution](#pillow) |
| pyserial | 3.5 | BSD-3-Clause | [Source and attribution](#pyserial) |

### Supported Python extras

| Component | Assessed version | License | Notices |
|---|---|---|---|
| imageio | 2.38.1 | BSD-2-Clause | [Source and attribution](#imageio) |
| scipy | 1.17.1 | BSD-3-Clause | [Source and attribution](#scipy) |
| matplotlib | 3.11.2 | Matplotlib license (PSF-based) | [Source and attribution](#matplotlib) |
| viser | 1.1.1 | Apache-2.0 | [Source and attribution](#viser) |
| yourdfpy | 0.0.60 | MIT | [Source and attribution](#yourdfpy) |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | [Source and attribution](#tqdm) |

### External feature runtimes

| Component | Assessed version | License | Notices |
|---|---|---|---|
| OpenCV | 4.13.0 | Apache-2.0 | [Source and attribution](#opencv) |
| cuVSLAM | 16.0.0 | NVIDIA Community License | [Source and attribution](#cuvslam) |
| SAM2 | sam2.1 tag; SAM2.1 large checkpoint | Apache-2.0 | [Source and attribution](#sam2) |
| PyTorch | 2.9.1 source license | BSD-3-Clause | [Source and attribution](#pytorch) |

### Firmware dependencies

| Component | Assessed version | License | Notices |
|---|---|---|---|
| Dynamixel2Arduino | 0.8.2 | Apache-2.0 | [Source and attribution](#dynamixel2arduino) |
| OpenRB-150 board support | 0.2.1 | Repository Apache-2.0; Arduino core/variant LGPL-2.1-or-later | [Source and attribution](#openrb-150-board-support) |

### Build tools

| Component | Assessed version | License | Notices |
|---|---|---|---|
| setuptools | 84.0.0 | MIT | [Source and attribution](#setuptools) |
| CMake | 3.31.6 source license | BSD-3-Clause | [Source and attribution](#cmake) |

The optional CUDA runtime is selected through the user's PyTorch installation.
It is separately installed under the [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html);
no CUDA runtime version is prescribed or CUDA binary redistributed by OpenJaws.

## Hardware and printable assets

The project authors confirmed that the following STL meshes were
created by the OpenJaws team. They are NVIDIA-authored assets covered by the
repository's [Apache-2.0 license](LICENSE).

- `assets/yam_umi/meshes/adapter_plate_Body.stl`
- `assets/yam_umi/meshes/amazon_camera_mount_Body.stl`
- `assets/yam_umi/meshes/finger_holder_right_partA-Body.stl`
- `assets/yam_umi/meshes/follower_part1_Body.stl`
- `assets/yam_umi/meshes/follower_part3_finger_holder-Body.stl`
- `assets/yam_umi/meshes/get3d_finger-Body.stl`
- `assets/yam_umi/meshes/yam_gripper_finger_tpu.stl`

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

The URDF represents the motor using a cuboid for visual and collision geometry,
approximately 40.900 × 28.601 × 46.558 mm.

The printable target `calibration/checkerboard_10x7_20mm_letter.pdf` is generated
by the NVIDIA-authored [make_checkerboard.py](scripts/make_checkerboard.py) in
this repository and is covered by the repository's Apache-2.0 license. It can be
reproduced byte-for-byte with:

```bash
python3 scripts/make_checkerboard.py --squares 10x7 --square-mm 20 --paper letter \
    --out /tmp/checkerboard_10x7_20mm_letter.pdf
cmp calibration/checkerboard_10x7_20mm_letter.pdf /tmp/checkerboard_10x7_20mm_letter.pdf
```

## Distribution contents

The repository contains source code, documentation, seven team-authored STL
meshes, a gripper URDF, and the generated printable calibration target. Native
runtime binaries, trained model checkpoints, and recorded datasets are installed
or created separately. Users retain responsibility for the licenses of separately
installed runtimes and any data they distribute.

## Dependency copyright and license material

### numpy

- Assessed version: 2.4.6.
- License: BSD-3-Clause.
- Upstream source: [numpy](https://github.com/numpy/numpy).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/numpy/2.4.6/).

```text
Copyright (c) 2005-2025, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Pillow

- Assessed version: 13.0.0.
- License: MIT-CMU.
- Upstream source: [Pillow](https://github.com/python-pillow/Pillow).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/Pillow/13.0.0/).

```text
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

### pyserial

- Assessed version: 3.5.
- License: BSD-3-Clause.
- Upstream source: [pyserial](https://github.com/pyserial/pyserial).
- Assessed license/distribution reference: [upstream material](https://github.com/pyserial/pyserial/blob/v3.5/LICENSE.txt).

```text
Copyright (c) 2001-2020 Chris Liechti <cliechti@gmx.net>
All Rights Reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following
    disclaimer in the documentation and/or other materials provided
    with the distribution.

  * Neither the name of the copyright holder nor the names of its
    contributors may be used to endorse or promote products derived
    from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

---------------------------------------------------------------------------
Note:
Individual files contain the following tag instead of the full license text.

    SPDX-License-Identifier:    BSD-3-Clause

This enables machine processing of license information based on the SPDX
License Identifiers that are here available: http://spdx.org/licenses/
```

### imageio

- Assessed version: 2.38.1.
- License: BSD-2-Clause.
- Upstream source: [imageio](https://github.com/imageio/imageio).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/imageio/2.38.1/).

Used by the calib extra.

```text
Copyright (c) 2014-2026, imageio developers
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### scipy

- Assessed version: 1.17.1.
- License: BSD-3-Clause.
- Upstream source: [scipy](https://github.com/scipy/scipy).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/scipy/1.17.1/).

Used by the calib and slam extras.

```text
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### matplotlib

- Assessed version: 3.11.2.
- License: Matplotlib license (PSF-based).
- Upstream source: [matplotlib](https://github.com/matplotlib/matplotlib).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/matplotlib/3.11.2/).

Used by the slam extra. Both current and historical Matplotlib license agreements from the direct component are retained below.

```text
License agreement for matplotlib versions 1.3.0 and later
=========================================================

1. This LICENSE AGREEMENT is between the Matplotlib Development Team
("MDT"), and the Individual or Organization ("Licensee") accessing and
otherwise using matplotlib software in source or binary form and its
associated documentation.

2. Subject to the terms and conditions of this License Agreement, MDT
hereby grants Licensee a nonexclusive, royalty-free, world-wide license
to reproduce, analyze, test, perform and/or display publicly, prepare
derivative works, distribute, and otherwise use matplotlib
alone or in any derivative version, provided, however, that MDT's
License Agreement and MDT's notice of copyright, i.e., "Copyright (c)
2012- Matplotlib Development Team; All Rights Reserved" are retained in
matplotlib  alone or in any derivative version prepared by
Licensee.

3. In the event Licensee prepares a derivative work that is based on or
incorporates matplotlib or any part thereof, and wants to
make the derivative work available to others as provided herein, then
Licensee hereby agrees to include in any such work a brief summary of
the changes made to matplotlib .

4. MDT is making matplotlib available to Licensee on an "AS
IS" basis.  MDT MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, MDT MAKES NO AND
DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF MATPLOTLIB
WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.

5. MDT SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF MATPLOTLIB
 FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR
LOSS AS A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING
MATPLOTLIB , OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF
THE POSSIBILITY THEREOF.

6. This License Agreement will automatically terminate upon a material
breach of its terms and conditions.

7. Nothing in this License Agreement shall be deemed to create any
relationship of agency, partnership, or joint venture between MDT and
Licensee.  This License Agreement does not grant permission to use MDT
trademarks or trade name in a trademark sense to endorse or promote
products or services of Licensee, or any third party.

8. By copying, installing or otherwise using matplotlib ,
Licensee agrees to be bound by the terms and conditions of this License
Agreement.

License agreement for matplotlib versions prior to 1.3.0
========================================================

1. This LICENSE AGREEMENT is between John D. Hunter ("JDH"), and the
Individual or Organization ("Licensee") accessing and otherwise using
matplotlib software in source or binary form and its associated
documentation.

2. Subject to the terms and conditions of this License Agreement, JDH
hereby grants Licensee a nonexclusive, royalty-free, world-wide license
to reproduce, analyze, test, perform and/or display publicly, prepare
derivative works, distribute, and otherwise use matplotlib
alone or in any derivative version, provided, however, that JDH's
License Agreement and JDH's notice of copyright, i.e., "Copyright (c)
2002-2011 John D. Hunter; All Rights Reserved" are retained in
matplotlib  alone or in any derivative version prepared by
Licensee.

3. In the event Licensee prepares a derivative work that is based on or
incorporates matplotlib  or any part thereof, and wants to
make the derivative work available to others as provided herein, then
Licensee hereby agrees to include in any such work a brief summary of
the changes made to matplotlib.

4. JDH is making matplotlib  available to Licensee on an "AS
IS" basis.  JDH MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, JDH MAKES NO AND
DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF MATPLOTLIB
WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.

5. JDH SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF MATPLOTLIB
 FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR
LOSS AS A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING
MATPLOTLIB , OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF
THE POSSIBILITY THEREOF.

6. This License Agreement will automatically terminate upon a material
breach of its terms and conditions.

7. Nothing in this License Agreement shall be deemed to create any
relationship of agency, partnership, or joint venture between JDH and
Licensee.  This License Agreement does not grant permission to use JDH
trademarks or trade name in a trademark sense to endorse or promote
products or services of Licensee, or any third party.

8. By copying, installing or otherwise using matplotlib,
Licensee agrees to be bound by the terms and conditions of this License
Agreement.
```

### viser

- Assessed version: 1.1.1.
- License: Apache-2.0.
- Upstream source: [viser](https://github.com/viser-project/viser).
- Assessed license/distribution reference: [upstream material](https://github.com/viser-project/viser/blob/v1.1.1/LICENSE).

Used by the viz extra. The inspected distribution LICENSE contains Apache-2.0 terms and its standard appendix, without a project-specific copyright attribution in that license file. Apache-2.0 terms are reproduced in [LICENSE](LICENSE).

### yourdfpy

- Assessed version: 0.0.60.
- License: MIT.
- Upstream source: [yourdfpy](https://github.com/clemense/yourdfpy).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/yourdfpy/0.0.60/).

Used by the viz extra. The distribution AUTHORS.md identifies Clemens Eppner.

```text
The MIT License (MIT)

Copyright (c) 2021 Clemens Eppner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### tqdm

- Assessed version: 4.70.1.
- License: MPL-2.0 AND MIT.
- Upstream source: [tqdm](https://github.com/tqdm/tqdm).
- Assessed license/distribution reference: [upstream material](https://pypi.org/project/tqdm/4.70.1/).

Optional rectification progress display; also used by Viser and SAM2. OpenJaws imports the separately installed package without changing or bundling it. In optional SAM2 masking it runs in the same Python process as PyTorch/CUDA. The upstream notice includes MPL-2.0 Exhibit A and links to the full MPL terms.

```text
`tqdm` is a product of collaborative work.
Unless otherwise stated, all authors (see commit logs) retain copyright
for their respective work, and release the work under the MIT licence
(text below).

Exceptions or notable authors are listed below
in reverse chronological order:

* files: *
  MPL-2.0 2015-2026 (c) Casper da Costa-Luis
  [casperdcl](https://github.com/casperdcl).
* files: tqdm/_tqdm.py
  MIT 2016 (c) [PR #96] on behalf of Google Inc.
* files: tqdm/_tqdm.py README.rst .gitignore
  MIT 2013 (c) Noam Yorav-Raphael, original author.

[PR #96]: https://github.com/tqdm/tqdm/pull/96


Mozilla Public Licence (MPL) v. 2.0 - Exhibit A
-----------------------------------------------

This Source Code Form is subject to the terms of the
Mozilla Public License, v. 2.0.
If a copy of the MPL was not distributed with this project,
You can obtain one at https://mozilla.org/MPL/2.0/.


MIT License (MIT)
-----------------

Copyright (c) 2013 noamraph

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### OpenCV

- Assessed version: 4.13.0.
- License: Apache-2.0.
- Upstream source: [OpenCV](https://github.com/opencv/opencv).
- Assessed license/distribution reference: [upstream material](https://github.com/opencv/opencv/blob/4.13.0/LICENSE).

The separately built runtime supplies capture, calibration, rectification and fiducials. The inspected root LICENSE contains Apache-2.0 terms; no separate root NOTICE was found at this tag. Apache-2.0 terms are reproduced in [LICENSE](LICENSE). Native runtime dependency notices remain with the selected build.

### cuVSLAM

- Assessed version: 16.0.0.
- License: NVIDIA Community License.
- Upstream source: [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM).
- Assessed license/distribution reference: [upstream material](https://github.com/nvidia-isaac/cuVSLAM/blob/v16.0.0/LICENSE).

Installed separately and accessed through the cuVSLAM worker interpreter. Its NVIDIA-platform restriction applies. No upstream source or binaries are bundled.

```text
NVIDIA Community License

TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION ON NVIDIA PLATFORMS

The NVIDIA Works released under this License are intended to be used to enable the further development of AI and robotics technologies. Such Works have been designed, tested and optimized for use on NVIDIA Platforms, and the License grants permission to use the Works solely on such platforms.

Subject to the terms of this License, NVIDIA confirms that:

* Works are commercially usable.

* You may create and distribute Derivative Works.

* NVIDIA does not claim ownership to any outputs generated using the Works or Derivative Works.

By using, reproducing, modifying, distributing, performing or displaying any portion or element of the Works or Derivative Works, or otherwise accepting the terms of this License, you agree to be bound by this License.

1. Definitions.

"License" shall mean the terms and conditions for use, reproduction, and distribution as defined by Sections 1 through 10 of this document.

"Legal Entity" shall mean the union of the acting entity and all other entities that control, are controlled by, or are under common control with that entity. For the purposes of this definition, "control" means (i) the power, direct or indirect, to cause the direction or management of such entity, whether by contract or otherwise, or (ii) ownership of fifty percent (50%) or more of the outstanding shares, or (iii) beneficial ownership of such entity.

"You" (or "Your") shall mean an individual or Legal Entity exercising permissions granted by this License.

"Work" shall mean the work of authorship, software (including binary code and source code), configuration files and documentation, made available under the License, as indicated by a copyright notice that is included in or attached to the work (an example is provided in the Appendix below).

"Derivative Works" shall mean any work, whether in source or object form, that is based on (or derived from) the Work and for which the editorial revisions, annotations, elaborations, or other modifications represent, as a whole, an original work of authorship. For the purposes of this License, Derivative Works shall not include works that remain separable from, or merely link (or bind by name) to the interfaces of, the Work and Derivative Works thereof.

2. Grant of License. Subject to the terms and conditions of this License, NVIDIA hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable license to use, reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense (through multiple tiers), and distribute the Work and such Derivative Works in source or object form solely on systems with NVIDIA GPUs or CPUs, or for networking a system with NVIDIA HCAs (collectively, "NVIDIA Platforms").

If You institute patent or copyright litigation against any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the Work or an output from the Work constitutes direct or contributory patent or copyright infringement, then any licenses granted to You under this License for that Work shall terminate as of the date such litigation is filed.

3. Redistribution. You may reproduce and distribute copies of the Work or Derivative Works thereof in any medium, with or without modifications, and in source or object form, provided that You meet the following conditions:

    a. You must give any other recipients of the Work or Derivative Works a copy of this License; and

    b. You must retain, in the source form of any Derivative Works that You distribute, all copyright, patent, trademark, and attribution notices from the source form of the Work, excluding those notices that do not pertain to any part of the Derivative Works; and

    c. If the Work includes a "NOTICE" text file as part of its distribution, then any Derivative Works that You distribute must include a readable copy of the following attribution notice within a "Notice" text file with such copies and the following statement: "Licensed by NVIDIA Corporation under the NVIDIA Community License."

You may add Your own copyright statement to Your modifications and may provide additional or different license terms and conditions for use, reproduction, or distribution of Your modifications, or for any such Derivative Works as a whole, provided Your use, reproduction, and distribution of the Work otherwise complies with the conditions stated in this License.

4. Trademarks. This License does not grant permission to use the trade names, trademarks, service marks, or product names of NVIDIA, except as required for reasonable and customary use in describing the origin of the Work and reproducing the content of the NOTICE file.

5. Disclaimer of Warranty. Unless required by applicable law or agreed to in writing, NVIDIA provides the Work on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied, including, without limitation, any warranties or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE. You are solely responsible for determining the appropriateness of using or redistributing the Work and assume any risks associated with Your exercise of permissions under this License.

6. Limitation of Liability. In no event and under no legal theory, whether in tort (including negligence), contract, or otherwise, unless required by applicable law (such as deliberate and grossly negligent acts) or agreed to in writing, shall NVIDIA be liable to You for damages, including any direct, indirect, special, incidental, or consequential damages of any character arising as a result of this License or out of the use or inability to use the Work, a Derivative Work or an output from the Work or Derivative Work (including but not limited to damages for loss of goodwill, work stoppage, computer failure or malfunction, or any and all other commercial damages or losses), even if NVIDIA has been advised of the possibility of such damages.

7. Accepting Warranty or Additional Liability. While redistributing the Work or Derivative Works thereof, You may choose to offer, and charge a fee for, acceptance of support, warranty, indemnity, or other liability obligations and/or rights consistent with this License. However, in accepting such obligations, You may act only on Your own behalf and on Your sole responsibility, not on behalf of NVIDIA, and only if You agree to indemnify, defend, and hold NVIDIA harmless for any liability incurred by, or claims asserted against, NVIDIA by reason of your accepting any such warranty or additional liability. You will indemnify and hold harmless NVIDIA from and against any claim by any third party arising out of or related to your use or distribution of the Works, Derivative Works thereof, or output from the Works or Derivative Works.

8. Feedback. NVIDIA appreciates your feedback, including any suggestions, requests, fixes, code contributions, modifications, and enhancements, and You agree that NVIDIA may use it without restriction or compensation to You.

9. Governing Law. This Agreement will be governed in all respects by the laws of the United States and the laws of the State of Delaware, without regard to conflict of laws principles or the United Nations Convention on Contracts for the International Sale of Goods. The state and federal courts residing in Santa Clara County, California will have exclusive jurisdiction over any dispute or claim arising out of or related to this Agreement, and the parties irrevocably consent to personal jurisdiction and venue in those courts; except that, either party may apply for injunctive remedies or an equivalent type of urgent legal relief in any jurisdiction.

10. Trade and Compliance. You agree to comply with all applicable export, import, trade and economic sanctions laws and regulations, as amended, including without limitation U.S. Export Administration Regulations and Office of Foreign Assets Control regulations. These laws include restrictions on destinations, end-users and end-use.

(v. February 25, 2026)

END OF TERMS AND CONDITIONS
```

### SAM2

- Assessed version: sam2.1 tag; SAM2.1 large checkpoint.
- License: Apache-2.0.
- Upstream source: [SAM2](https://github.com/facebookresearch/sam2).
- Assessed license/distribution reference: [upstream material](https://github.com/facebookresearch/sam2/blob/sam2.1/LICENSE).

Optional masking runtime. Upstream identifies Meta as the project author. The inspected root LICENSE contains Apache-2.0 terms; no separate root NOTICE was found at this tag. Apache-2.0 terms are reproduced in [LICENSE](LICENSE). Code and checkpoint are obtained separately; no weights are bundled.

Copyright notice from the assessed `sam2/build_sam.py` source:

```text
# Copyright (c) Meta Platforms, Inc. and affiliates.
```

### PyTorch

- Assessed version: 2.9.1 source license.
- License: BSD-3-Clause.
- Upstream source: [PyTorch](https://github.com/pytorch/pytorch).
- Assessed license/distribution reference: [upstream material](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE).

Used by optional SAM2 masking. The installed version and CPU/CUDA build depend on the user-supplied environment. This reference identifies the inspected source license, not a required version or a qualification of a particular binary build.

```text
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2024 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### Dynamixel2Arduino

- Assessed version: 0.8.2.
- License: Apache-2.0.
- Upstream source: [Dynamixel2Arduino](https://github.com/ROBOTIS-GIT/Dynamixel2Arduino).
- Assessed license/distribution reference: [upstream material](https://downloads.arduino.cc/libraries/github.com/ROBOTIS-GIT/Dynamixel2Arduino-0.8.2.zip).

Assessed from the installed 0.8.2 library and its root LICENSE. The upstream source header is retained below. Full Apache-2.0 terms are reproduced in [LICENSE](LICENSE). Linked when the user compiles controller firmware; not vendored into OpenJaws.

```text
/*******************************************************************************
* Copyright 2016 ROBOTIS CO., LTD.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/
```

### OpenRB-150 board support

- Assessed version: 0.2.1.
- License: Repository Apache-2.0; Arduino core/variant LGPL-2.1-or-later.
- Upstream source: [OpenRB-150 board support](https://github.com/ROBOTIS-GIT/OpenRB-150).
- Assessed license/distribution reference: [upstream material](https://github.com/ROBOTIS-GIT/OpenRB-150/releases/download/0.2.1/OpenRB-150.zip).

The assessed board-package root LICENSE contains Apache-2.0 terms. Its Arduino core and OpenRB variant retain their own LGPL-2.1-or-later notices, reproduced below from variants/OpenRB-150/variant.cpp and cores/arduino/wiring.c. See the [variant source](https://github.com/ROBOTIS-GIT/OpenRB-150/blob/master/variants/OpenRB-150/variant.cpp), [core source](https://github.com/ROBOTIS-GIT/OpenRB-150/blob/master/cores/arduino/wiring.c), and [LGPL-2.1 text](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html). These are linked into firmware when the user compiles the sketch. The controller runs separately and communicates with the host over USB serial; CUDA/cuVSLAM run on the host. No board sources, toolchain, or compiled firmware are bundled. Other board-package/toolchain files retain their respective notices.

```text
/*
  Copyright (c) 2014-2015 Arduino LLC.  All right reserved.

  This library is free software; you can redistribute it and/or
  modify it under the terms of the GNU Lesser General Public
  License as published by the Free Software Foundation; either
  version 2.1 of the License, or (at your option) any later version.

  This library is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
  See the GNU Lesser General Public License for more details.

  You should have received a copy of the GNU Lesser General Public
  License along with this library; if not, write to the Free Software
  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
*/

/*
  Copyright (c) 2015 Arduino LLC.  All right reserved.

  This library is free software; you can redistribute it and/or
  modify it under the terms of the GNU Lesser General Public
  License as published by the Free Software Foundation; either
  version 2.1 of the License, or (at your option) any later version.

  This library is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
  See the GNU Lesser General Public License for more details.

  You should have received a copy of the GNU Lesser General Public
  License along with this library; if not, write to the Free Software
  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
*/
```

### setuptools

- Assessed version: 84.0.0.
- License: MIT.
- Upstream source: [setuptools](https://github.com/pypa/setuptools).
- Assessed license/distribution reference: [upstream material](https://github.com/pypa/setuptools/blob/v84.0.0/LICENSE).

The manifests require setuptools >=77. The assessed LICENSE contains the following MIT terms, without a copyright line in that file.

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.
```

### CMake

- Assessed version: 3.31.6 source license.
- License: BSD-3-Clause.
- Upstream source: [CMake](https://github.com/Kitware/CMake).
- Assessed license/distribution reference: [upstream material](https://github.com/Kitware/CMake/blob/v3.31.6/Copyright.txt).

Build tool for the separately installed OpenCV runtime. The source reference identifies the copyright/license material inspected, without prescribing the installed tool version.

```text
CMake - Cross Platform Makefile Generator
Copyright 2000-2024 Kitware, Inc. and Contributors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution.

* Neither the name of Kitware, Inc. nor the names of Contributors
  may be used to endorse or promote products derived from this
  software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

------------------------------------------------------------------------------

The following individuals and institutions are among the Contributors:

* Aaron C. Meadows <cmake@shadowguarddev.com>
* Adriaan de Groot <groot@kde.org>
* Aleksey Avdeev <solo@altlinux.ru>
* Alexander Neundorf <neundorf@kde.org>
* Alexander Smorkalov <alexander.smorkalov@itseez.com>
* Alexey Sokolov <sokolov@google.com>
* Alex Merry <alex.merry@kde.org>
* Alex Turbov <i.zaufi@gmail.com>
* Andreas Pakulat <apaku@gmx.de>
* Andreas Schneider <asn@cryptomilk.org>
* André Rigland Brodtkorb <Andre.Brodtkorb@ifi.uio.no>
* Axel Huebl, Helmholtz-Zentrum Dresden - Rossendorf
* Benjamin Eikel
* Bjoern Ricks <bjoern.ricks@gmail.com>
* Brad Hards <bradh@kde.org>
* Christopher Harvey
* Christoph Grüninger <foss@grueninger.de>
* Clement Creusot <creusot@cs.york.ac.uk>
* Daniel Blezek <blezek@gmail.com>
* Daniel Pfeifer <daniel@pfeifer-mail.de>
* Dawid Wróbel <me@dawidwrobel.com>
* Enrico Scholz <enrico.scholz@informatik.tu-chemnitz.de>
* Eran Ifrah <eran.ifrah@gmail.com>
* Esben Mose Hansen, Ange Optimization ApS
* Geoffrey Viola <geoffrey.viola@asirobots.com>
* Google Inc
* Gregor Jasny
* Helio Chissini de Castro <helio@kde.org>
* Ilya Lavrenov <ilya.lavrenov@itseez.com>
* Insight Software Consortium <insightsoftwareconsortium.org>
* Intel Corporation <www.intel.com>
* Jan Woetzel
* Jordan Williams <jordan@jwillikers.com>
* Julien Schueller
* Kelly Thompson <kgt@lanl.gov>
* Konstantin Podsvirov <konstantin@podsvirov.pro>
* Laurent Montel <montel@kde.org>
* Mario Bensi <mbensi@ipsquad.net>
* Martin Gräßlin <mgraesslin@kde.org>
* Mathieu Malaterre <mathieu.malaterre@gmail.com>
* Matthaeus G. Chajdas
* Matthias Kretz <kretz@kde.org>
* Matthias Maennich <matthias@maennich.net>
* Michael Hirsch, Ph.D. <www.scivision.co>
* Michael Stürmer
* Miguel A. Figueroa-Villanueva
* Mike Durso <rbprogrammer@gmail.com>
* Mike Jackson
* Mike McQuaid <mike@mikemcquaid.com>
* Nicolas Bock <nicolasbock@gmail.com>
* Nicolas Despres <nicolas.despres@gmail.com>
* Nikita Krupen'ko <krnekit@gmail.com>
* NVIDIA Corporation <www.nvidia.com>
* OpenGamma Ltd. <opengamma.com>
* Patrick Stotko <stotko@cs.uni-bonn.de>
* Per Øyvind Karlsen <peroyvind@mandriva.org>
* Peter Collingbourne <peter@pcc.me.uk>
* Petr Gotthard <gotthard@honeywell.com>
* Philip Lowman <philip@yhbt.com>
* Philippe Proulx <pproulx@efficios.com>
* Raffi Enficiaud, Max Planck Society
* Raumfeld <raumfeld.com>
* Roger Leigh <rleigh@codelibre.net>
* Rolf Eike Beer <eike@sf-mail.de>
* Roman Donchenko <roman.donchenko@itseez.com>
* Roman Kharitonov <roman.kharitonov@itseez.com>
* Ruslan Baratov
* Sebastian Holtermann <sebholt@xwmw.org>
* Stephen Kelly <steveire@gmail.com>
* Sylvain Joubert <joubert.sy@gmail.com>
* The Qt Company Ltd.
* Thomas Sondergaard <ts@medical-insight.com>
* Tobias Hunger <tobias.hunger@qt.io>
* Todd Gamblin <tgamblin@llnl.gov>
* Tristan Carel
* University of Dundee
* Vadim Zhukov
* Will Dicharry <wdicharry@stellarscience.com>

See version control history for details of individual contributions.

The above copyright and license notice applies to distributions of
CMake in source and binary form.  Third-party software packages supplied
with CMake under compatible licenses provide their own copyright notices
documented in corresponding subdirectories or source files.

------------------------------------------------------------------------------

CMake was initially developed by Kitware with the following sponsorship:

 * National Library of Medicine at the National Institutes of Health
   as part of the Insight Segmentation and Registration Toolkit (ITK).

 * US National Labs (Los Alamos, Livermore, Sandia) ASC Parallel
   Visualization Initiative.

 * National Alliance for Medical Image Computing (NAMIC) is funded by the
   National Institutes of Health through the NIH Roadmap for Medical Research,
   Grant U54 EB005149.

 * Kitware, Inc.
```
