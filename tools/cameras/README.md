# tools/cameras

Cameras in one set of conventions, contract `cameras` 1.0 (infrastructure `contracts/cameras`, spec "Camera representation and interoperability"), and the adapters to the formats around us. Every other tool reads and writes cameras through here.

```python
from tools.cameras.model import Camera
cam = Camera.from_doc(doc)          # calibration, image geometry, pose; refuses what the contract does not take
uv, seen = cam.project(points)      # working-picture pixels, corner convention (top-left pixel centre 0.5, 0.5)
origins, dirs = cam.rays(uv)        # rays in the pose's frame
cam.in_picture(uv)                  # inside the picture and its mask
cam.effective_pinhole()             # (K, R, centre), or why no plain pinhole holds the camera
```

- Projections: pinhole (Brown-Conrady), orthographic, four fisheyes (Kannala-Brandt on the equidistant one), equirectangular, cubemap (cameras 1.3: a 6 x 1 strip of 90° faces; a pixel near a face edge is measured on the face it was seen on).
- Image operations, sensor to working picture: crop, resize, quarter turns, mirror, warp, and a mask.
- `exif.readings`: every reading a picture's EXIF allows (a crop and a resize are two candidates), with the lens rules' focal lengths and the orientation as image operations.
- `bcf.read` / `bcf.write`: BCF viewpoints; what BCF cannot hold (an off-centre principal point, a mask, the uncertainty) is listed as lost, and a viewpoint we exported carries a GUID from its `solutionRef`, so `bcf.is_our_export` refuses it as new evidence.
- `colmap.read_text` / `colmap.write_text`: COLMAP's text model. COLMAP's pixel convention is ours, so pixels pass unchanged; a camera COLMAP cannot hold is refused with the reason, and what it loses (a mask) is listed.
- OpenCV pixels (centres at integers) enter through `from_opencv_pixels` (+0.5), at the edge, never inside the solver.

Tests: `lite_step/tests/test_tools_cameras.py` checks every golden camera of the contract (written by a separate generator in infrastructure) to 1e-6 px and 1e-9 rad. Copy `schema.json` and the fixtures again when the contract changes; the test says when they drift.

## Stage 0: the projection and the picture area

`stage0.py` covers stage 0 of the staged alignment spec.

- `projections(candidates, edges, sigma_px)` gives camera-evidence 1.1 `projections`. Each candidate is a cameras 1.0 camera plus where it came from (EXIF, `LensModel`, a guess).
  - Each candidate is tested on the same edges by the **straight-edge test on rays**: each edge's pixels become rays through the candidate's own numbers, and each ray's angle to the best plane through the centre is whitened by the pixel sigma carried through the projection.
  - An edge needs at least 3 samples, because two rays always lie in a plane.
  - An `orthographic` candidate is tested on its pixels against their best line.
  - A candidate is kept while the chi-square of its edges is within the 99.9 % quantile. The candidates that are not kept stay listed, with their misfit and why.
- `picture_area(image)` gives camera-evidence 1.1 `pictureArea`: the convex hull, in corner pixels, of the pixels that differ from the border's single colour (black bars, a mat, a rotated crop's corners). It is the whole frame when no such border exists.

Fitting a fisheye's own numbers before the test is P3's work; here each candidate is tested at the numbers it is given.

Test: `test_tools_cameras_stage0.py`.
