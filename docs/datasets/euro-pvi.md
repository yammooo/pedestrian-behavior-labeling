# Euro-PVI — behavior-label supplement

The `ped_intention_1000` release is mounted on Aalto at `/run/media/user20/T9/ped_intention_1000`. It labels a subset of Euro-PVI's original train partition. The package's README, labeling guide, calibration and three CSVs match the local copy by SHA-256. [Readiness audit](../../outputs/experiments/E006b/dataset-readiness-20261123/audit.json).

Section 3 and Table 1 of the original paper describe 3D trajectories and list camera, LiDAR, segmentation maps and IMU data. The paper and supplement do not document pedestrian cuboids or their dimensions and yaw. The annotation schema inside the access-controlled original archive remains unverified. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Bhattacharyya_Euro-PVI_Pedestrian_Vehicle_Interactions_in_Dense_Urban_Centers_CVPR_2021_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Bhattacharyya_Euro-PVI_Pedestrian_Vehicle_CVPR_2021_supplemental.pdf) · [Official release page](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/euro-pvi-dataset).

## Labeled population

| Sequences | Tracks | Native labels at 10 Hz | Moving | Stopped | Waiting to cross | Crossing |
|---:|---:|---:|---:|---:|---:|---:|
| 265 | 1,000 | 30,681 | 16,447 | 4,081 | 1,614 | 8,539 |

The guide specifies causal annotation. Waiting requires visible intent at the road edge. One annotator reviewed suggestions derived from 3D speed, road segmentation and direction. An annotator entered or changed 9,882 frame labels and accepted the suggestion on 20,799. The selected tracks are at least one second long and were screened for image availability. This limits claims about the full Euro-PVI population.

## Inputs and verification

- Track and frame IDs, labels and sensor references agree across CSV and native annotations. All **19,484 RGB** and **19,483 LiDAR** references in the 20,020 native frames exist. **351 labeled frames** lack RGB and **351** lack LiDAR. Keep missing observations separate from label eligibility.
- The label clock is the nominal frame index at 10 Hz. Consecutive image timestamps vary around 100 ms. Keep the original timestamps for provenance. Native JSON contains raw world and camera pedestrian positions and ego position on every labeled frame. The CSV's raw geometry matches to millimeter rounding. It also contains separately smoothed positions and a speed used by the labeling tool.
- The 1280×806 camera and LiDAR share a pixel grid. Each LiDAR row is camera-frame XYZ plus pixel `u, v`. The points cover the camera view. Twelve sampled RGB/LiDAR pairs decoded, with a maximum internal reprojection error of **0.73 px**. The supplied yaw is an estimate fitted from agent positions. The release has 3D positions without pedestrian 3D box extents and LiDAR points without intensity.
- 2D boxes are tracked and smoothed. Native label rows contain **14,871 mask**, **3,736 segmentation**, **11,949 estimated**, and **125 absent or outside** boxes. The 776 old-box flags refer to a previous box export. Record the current box source in evaluation.

The [E006b record](../../experiments/E006b-euro-pvi-direct-transfer/README.md) owns the evaluation split and E005 adapter decisions.
