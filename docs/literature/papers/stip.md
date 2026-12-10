# Spatiotemporal Relationship Reasoning for Pedestrian Intent Prediction

Liu et al., IEEE Robotics and Automation Letters, 2020. Reviewed 2026-11-27. [Author manuscript](https://arxiv.org/abs/2002.08945) · [DOI](https://doi.org/10.1109/LRA.2020.2976305).

## Task and evidence

The paper builds graphs from segmented RGB instances and geometric relationships, including the target pedestrian, scene objects and other agents. Graph convolutions capture within-frame relations and recurrent processing connects them over time. The pedestrian-centric task forecasts crossing for a person. A separate location-centric task forecasts whether anyone will cross a designated region in front of the ego vehicle. The paper evaluates on JAAD and introduces the multi-camera STIP dataset. In its STIP comparison of two seconds observed and one second predicted, Table VIII reports mean forecast accuracy of 78.68% from the front camera and 81.20% from three cameras. [Paper, §§III–IV and Table VIII](https://arxiv.org/pdf/2002.08945).

## Connection to our work

Useful precedent for explicit target–scene relations and camera-coverage comparisons. Road-region selection and full supplied-track classification answer different questions. A close- or camera-visible-only evaluation would change our population, especially on LOKI. Report those slices alongside the full population if they help explain modality contribution. The forecasting accuracy does not establish that instance graphs would improve our labeler.
