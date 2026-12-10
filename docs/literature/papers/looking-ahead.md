# Looking Ahead: Anticipating Pedestrians Crossing with Future Frames Prediction

Chaabane et al., WACV 2020. Reviewed 2026-11-27. [Proceedings paper](https://openaccess.thecvf.com/content_WACV_2020/papers/Chaabane_Looking_Ahead_Anticipating_Pedestrians_Crossing_with_Future_Frames_Prediction_WACV_2020_paper.pdf) · [Author manuscript](https://arxiv.org/abs/1910.09077).

## Task and evidence

The model takes 16 observed RGB frames and predicts 16 future frames. A video classifier uses generated frames to predict crossing/non-crossing. The authors jointly train the video prediction and classification modules and report 86.7 AP on JAAD, compared with 85.8 for their separately trained version. Gujjar and Vaughan's earlier video-prediction approach is a related comparison in the paper. [Paper, §§3–4 and Tables 4–5](https://arxiv.org/pdf/1910.09077#page=8).

## Connection to our work

The look-ahead comes from forecasts produced from the history. Our offline input contains actual sensor observations from both sides of the scored frame. Use this paper to clarify the difference in information available at inference. Its AP gives no estimate of how much dense labeling improves from actual future observations. A controlled comparison would train and score past-only and full-track versions on the same current labels and track population.
