**StrokeSense: Pose-Based Tennis Stroke Recognition.** Group \#17. Hamza Amar, Qasim Amar, Justin Wang

**Problem and Motivation:** Our target client is a tennis coaching startup that wants to use an app to record a user's training sessions and automatically label each stroke. So it can count shots by type, track progress, and flag strokes for a coach to review. Several of the 12 strokes look nearly identical (e.g., flat vs. slice forehand), so a model must catch subtle differences in motion over time. Hand-crafted features struggle with raw video, while deep sequence and video models learn these patterns directly. In addition, we plan to test whether a lightweight pose estimation model can achieve performance comparable to that of a large video model, an important reference for evaluating backend computational cost and response speed.

**Related Work:** The THETIS authors \[1\] reached 54% to 60% with Kinect skeletons and depth. Pretrained CNN features fed into LSTMs reached 47% \[2\] and 75% \[4\], a frame-weighted LSTM reached 74% \[3\], and a fine-tuned SlowFast network reached 74% \[5\]. Unlike these, we use 2D pose keypoints from plain RGB video, which a phone can produce.

**Dataset.** THETIS \[1\] ([https\://github.com/THETIS-dataset/dataset](https://github.com/THETIS-dataset/dataset) ) has 1,980 RGB clips of 55 players performing 12 strokes (variants of forehand, backhand, volley, serve, and smash), with 165 clips per class. For Model A, MediaPipe Pose \[7\] extracts 33 keypoints per frame, normalized to the hips and resampled to a 64 x 99 sequence. For Model B, we sample 16 frames per clip at 112 x 112\. We split by player (70/15/15) so no player appears in both training and testing, and augment with small rotations and time-stretching, but no horizontal flips since they turn forehands into backhands. THETIS is one of the only public fine-grained stroke datasets, and its fixed RGB camera resembles a phone on a tripod.

**Proposed Methods.** Model A is a 2-layer bidirectional LSTM (128 units, dropout 0.3) trained from scratch with Adam (learning rate 1e-3) and early stopping. Model B is torchvision's R(2+1)D-18 \[6\], pretrained on Kinetics-400, with a new 12-class head. We first train only the head, then unfreeze the last block at learning rate 1e-4.

**Evaluation Plan.** Both models output probabilities over the 12 classes. We report accuracy, macro F1 (performance on every stroke), a confusion matrix (which strokes get mixed up), and inference time (important for mobile). Baselines are random guessing (8.3%) and a random forest on keypoint summary statistics. We use the same player-based split for both models, and the test set is held out until final evaluation.

**Potential Challenges.** Model A trains in minutes. Model B should need under 8 GB of GPU memory and about 1 to 3 hours per run on TALC. Other risks are overfitting with about 115 training clips per class, missed keypoints during fast motion, strokes that differ mainly in wrist motion, and indoor ballless footage that may not generalize to real courts. We may need help with efficient video loading in PyTorch.

**References**

1. Gourgari et al., "THETIS: Three Dimensional Tennis Shots, a Human Action Dataset," CVPR Workshops, 2013\.  
2. Vinyes Mora and Knottenbelt, "Deep Learning for Domain-Specific Action Recognition in Tennis," CVPR Workshops, 2017\.  
3. Cai et al., "RGB Video Based Tennis Action Recognition Using a Deep Historical LSTM," arXiv:1808.00845, 2018\.  
4. Sen et al., "Sequence Recognition of Indoor Tennis Actions Using Transfer Learning and LSTM," 2022\.  
5. Hovad et al., "Classification of Tennis Actions Using Deep Learning," arXiv:2402.02545, 2024\.  
6. Tran et al., "A Closer Look at Spatiotemporal Convolutions for Action Recognition," CVPR, 2018\.  
7. Google, MediaPipe Pose Landmarker, ai.google.dev/edge/mediapipe.