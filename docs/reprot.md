# Happy Face Camera Pipeline Presentation Summary

## 1. Project Goal

The project detects faces from a live camera feed, transforms each detected face toward a happier expression, and outputs the processed video.

## 2. Current Pipeline

| Stage | Execution location | Description |
| --- | --- | --- |
| Input / preprocessing | CPU | Reads camera frames and prepares crop, resize, and alignment inputs for the models. |
| Face detection | NPU | Uses a YOLOv5-face-s family model to detect face bboxes and 5-point landmarks. |
| Detection postprocess | CPU | Decodes model output, applies confidence filtering, and runs NMS to select the final face. |
| 3D face estimation | NPU | Uses TDDFA_V2_MobileNet05 to infer 3DMM parameters. |
| Landmark recovery | CPU | Uses the BFM decoder to convert 3DMM parameters into 68-point landmarks. |
| Face transformation | CPU | Applies mesh warping by moving mouth-corner, cheek, and eye-area controls based on landmarks. |
| Happy-score evaluation | NPU | Uses Facial Expression Recognition MobileFaceNet to compute emotion probabilities. |
| Candidate evaluation / selection | CPU + NPU | CPU generates transformed candidates; NPU evaluates each candidate's happy score. |
| Video output | CPU | Applies the selected transformation to the frame and outputs video. |

3DMM parameters are numeric vectors that compactly represent 3D face shape, expression, and pose. Landmarks are facial reference points such as eyes, nose, mouth, and jawline; 5-point landmarks are used for alignment, and 68-point landmarks are used as transformation controls.

## 3. Implemented Features

- Reuses face detection and landmark results for several frames to reduce NPU inference frequency.
- Generates multiple smile-pattern and strength candidates, then selects the best candidate using the expression model's happy score.
- Reuses the previous best transformation on frames where no new search is performed.
- Runs candidate search in a background thread to reduce blocking in the frame output loop.
- Adds short yields between candidate evaluations to reduce bursts of CPU postprocessing and NPU inference.
