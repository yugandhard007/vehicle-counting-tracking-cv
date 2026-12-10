# Vehicle Counting & Tracking from Traffic Video

Counting vehicles in video is not a detection problem alone: a car visible for 3 seconds at 30 fps would be counted 90 times. This project combines a detector with a multi-object tracker so each vehicle keeps one ID, and counts it once when it crosses a virtual line.

![result](assets/vehicle_counting_preview.gif)

**Demo** (captioned real output of the YOLOv8 + ByteTrack pipeline, about 35 s): [full video with captions](assets/demo.mp4)

Full result video: [`vehicle-counting-result_2.mp4`](vehicle-counting-result_2.mp4)

## Pipeline

1. **Detection**: YOLOv8x (COCO-pretrained; car, motorcycle, bus, truck). DETR was evaluated as a transformer alternative.
2. **Tracking**: ByteTrack, which also associates low-confidence boxes, so vehicles survive partial occlusion.
3. **Counting**: a line zone (`supervision`) increments in/out counts when a tracked ID crosses it.
4. **Low-light preprocessing**: adaptive histogram equalisation (CLAHE) before detection.

## What's in the repo

| File | What it shows |
|---|---|
| `Counting_vehicle_new.ipynb` | YOLOv8x + ByteTrack line counting, full video annotation |
| `DETR_Object_Tracking.ipynb` | Same pipeline with a DETR detector, for comparison |
| `Computer_Vision_Project_report.pdf` | Report: survey of trackers (SORT, DeepSORT, ByteTrack, SMILEtrack), DETR vs YOLOv8, design choices |

## Design choices

- **ByteTrack over DeepSORT**: no separate re-ID network, so it runs faster and keeps IDs through short occlusions by matching low-score detections in a second pass.
- **YOLOv8 over DETR**: comparable boxes on this footage at a fraction of the inference time, which matters for video.

## Run

Open the notebook in Colab (GPU), run the install cells for `ultralytics`, `supervision` and ByteTrack, then point `SOURCE_VIDEO_PATH` at any traffic video.

## Limitations

- Counting accuracy was checked visually, not against a hand-labelled count. A labelled clip and a count-error metric would make the result measurable.
- Single fixed camera; the counting line is set by hand.

## Team

Joint project with **Amar Parajuli**, supervised by **Dr. Satyajit Das**, IIT Palakkad (Dec 2023).
