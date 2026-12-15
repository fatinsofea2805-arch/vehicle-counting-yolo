# 🚗 Traffic Vehicle Counting with YOLO11 + ByteTrack

A real-time Computer Vision pipeline that **detects, tracks and counts vehicles** (cars, motorcycles, buses, trucks) in traffic video and turns the footage into traffic statistics.

![Demo](demo.gif)

**Live demo:** _coming soon_ (Streamlit dashboard)

## How It Works
1. **Detection:** A pretrained YOLO11n model (COCO) finds vehicles in each frame
2. **Tracking:** ByteTrack gives each vehicle a persistent ID across frames
3. **Counting:** A vehicle is counted once, at the moment its centre point crosses a virtual line. Tracking IDs stop the same vehicle from being counted twice
4. **Analytics:** Counts per vehicle type, cumulative count over time, and an estimate of traffic flow (vehicles/minute)

## Results
| Vehicle | Count |
|---|---|
| Car | 22 |
| Motorcycle | 0 |
| Bus | 0 |
| Truck | 12 |
| **Total** | **34** |

Test video: 30 seconds of two-way highway traffic filmed from above (1080p).
Estimated flow: **~67 vehicles/minute**

> Note: some vans are labelled as trucks, because COCO has no separate van class.

![Traffic analysis](traffic_analysis.png)

## Interactive Dashboard
`streamlit_app.py` runs the same pipeline behind a web dashboard. The dashboard itself (`dashboard.html`) is built with React and Chart.js and shows:
- Live KPI cards (total, flow rate, cars, heavy vehicles, motorcycles)
- Cumulative count, vehicle mix and arrivals-per-second charts
- Counts by direction of travel
- The annotated video with a clickable list of count events
- A filterable events table with CSV export

Run it locally:
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Notebook
1. Open `Vehicle_Counting_YOLO.ipynb` in Google Colab (a T4 GPU runtime is fastest)
2. Upload a traffic video (fixed camera, top-down angle works best)
3. Adjust `LINE_RATIO` so the counting line crosses the road
4. Run all cells

## Tech Stack
Python · Ultralytics YOLO11 · ByteTrack · OpenCV · Streamlit · React · Chart.js

## Limitations & Future Work
- Occlusion (overlapping vehicles), night-time footage and rain can reduce accuracy
- The pretrained COCO model is not tuned for Malaysian traffic. Fine-tuning on local footage could help
- Possible extensions: speed estimation, lane-level counting, congestion alerts
