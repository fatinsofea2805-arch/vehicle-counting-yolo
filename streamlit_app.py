import base64, json, os, subprocess, tempfile, time
from pathlib import Path

import cv2
import streamlit as st
import streamlit.components.v1 as components
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
BOX_COLORS = {"car": (248, 189, 56), "motorcycle": (21, 204, 250), "bus": (60, 146, 251), "truck": (252, 132, 192)}
MAX_SECONDS = 10   # keep processing time reasonable on free CPU hosting
MAX_SIDE = 960     # downscale large videos for speed
IMGSZ = 960        # larger inference size helps with small, top-down vehicles
EXAMPLE = "example_traffic.mp4"
DASHBOARD = Path(__file__).parent / "dashboard.html"

st.set_page_config(page_title="Traffic Analytics", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding: 1.2rem 1.5rem 0; max-width: 1400px;}
header[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {border-right: 1px solid #1f2937;}
section[data-testid="stSidebar"] h2 {font-size: 1.15rem; margin-bottom: 0;}
.side-sub {color: #94a3b8; font-size: .85rem; margin: .2rem 0 1rem;}
.side-label {color: #94a3b8; font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; margin: 1.2rem 0 .3rem;}
.stButton > button {border-radius: 8px; font-weight: 600; height: 2.8rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return YOLO("yolo11n.pt")


def analyse(video_path, line_ratio, conf, on_progress):
    """Detect, track and count vehicles. Returns the data the dashboard needs."""
    t0 = time.time()
    model = load_model()
    model.predictor = None  # reset tracker state between runs

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, MAX_SIDE / max(W, H))
    W, H = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    n_total = max(1, min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(fps * MAX_SECONDS)))
    line_y = int(H * line_ratio)

    tmp = tempfile.mkdtemp()
    raw, final = os.path.join(tmp, "raw.mp4"), os.path.join(tmp, "result.mp4")
    out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    prev_y, counted, events, timeline = {}, set(), [], []
    f = 0
    while f < n_total:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (W, H))
        r = model.track(frame, persist=True, classes=list(VEHICLES), conf=conf, imgsz=IMGSZ,
                        tracker="bytetrack.yaml", verbose=False)[0]
        flash = False
        if r.boxes.id is not None:
            for tid, box, c in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist()):
                x1, y1, x2, y2 = map(int, box)
                cy = (y1 + y2) // 2
                name = VEHICLES[c]
                # count each tracked vehicle once, when its centre crosses the line
                if tid in prev_y and tid not in counted and (prev_y[tid] - line_y) * (cy - line_y) <= 0 and prev_y[tid] != cy:
                    counted.add(tid); flash = True
                    events.append({"t": round(f / fps, 2), "id": tid, "type": name,
                                   "dir": "down" if cy > prev_y[tid] else "up"})
                prev_y[tid] = cy
                col = (94, 197, 34) if tid in counted else BOX_COLORS[name]
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"{name} {tid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.line(frame, (0, line_y), (W, line_y), (94, 197, 34) if flash else (238, 211, 34), 3)
        cv2.rectangle(frame, (8, 8), (190, 50), (32, 17, 11), -1)
        cv2.putText(frame, f"COUNT {len(events)}", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)
        timeline.append([round(f / fps, 2), len(events)])
        f += 1
        on_progress(f / n_total)
    cap.release(); out.release()

    # H.264 so the browser can play it; small file because it is embedded in the page
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", final], check=True)
    video_b64 = base64.b64encode(Path(final).read_bytes()).decode()

    duration = f / fps
    counts = {n: sum(e["type"] == n for e in events) for n in VEHICLES.values()}
    step = max(1, len(timeline) // 150)  # keep the chart light
    return {
        "total": len(events), "counts": counts,
        "flow": round(len(events) / max(duration / 60, 1e-6)),
        "up": sum(e["dir"] == "up" for e in events), "down": sum(e["dir"] == "down" for e in events),
        "events": events, "timeline": timeline[::step] + [timeline[-1]] if timeline else [],
        "duration": duration, "frames": f, "proc_s": time.time() - t0,
        "line": line_ratio, "conf": conf,
        "video": "data:video/mp4;base64," + video_b64,
    }


def line_preview(video_path, line_ratio):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read(); cap.release()
    if not ok:
        return None
    y = int(frame.shape[0] * line_ratio)
    cv2.line(frame, (0, y), (frame.shape[1], y), (238, 211, 34), max(3, frame.shape[0] // 150))
    return frame[:, :, ::-1]


# ---------------- Sidebar: controls ----------------
with st.sidebar:
    st.markdown("## Traffic Counter")
    st.markdown("<div class='side-sub'>YOLO11 + ByteTrack</div>", unsafe_allow_html=True)

    st.markdown("<div class='side-label'>Video</div>", unsafe_allow_html=True)
    source = st.radio("Source", ["Example", "Upload"], horizontal=True, label_visibility="collapsed")
    video_path, source_name = None, None
    if source == "Example":
        video_path, source_name = EXAMPLE, "Example highway clip"
    else:
        up = st.file_uploader("Traffic video", type=["mp4", "mov", "avi", "mkv"], label_visibility="collapsed")
        if up is not None:
            video_path = os.path.join(tempfile.mkdtemp(), up.name)
            Path(video_path).write_bytes(up.getbuffer())
            source_name = up.name
        st.caption("Fixed camera, top-down view. First 10 seconds are analysed.")

    st.markdown("<div class='side-label'>Counting line</div>", unsafe_allow_html=True)
    line_ratio = st.slider("Line position", 0.1, 0.9, 0.6, 0.05, label_visibility="collapsed")
    if video_path:
        img = line_preview(video_path, line_ratio)
        if img is not None:
            st.image(img, width="stretch")

    st.markdown("<div class='side-label'>Detection</div>", unsafe_allow_html=True)
    conf = st.slider("Confidence threshold", 0.1, 0.8, 0.25, 0.05)

    run = st.button("Run analysis", type="primary", width="stretch", disabled=video_path is None)
    if "data" in st.session_state and st.button("Clear results", width="stretch"):
        del st.session_state["data"]
        st.rerun()

# ---------------- Run ----------------
if run and video_path:
    bar = st.progress(0.0, text="Analysing video...")
    data = analyse(video_path, line_ratio, conf, lambda p: bar.progress(p, text=f"Analysing video... {p:.0%}"))
    data["source"] = source_name
    bar.empty()
    st.session_state["data"] = data

# ---------------- Main: React dashboard ----------------
payload = json.dumps(st.session_state.get("data")).replace("</", "<\\/")
page = DASHBOARD.read_text(encoding="utf-8").replace("__DATA__", payload)
components.html(page, height=1180, scrolling=True)
