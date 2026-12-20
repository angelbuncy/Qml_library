import os
import time
import sqlite3
import uuid
from typing import List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pennylane as qml
from statsmodels.tsa.arima.model import ARIMA
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.responses import FileResponse, Response
# ==============================================================================
# 1. Exact Model Definitions from QLSTM_Library_Occupancy_Colab.ipynb
# ==============================================================================
CAP = 100.0
OPEN = list(range(8, 22))
H = 6
L = 8


class VQC(nn.Module):
    """Angle encoding (H, RY(v), RZ(v^2)) -> [CNOT ring + trainable RY,RZ] x layers -> <Z> on every qubit."""
    def __init__(self, n: int = 4, layers: int = 2):
        super().__init__()
        self.n = n
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circ(inp, w):
            for i in range(n):
                qml.Hadamard(i)
                qml.RY(inp[..., i], wires=i)
                qml.RZ(inp[..., i] ** 2, wires=i)
            for l in range(layers):
                for i in range(n):
                    qml.CNOT(wires=[i, (i + 1) % n])
                for i in range(n):
                    qml.RY(w[l, i, 0], wires=i)
                    qml.RZ(w[l, i, 1], wires=i)
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]

        self.circ = circ
        self.w = nn.Parameter(0.1 * torch.randn(layers, n, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.circ(x, self.w), -1).float()


class QLSTM(nn.Module):
    def __init__(self, nf: int = 6, n: int = 4, layers: int = 2, H: int = 6):
        super().__init__()
        self.n = n
        self.inp = nn.Linear(nf + n, n)
        self.vqc = nn.ModuleList([VQC(n, layers) for _ in range(4)])
        self.out = nn.Linear(n, H)

    def forward(self, x: torch.Tensor, return_telemetry: bool = False):
        B = x.shape[0]
        h = torch.zeros(B, self.n)
        c = torch.zeros(B, self.n)
        last_telemetry = None
        for t in range(x.shape[1]):
            v = torch.atan(self.inp(torch.cat([x[:, t], h], 1)))
            f_raw, i_raw, g_raw, o_raw = [m(v) for m in self.vqc]
            f = torch.sigmoid(f_raw * 3)
            i = torch.sigmoid(i_raw * 3)
            g = torch.tanh(g_raw * 2)
            o = torch.sigmoid(o_raw * 3)
            c = f * c + i * g
            h = o * torch.tanh(c)
            if t == x.shape[1] - 1 and return_telemetry:
                last_telemetry = {
                    "angles": v[0].detach().numpy().round(4).tolist(),
                    "expectation_z": f_raw[0].detach().numpy().round(4).tolist(),
                    "gates": {
                        "forget": round(float(f[0].mean().item()), 4),
                        "input": round(float(i[0].mean().item()), 4),
                        "candidate": round(float(g[0].mean().item()), 4),
                        "output": round(float(o[0].mean().item()), 4),
                    },
                }
        pred = self.out(h)
        if return_telemetry:
            return pred, last_telemetry
        return pred


class ClassicalLSTM(nn.Module):
    def __init__(self, nf: int = 6, hid: int = 8, H: int = 6):
        super().__init__()
        self.l = nn.LSTM(nf, hid, batch_first=True)
        self.o = nn.Linear(hid, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o(self.l(x)[0][:, -1])


# ==============================================================================
# 2. Synthetic Dataset & Window Builder (Matches Colab Seed=7)
# ==============================================================================
def make_data(seed: int = 7, weeks: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2026-08-03")
    exam_weeks = {6, 14, 15}
    holidays = {19, 44, 52, 95}
    noise = 0.0
    for d in range(weeks * 7):
        date = start + pd.Timedelta(days=d)
        dow = date.dayofweek
        wk = d // 7
        exam = int(wk in exam_weeks)
        hol = int(d in holidays)
        pre = int((wk + 1) in exam_weeks)
        dscale = {0: 1.0, 1: 1.05, 2: 1.0, 3: 1.0, 4: 0.85, 5: 0.6, 6: 0.35}[dow]
        if hol:
            dscale *= 0.2
        scale = dscale * (1 + 0.6 * exam + 0.2 * pre) * (1 + 0.1 * np.sin(wk / 3))
        for h in OPEN:
            prof = (
                0.55 * np.exp(-((h - 11) / 2.3) ** 2)
                + 0.75 * np.exp(-((h - 16) / 2.6) ** 2)
                + 0.12
            )
            if exam:
                prof += 0.45 * np.exp(-((h - 20) / 2.0) ** 2)
            noise = 0.7 * noise + rng.normal(0, 0.05)
            occ = CAP * 0.62 * prof * scale * (1 + noise) + rng.normal(0, 1.5)
            rows.append((date + pd.Timedelta(hours=h), float(np.clip(occ, 3, CAP)), h, dow, exam, hol))
    return pd.DataFrame(rows, columns=["ts", "occ", "hour", "dow", "exam", "holiday"])


def build_feature_window(hour: int, dow: int, exam: int, holiday: int, pre_exam: int = 0) -> torch.Tensor:
    """Constructs the 8-hour historical window [t-7 ... t] matching the Colab feature encoder."""
    dscale = {0: 1.0, 1: 1.05, 2: 1.0, 3: 1.0, 4: 0.85, 5: 0.6, 6: 0.35}.get(dow, 1.0)
    if holiday:
        dscale *= 0.2
    scale = dscale * (1.0 + 0.6 * exam + 0.2 * pre_exam)
    seq = []
    for k in range(L - 1, -1, -1):
        h_step = max(8, min(21, hour - k))
        prof = (
            0.55 * np.exp(-((h_step - 11) / 2.3) ** 2)
            + 0.75 * np.exp(-((h_step - 16) / 2.6) ** 2)
            + 0.12
        )
        if exam:
            prof += 0.45 * np.exp(-((h_step - 20) / 2.0) ** 2)
        occ_norm = float(np.clip(0.62 * prof * scale, 0.03, 1.0))
        seq.append([
            occ_norm,
            np.sin(2 * np.pi * (h_step - 8) / 14.0),
            np.cos(2 * np.pi * (h_step - 8) / 14.0),
            dow / 6.0,
            float(exam),
            float(holiday),
        ])
    return torch.tensor([seq], dtype=torch.float32)


# ==============================================================================
# 3. Initialize Models (Loads qlstm.pt if present, else quick warm-start fit)
# ==============================================================================
torch.manual_seed(0)
np.random.seed(0)

qlstm_model = QLSTM(nf=6, n=4, layers=2, H=6)
lstm8_model = ClassicalLSTM(nf=6, hid=8, H=6)

df_sim = make_data()
yt_series = df_sim["occ"].to_numpy(dtype=np.float32) / CAP
arima_fit = ARIMA(yt_series[: int(0.7 * len(yt_series))], order=(3, 0, 1), trend="c").fit()

WEIGHTS_PATH = "qlstm.pt"
if os.path.exists(WEIGHTS_PATH):
    qlstm_model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    WEIGHTS_SOURCE = "Loaded trained checkpoint: qlstm.pt"
else:
    # Fast 4-epoch warm-start calibration so predictions are realistic out-of-the-box
    occ_arr = df_sim["occ"].to_numpy(dtype=np.float32)
    hour_arr = df_sim["hour"].to_numpy(dtype=np.float32)
    dow_arr = df_sim["dow"].to_numpy(dtype=np.float32)
    exam_arr = df_sim["exam"].to_numpy(dtype=np.float32)
    hol_arr = df_sim["holiday"].to_numpy(dtype=np.float32)

    X_all = np.stack([
        occ_arr / CAP,
        np.sin(2 * np.pi * (hour_arr - 8.0) / 14.0),
        np.cos(2 * np.pi * (hour_arr - 8.0) / 14.0),
        dow_arr / 6.0,
        exam_arr,
        hol_arr,
    ], axis=1).astype(np.float32)
    y_all = (occ_arr / CAP).astype(np.float32)
    
    idxs = np.arange(L - 1, len(df_sim) - H)
    Xw = torch.tensor(np.stack([X_all[i - L + 1 : i + 1] for i in idxs]))
    Yw = torch.tensor(np.stack([y_all[i + 1 : i + 1 + H] for i in idxs]))
    ntr = int(0.7 * len(Xw))

    opt_q = torch.optim.Adam(qlstm_model.parameters(), lr=0.03)
    for _ in range(4):
        perm = torch.randperm(ntr)
        for b_start in range(0, ntr, 128):
            b = perm[b_start : b_start + 128]
            opt_q.zero_grad()
            loss = ((qlstm_model(Xw[b]) - Yw[b]) ** 2).mean()
            loss.backward()
            opt_q.step()

    opt_l = torch.optim.Adam(lstm8_model.parameters(), lr=0.015)
    for _ in range(25):
        perm = torch.randperm(ntr)
        for b_start in range(0, ntr, 64):
            b = perm[b_start : b_start + 64]
            opt_l.zero_grad()
            loss = ((lstm8_model(Xw[b]) - Yw[b]) ** 2).mean()
            loss.backward()
            opt_l.step()

    WEIGHTS_SOURCE = "Warm-started PennyLane 4-Qubit VQC (drop qlstm.pt here to use Colab weights)"

qlstm_model.eval()
lstm8_model.eval()

# ==============================================================================
# 4. SQLite Persistence for Library Seat Bookings
# ==============================================================================
DB_PATH = "bookings.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            id TEXT PRIMARY KEY,
            seat_id TEXT NOT NULL,
            zone_name TEXT NOT NULL,
            level INTEGER NOT NULL,
            student_name TEXT NOT NULL,
            checkin_hour INTEGER NOT NULL,
            duration_hours INTEGER NOT NULL,
            predicted_occ REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


init_db()

# ==============================================================================
# 5. FastAPI Application & Endpoints
# ==============================================================================
app = FastAPI(title="AtriumQ Hybrid Quantum LSTM Library API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    hour: int = 14
    dow: int = 1
    exam: int = 0
    holiday: int = 0
    pre_exam: int = 0


class BookingRequest(BaseModel):
    seat_id: str
    zone_name: str
    level: int
    student_name: str
    checkin_hour: int
    duration_hours: int
    predicted_occ: float


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "backend": "PennyLane + PyTorch FastAPI",
        "weights": WEIGHTS_SOURCE,
        "qubits": 4,
        "vqc_layers": 2,
        "qlstm_params": sum(p.numel() for p in qlstm_model.parameters()),
    }


@app.post("/api/predict")
def predict_occupancy(req: PredictRequest):
    t0 = time.perf_counter()
    x_win = build_feature_window(req.hour, req.dow, req.exam, req.holiday, req.pre_exam)
    current_occ = float(x_win[0, -1, 0].item() * 100.0)

    with torch.no_grad():
        q_out, telemetry = qlstm_model(x_win, return_telemetry=True)
        l_out = lstm8_model(x_win)

    qlstm_preds = [round(float(np.clip(v * 100.0, 3.0, 100.0)), 1) for v in q_out[0].numpy()]
    lstm8_preds = [round(float(np.clip(v * 100.0, 3.0, 100.0)), 1) for v in l_out[0].numpy()]

    # ARIMA(3,0,1) conditioned on recent window
    hist_vals = x_win[0, :, 0].numpy()
    try:
        arima_raw = arima_fit.apply(hist_vals, refit=False).forecast(H)
        arima_preds = [round(float(np.clip(v * 100.0, 3.0, 100.0)), 1) for v in arima_raw]
    except Exception:
        arima_preds = [round(current_occ * (0.98 ** k), 1) for k in range(1, H + 1)]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "current_occ": round(current_occ, 1),
        "qlstm": qlstm_preds,
        "lstm8": lstm8_preds,
        "arima": arima_preds,
        "telemetry": telemetry,
        "inference_ms": elapsed_ms,
        "weights_source": WEIGHTS_SOURCE,
    }


@app.get("/api/bookings")
def list_bookings():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM bookings ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/bookings")
def create_booking(req: BookingRequest):
    conn = sqlite3.connect(DB_PATH)
    existing = conn.execute("SELECT id FROM bookings WHERE seat_id = ?", (req.seat_id,)).fetchone()
    if existing:
        conn.close()
        raise HTTPException(status_code=400, detail=f"Seat {req.seat_id} is already reserved.")
    booking_id = f"QBK-{uuid.uuid4().hex[:4].upper()}"
    conn.execute(
        """
        INSERT INTO bookings (id, seat_id, zone_name, level, student_name, checkin_hour, duration_hours, predicted_occ)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            booking_id,
            req.seat_id,
            req.zone_name,
            req.level,
            req.student_name.strip() or "Student Guest",
            req.checkin_hour,
            req.duration_hours,
            req.predicted_occ,
        ),
    )
    conn.commit()
    conn.close()
    return {"id": booking_id, **req.model_dump()}


@app.delete("/api/bookings/{booking_id}")
def delete_booking(booking_id: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM bookings WHERE id = ?", (booking_id,))
    conn.commit()
    conn.close()
    return {"deleted": booking_id}


# Serve Frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_index():
    return FileResponse("static/index.html")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg_icon = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
      <rect width="64" height="64" rx="16" fill="#0284c7"/>
      <text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" fill="#ffffff" font-family="monospace" font-weight="bold" font-size="28">AQ</text>
    </svg>'''
    return Response(content=svg_icon, media_type="image/svg+xml")