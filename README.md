# AtriumQ — Hybrid Quantum LSTM Library Occupancy Forecaster

A full-stack research application that connects a **PennyLane + PyTorch Hybrid Quantum LSTM (QLSTM)** model to an interactive **3D university library** with real-time multi-horizon occupancy forecasting and persistent seat booking.

---

## Overview

AtriumQ predicts library seat occupancy up to 6 hours ahead using three stacked models:

| Model | Architecture | Description |
|-------|-------------|-------------|
| **QLSTM** | 4-qubit PennyLane VQC inside a PyTorch LSTM cell | Primary quantum-classical hybrid forecaster |
| **ClassicalLSTM-8** | Standard PyTorch LSTM (hidden=8) | Baseline comparison model |
| **ARIMA(3,0,1)** | Statsmodels time-series | Statistical benchmark |

The frontend renders a **Three.js 3D terraced library** with 54 bookable seats across 2 levels. Each seat shows live occupancy predictions before a student confirms a booking.

---

## Repository Structure

```
Qml_library/
├── atriumq-app/                        # Branch: full FastAPI + 3D frontend app
│   ├── app.py                          # FastAPI server — QLSTM, LSTM-8, ARIMA, SQLite bookings API
│   ├── static/
│   │   └── index.html                  # Three.js 3D library frontend
│   └── requirements.txt                # Python dependencies
│
└── main/                               # Branch: Colab training notebook
    └── QLSTM_Library_Occupancy_Colab.ipynb   # Model training, evaluation, weight export
```

---

## Branches

| Branch | Contents |
|--------|----------|
| `main` | PennyLane/PyTorch Colab training notebook |
| `atriumq-app` | FastAPI backend + Three.js 3D frontend application |

---

## Quantum Circuit Design

The VQC (Variational Quantum Circuit) inside each QLSTM gate uses:

- **Encoding:** Hadamard → `RY(x)` → `RZ(x²)` per qubit
- **Variational layers:** CNOT ring entanglement → trainable `RY`, `RZ` rotations
- **Measurement:** `⟨Z⟩` expectation value on all 4 qubits
- **Qubits:** 4 | **VQC layers:** 2 | **Gate count:** 4 VQCs (forget, input, candidate, output)

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | 3D library frontend |
| `GET` | `/api/health` | Model status and metadata |
| `POST` | `/api/predict` | Multi-horizon occupancy forecast |
| `GET` | `/api/bookings` | List all seat bookings |
| `POST` | `/api/bookings` | Create a seat booking |
| `DELETE` | `/api/bookings/{id}` | Cancel a booking |

### Predict Request Body
```json
{
  "hour": 14,
  "dow": 1,
  "exam": 0,
  "holiday": 0,
  "pre_exam": 0
}
```

---

## Quick Start

### 1. Clone and switch to the app branch
```bash
git clone https://github.com/angelbuncy/Qml_library.git
cd Qml_library
git checkout atriumq-app
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Add trained weights
Place `qlstm.pt` (exported from the Colab notebook) in the root alongside `app.py`.  
Without it, the server automatically runs a 4-epoch warm-start calibration on boot.

### 4. Run the server
```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

### 5. Open in browser
- **3D App:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## Dependencies

```
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
torch>=2.2.0
pennylane>=0.38.0
numpy>=1.26.0
pandas>=2.2.0
statsmodels>=0.14.0
pydantic>=2.7.0
```

---

## Notes

- `bookings.db` (SQLite) is excluded from version control — it is created automatically on first run.
- `qlstm.pt` trained weights are excluded due to binary size — export from the Colab notebook and place locally.
- The `venv/` directory should never be committed.
