# AtriumQ Library — 3D Occupancy Forecaster & Hybrid Quantum LSTM Backend

Full-stack application connecting your **PennyLane + PyTorch Hybrid Quantum LSTM (`QLSTM`)** model to an interactive **3D Terraced University Library** with real-time multi-horizon occupancy forecasting (`t+1` to `t+6`) and persistent **SQLite Seat Booking**.

## Project Structure
- `app.py` — FastAPI server running your 4-qubit PennyLane VQC + QLSTM model, Classical LSTM-8, ARIMA(3,0,1), and SQLite bookings API (`/api/predict`, `/api/bookings`).
- `static/index.html` — Mobile-responsive Three.js 3D Library frontend (54 interactive bookable seats across 2 levels) connected directly to `app.py`.
- `requirements.txt` — Python dependencies (`fastapi`, `uvicorn`, `torch`, `pennylane`, `statsmodels`, `numpy`, `pandas`).

## Quick Start on Localhost

1. **Unzip the archive and open a terminal inside the folder:**
   ```bash
   cd atriumq_library_app
   ```

2. **(Optional) Add your Colab trained weights:**
   If you downloaded `qlstm.pt` from your Colab notebook, place `qlstm.pt` inside `atriumq_library_app/` next to `app.py`. If `qlstm.pt` is not present, `app.py` automatically runs a 4-epoch warm-start calibration on startup so predictions work immediately.

3. **Install dependencies and launch the server:**
   ```bash
   pip install -r requirements.txt
   uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```

4. **Open in your browser:**
   - **3D App & Seat Booking:** `http://127.0.0.1:8000`
   - **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`
