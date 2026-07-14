from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import numpy as np
import astropy.units as u
from astropy.timeseries import BoxLeastSquares
from sklearn.preprocessing import StandardScaler
from scipy.signal import savgol_filter
from scipy.stats import binned_statistic, median_abs_deviation, skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import lightkurve as lk
import joblib




class CNNPipelineISRO():

    def __init__(self, flux, time):          # FIX: takes raw arrays, not DataFrame
        self.flux           = flux
        self.time           = time
        self.lc_flst        = []
        self.phase_sorted   = []
        self.flux_sorted    = []
        self.statistic_values = []
        self.extra_nfo      = []

    def data_cleaner(self):
        pass                                 # NaN handling done inside noise_remover

    def noise_remover(self, window_length):
        if window_length % 2 == 0:
            window_length += 1
        self.lc_flst = []

        # single star case — wrap in list so loop works same way
        flux_rows = [self.flux] if self.flux.ndim == 1 else self.flux

        for original_flux in flux_rows:
            original_flux    = np.array(original_flux, dtype=float)
            valid_mask       = ~np.isnan(original_flux)
            valid_flux       = original_flux[valid_mask]

            if len(valid_flux) < 5:
                self.lc_flst.append(np.full_like(original_flux, np.nan))
                continue

            mean = np.mean(valid_flux)
            std  = np.std(valid_flux)
            norm = (valid_flux - mean) / std if std != 0 else valid_flux - mean

            wl = min(window_length, len(norm))
            if wl % 2 == 0: wl = max(3, wl - 1)
            if wl < 3:       wl = 3

            if len(norm) >= wl:
                trend     = savgol_filter(norm, wl, 3)
                processed = norm - trend
            else:
                processed = norm

            out          = np.full_like(original_flux, np.nan)
            out[valid_mask] = processed
            self.lc_flst.append(out)

    def bls_und_phase(self, period=[1.0, 15, 5000], duration=[0.05, 0.3, 10]):
        self.phase_sorted = []
        self.flux_sorted  = []
        self.extra_nfo    = []
        periods   = np.linspace(*period)
        durations = np.linspace(*duration)

        for k, flux_full in enumerate(self.lc_flst):
            valid_mask = ~np.isnan(flux_full)
            flux = flux_full[valid_mask]
            time = self.time[valid_mask]

            if len(flux) < 10:
                self.extra_nfo.append(np.zeros(20))
                self.phase_sorted.append(np.zeros_like(self.time.value))
                self.flux_sorted.append(np.zeros_like(self.time.value))
                continue

            try:
                bls    = BoxLeastSquares(time, flux)
                result = bls.power(periods * u.day, durations * u.day)
                idx    = np.argmax(result.power)

                def val(x): return x.value if hasattr(x, 'value') else float(x)

                best_period   = val(result.period[idx])
                best_duration = val(result.duration[idx])
                best_power    = val(result.power[idx])
                best_transit  = val(result.transit_time[idx])

                stats       = bls.compute_stats(best_period*u.day, best_duration*u.day, best_transit*u.day)
                depth       = val(stats["depth"][0])
                depth_error = val(stats.get("depth_err_upper", stats.get("depth_err", [np.finfo(float).eps]))[0])
                snr         = depth / depth_error if depth_error > 0 else 0
                duty        = best_duration / best_period if best_period > 0 else 0

                features = [
                    best_period, best_duration, best_power, best_transit,
                    depth, depth_error, snr, duty,
                    np.mean(flux), np.median(flux), np.std(flux),
                    np.sqrt(np.mean(flux**2)), median_abs_deviation(flux),
                    np.min(flux), np.max(flux), np.ptp(flux),
                    skew(flux), kurtosis(flux),
                    np.percentile(flux, 5), np.percentile(flux, 95)
                ]
                self.extra_nfo.append(features)

                phase_full = (self.time.value % best_period) / best_period if best_period > 0 else np.zeros_like(self.time.value)
                order      = np.argsort(phase_full)
                self.phase_sorted.append(phase_full[order])
                self.flux_sorted.append(flux_full[order])

            except Exception as e:
                print(f"BLS failed curve {k+1}: {e}")
                self.extra_nfo.append(np.zeros(20))
                self.phase_sorted.append(np.zeros_like(self.time.value))
                self.flux_sorted.append(np.zeros_like(self.time.value))

    def bind(self):
        self.statistic_values = []
        self.bin_centers      = []
        self.bin_edges        = []
        self.binnumber        = []

        for phase, flux in zip(self.phase_sorted, self.flux_sorted):
            valid = ~np.isnan(flux)
            if not valid.any():
                self.statistic_values.append(np.zeros(101))
                self.bin_centers.append(np.zeros(101))
                self.bin_edges.append(np.zeros(102))
                self.binnumber.append(np.zeros(len(flux), dtype=int))
                continue
            sv, be, bn = binned_statistic(phase[valid], flux[valid], statistic='median', bins=101)
            self.statistic_values.append(sv)
            self.bin_centers.append((be[:-1] + be[1:]) / 2)
            self.bin_edges.append(be)
            self.binnumber.append(bn)

    def data_loader(self, batch_size, shuffle=False):
        X  = np.nan_to_num(np.array(self.statistic_values))
        td = TensorDataset(torch.tensor(X, dtype=torch.float32).unsqueeze(1))
        return DataLoader(td, batch_size=batch_size, shuffle=shuffle)


class RandomForestModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = RandomForestClassifier(n_estimators=300, max_depth=15,
                                              random_state=42, class_weight="balanced")
    def evaluate(self, X_test):
        return self.model.predict(self.scaler.transform(X_test))


class traning_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1    = nn.Conv1d(1,  16, 5, padding=2)
        self.norm     = nn.BatchNorm1d(16)
        self.pool1    = nn.MaxPool1d(2)
        self.conv2    = nn.Conv1d(16, 32, 5, padding=2)
        self.norm1    = nn.BatchNorm1d(32)
        self.pool2    = nn.MaxPool1d(2)
        self.conv3    = nn.Conv1d(32, 64, 5, padding=2)
        self.norm2    = nn.BatchNorm1d(64)
        self.pool3    = nn.MaxPool1d(2)
        self.fc1      = nn.Linear(768, 128)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2      = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3      = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool1(F.relu(self.norm( self.conv1(x))))
        x = self.pool2(F.relu(self.norm1(self.conv2(x))))
        x = self.pool3(F.relu(self.norm2(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout1(F.relu(self.fc1(x)))
        x = self.dropout2(F.relu(self.fc2(x)))
        return self.fc3(x)
    




app = FastAPI(
    title="Exoplanet Detection API",
    version="1.0.0"
)



# Your endpoints below


# ── Response schema ────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    star_name:        str
    planet_detected:  bool
    cnn_probability:  float
    rf_prediction:    int
    best_period_days: float
    best_depth:       float
    snr:              float
    message:          str

# ── Load models once at startup ────────────────────────────────────────────────
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cnn_model = traning_model().to(device)
cnn_model.load_state_dict(
    torch.load(
        os.path.join(BASE_DIR, "my_weights.pth"),
        map_location=device
    )
)
cnn_model.eval()

rf_model       = RandomForestModel()
rf_model.model = joblib.load(
    os.path.join(BASE_DIR, "random_forest_model.pkl")
)
# If you saved the scaler separately:
# rf_model.scaler = joblib.load(os.path.join(BASE_DIR, "rf_scaler.pkl"))


# ── Endpoint ───────────────────────────────────────────────────────────────────
@app.get("/planet/{name}", response_model=PredictionResponse)
def predict_planet(name: str):

    # 1. Download TESS light curve
    try:
        search = lk.search_lightcurve(name, mission="TESS")
        if len(search) == 0:
            raise HTTPException(404, detail=f"No TESS data found for '{name}'")
        lc = search[0].download()
    except Exception as e:
        raise HTTPException(500, detail=f"Download failed: {e}")

    # 2. Raw arrays — pipeline handles everything else
    flux = lc.flux.value
    time = lc.time.value * u.day          # astropy Quantity, pipeline needs this

    # 3. Run pipeline  (NaN removal, normalise, SavGol, BLS, binning — all inside)
    pipeline = CNNPipelineISRO(flux, time)
    pipeline.data_cleaner()
    pipeline.noise_remover(window_length=201)
    pipeline.bls_und_phase()
    pipeline.bind()

    # 4. CNN prediction
    X_cnn   = np.nan_to_num(np.array(pipeline.statistic_values))
    inp     = torch.tensor(X_cnn, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        cnn_prob = float(torch.sigmoid(cnn_model(inp)).cpu().numpy()[0][0])

    # 5. RF prediction
    X_rf    = np.array(pipeline.extra_nfo)
    rf_pred = int(rf_model.evaluate(X_rf)[0])

    # 6. BLS summary (already computed inside pipeline)
    best_period = float(pipeline.extra_nfo[0][0])
    best_depth  = float(pipeline.extra_nfo[0][4])
    snr         = float(pipeline.extra_nfo[0][6])

    planet_detected = (cnn_prob >= 0.5) and (rf_pred == 1)

    return PredictionResponse(
        star_name        = name,
        planet_detected  = planet_detected,
        cnn_probability  = round(cnn_prob, 4),
        rf_prediction    = rf_pred,
        best_period_days = round(best_period, 4),
        best_depth       = round(best_depth, 6),
        snr              = round(snr, 4),
        message          = "Planet likely detected!" if planet_detected else "No planet detected."
    )

# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}


# ════════════════════════════════════════════════════════════════════════════
#  Pipeline + Models  (unchanged from training — do not touch)
# ════════════════════════════════════════════════════════════════════════════════