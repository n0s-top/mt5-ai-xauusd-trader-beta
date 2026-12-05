# 🤖 MT5 AI/ML Trading Bot — XAUUSD (Gold)

[![CI Pipeline](https://github.com/n0s-top/mt5-ai-xauusd-trader-beta/actions/workflows/ci.yml/badge.svg)](https://github.com/n0s-top/mt5-ai-xauusd-trader-beta/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

**An AI/ML algorithmic trading system for MetaTrader 5, focused on XAUUSD.**

> Bot hỗ trợ vào lệnh trong terminal: [Hướng dẫn sử dụng tiếng Việt](docs/HUONG_DAN_SU_DUNG.md).

---

## ⚠️ Đọc trước (Trung thực)

Đây là **hệ thống nghiên cứu & paper/demo**, **chưa** phải bot đã chứng minh lợi nhuận live.
Các con số Sharpe/Profit Factor trong tài liệu là **mục tiêu benchmark**, **không** phải kết quả đã kiểm toán.
Không có gì trong repo này là lời khuyên đầu tư. Giao dịch có rủi ro mất vốn.

---

## 🧩 Tổng quan

Hệ thống hợp nhất **AI/ML ensemble**, **quản trị rủi ro nhiều lớp**, **thực thi MT5 có kiểm soát** và **khung backtest/validation** trong một pipeline duy nhất — mục tiêu là "cái bạn backtest" và "cái bạn trade" dùng chung logic.

- **AI**: PPO, Dreamer, LSTM-Attention, Transformer, **XGBoost/GBM** (opt-in) + dynamic ensemble.
- **Regime**: `regime_detector` (HMM-style) + **Kalman/OU** mean-reversion detector.
- **Cấu trúc thị trường**: **SMC** (Order Block / FVG / BOS).
- **Risk**: 8-layer risk engine, **Kelly** sizing, **volatility breaker**, risk độc lập `SafetySupervisor`.
- **Execution**: MT5 connector (native + MetaAPI), per-symbol filling, volume-step/stops checks, `close_position`.
- **Research**: walk-forward, **purged walk-forward + embargo**, **Monte Carlo**, **fill model**, cost model (spread/slippage/swap/latency).
- **Data**: multi-timeframe provider (M15/M5/M1 thật), tải tick (MT5/Dukascopy), resample M1→M15.

---

## 🚀 Tính năng chính

### 🧠 AI & Ensemble
- **Hybrid ensemble** với trọng số thích nghi theo hiệu năng/confidence/regime (`src/models/ensemble.py`, `dynamic_ensemble.py`).
- **Gradient-boosted specialist** XGBoost/LightGBM/scikit-learn, graceful fallback (`src/models/xgboost_model.py`).
- **Kalman/OU regime** (`src/models/kalman_regime.py`), **SMC** detector (`src/strategies/smc.py`).
- Chuẩn hóa qua `BaseModel` → dễ thêm model mới.

### 🛡️ Rủi ro & An toàn
- **8-layer RiskEngine** (drawdown, daily loss, activity, exposure, symbol, confidence, R:R, model health).
- **Kelly fractional sizing** (`src/trading/kelly.py`), **VolatilityBreaker** (`src/trading/volatility_breaker.py`).
- **SafetySupervisor** fail-closed, đối chiếu vị thế broker.
- **OnlineModelMonitor** auto-disable model suy giảm (`src/monitoring/model_monitor.py`).

### ⚙️ Hạ tầng & Vận hành
- CI GitHub Actions (ruff + pip-audit + pytest), Docker multi-stage.
- Health checks (liveness/readiness), structured logging, Prometheus metrics.
- GPU/CUDA helpers có fallback CPU (`src/utils/device.py`).

---

## 📊 Benchmark (MỤC TIÊU — chưa kiểm chứng)

| Chỉ số | Mục tiêu | Cách kiểm chứng |
| :--- | :--- | :--- |
| Annualized Return | 60%–90% | Walk-forward 10Y (broker data) |
| Sharpe | 2.8–3.5 | Risk-adjusted analysis |
| Max Drawdown | < 12% | Dynamic equity protection |
| Profit Factor | 2.5+ | Gross profit / gross loss |

> Các giá trị trên là **mục tiêu**, không phải kết quả. Cần paper/demo ≥ 3–6 tháng + OOS sau chi phí để xác nhận.

---

## 🛠️ Công nghệ

- **Frameworks**: PyTorch, Stable-Baselines3, Gymnasium.
- **Data**: Pandas, NumPy, TA-Lib, scikit-learn, XGBoost (optional).
- **DevOps**: Docker, GitHub Actions, Ruff.
- **Runtime**: **Python 3.11** (bắt buộc cho deps đã pin). Xem `.python-version`.

---

## 📦 Cấu trúc

```text
mt5-ai-xauusd-trader-beta/
├── src/
│   ├── core/         # Config (Pydantic), schemas, monitor, feature engineering
│   ├── models/       # Ensemble, PPO, Dreamer, LSTM, Transformer, XGBoost, Kalman regime
│   ├── strategies/   # Higher-timeframe, SMC
│   ├── data/         # Multi-timeframe provider, event intelligence
│   ├── trading/      # MT5 connector, risk engine, Kelly, vol breaker, fill model, backtester
│   ├── research/     # Purged walk-forward, Monte Carlo, benchmarks
│   ├── monitoring/   # Online model monitor
│   └── utils/        # Device/GPU, synthetic data
├── scripts/          # Data download, tick export, resample, backtest runners
├── tests/            # Unit & integration suite
├── main.py           # CLI entrypoint
└── requirements-ci.txt
```

---

## 🏁 Quick Start

### 1. Cài đặt (Python 3.11)
```bash
git clone https://github.com/n0s-top/mt5-ai-xauusd-trader-beta.git
cd mt5-ai-xauusd-trader-beta

python3.11 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

python main.py --doctor             # [CRITICAL] kiểm tra môi trường
python main.py --setup              # wizard cấu hình
python main.py --check              # pre-flight (kết nối, DB, models)
```

### 2. Demo không cần config
```bash
make demo-synthetic   # benchmark chiến lược (OHLCV synthetic)
make demo-rl          # đánh giá RL agent (synthetic)
```

### 3. Dữ liệu & Backtest
```bash
# Tải M1 (HistData) rồi resample M15 (nhanh, không cần tick)
python scripts/download_market_data.py --sources histdata --histdata-periods 2024 2025
python scripts/resample_m15.py --input reports/market_data/histdata/history.csv \
    --timeframe 15min --out data/bars/XAUUSD_M15.parquet

# Tick (sát thực) từ broker Exness qua MT5
python scripts/export_mt5_ticks.py --symbol XAUUSDm \
    --start 2026-01-01 --end 2026-02-01 --out data/ticks/XAUUSDm

# Tick miễn phí Dukascopy
python scripts/download_dukascopy_ticks.py --symbol XAUUSD \
    --start 2026-01-01 --end 2026-01-08 --out data/ticks/XAUUSD_dukascopy
```

### 4. Chạy
```bash
python main.py --help
python main.py --mode demo --symbol XAUUSD --algo ensemble
python main.py --mode live --algo ensemble --confirm-live   # cần xác nhận
```

---

## 📚 Tài liệu

| Guide | Mô tả |
| :--- | :--- |
| [Architecture Quick-Start](./docs/ARCHITECTURE_QUICK.md) | Tổng quan kiến trúc & maturity map |
| [Institutional Roadmap](./docs/INSTITUTIONAL_GRADE_ROADMAP.md) | Lộ trình P0–P3 lên chuẩn institutional |
| [Pre-Production Checklist](./docs/PREPROD_CHECKLIST.md) | Checklist triển khai production |
| [Deployment Guide](./DEPLOYMENT_GUIDE.md) | Docker & Cloud deployment |
| [Disaster Recovery](./docs/DISASTER_RECOVERY.md) | Backup/restore & recovery |
| [Contributing](./docs/CONTRIBUTING.md) | Quy trình đóng góp |

---

## 🤝 Đóng góp

1. Bắt đầu ở [Safe Zone](./docs/CONTRIBUTION_MAP.md) (`docs/`, `tests/`, `scripts/`).
2. Chạy `make demo-synthetic` để hiểu telemetry.
3. `make resync` trước khi tạo PR.

Xem [CONTRIBUTING.md](./CONTRIBUTING.md) để biết chi tiết.

---

## ⚖️ License

MIT — xem `LICENSE`.

---

**Disclaimer:** *Giao dịch có rủi ro đáng kể. Phần mềm chỉ dành cho mục đích nghiên cứu/giáo dục. Tác giả không chịu trách nhiệm cho bất kỳ khoản lỗ tài chính nào. Past performance không đảm bảo kết quả tương lai.*