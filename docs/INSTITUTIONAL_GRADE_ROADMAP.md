# Lộ trình nâng cấp lên chuẩn Institutional / Hedge Fund Grade

> Mục tiêu: đưa `mt5-ai-xauusd-trader-beta` từ **prosumer** lên **institutional-grade**.
> Tài liệu này là lộ trình, không phải cam kết lợi nhuận. Mọi tiêu chí là **điều kiện kiểm thử**.

---

## 0. Định nghĩa "Institutional-grade"

Một hệ thống được coi là institutional-grade khi đạt **đồng thời** 5 trụ cột:

1. **Evidence** — có bằng chứng hiệu quả sau chi phí, đã kiểm toán, trên dữ liệu out-of-sample.
2. **Execution** — thực thi đo lường được (fill, slippage, latency), hạ tầng chịu lỗi.
3. **Risk** — quản trị rủi ro độc lập, VaR/stress, giới hạn cấp portfolio.
4. **Compliance** — tuân thủ pháp lý, audit trail, bảo mật, reproducibility.
5. **Ops** — vận hành 24/7, giám sát, disaster recovery đã kiểm thử.

Trạng thái hiện tại: mới đạt ~2/5 trụ cột ở mức cơ bản (Evidence: có backtest; Risk: có risk engine). Còn thiếu Execution đo lường, Compliance, Ops.

---

## Nguyên tắc triển khai

- Không làm tất cả cùng lúc; mỗi giai đoạn phải **đo được** trước khi sang giai đoạn sau.
- Không tối ưu theo Win Rate; ưu tiên **Profit Factor, Max Drawdown, Sharpe, OOS**.
- Mọi thay đổi phải qua CI (ruff + pytest) và có test tương ứng.
- Reproducibility trước, sau đó mới tối ưu.

---

## P0 — Audit & Reproducibility (Tuần 1–2)

**Mục tiêu:** biết chính xác trạng thái, tái lập được kết quả.

- [ ] Khóa môi trường: thống nhất **Python 3.11** (`.python-version`), pin `requirements*.txt`, thêm `constraints.txt`.
- [ ] `python main.py --doctor` PASS trên máy sạch; CI xanh.
- [ ] Chạy `pytest` toàn bộ, ghi lại baseline (pass/fail/skip) vào `docs/status/`.
- [ ] Kiểm thử walk-forward hiện có (`src/trading/backtester.py:run_walk_forward`) trên 10 năm XAUUSD, lưu báo cáo.
- [ ] Bổ sung **slippage + swap + latency** vào backtester (hiện mới có spread + commission).
- [ ] Chống **look-ahead bias**: xác nhận tín hiệu dùng `close` của nến đã đóng, thực thi ở nến kế tiếp.

**Acceptance:** CI xanh, reproduce được 1 con số backtest, có báo cáo baseline.

---

## P1 — Data & Execution (Tuần 3–6)

**Mục tiêu:** dữ liệu và thực thi đạt mức đo lường được.

- [ ] Nâng cấp dữ liệu: lưu tick/M1 lịch sử, kiểm tra chất lượng (gap, spread bất thường, quarantine nến lỗi — đã có `src/research/market_data.py`).
- [ ] Đo execution thực: fill rate, slippage, requote, latency (tích hợp `src/core/monitor.py` metrics đã có).
- [ ] MT5 execution engine: kiểm tra filling mode, stop level, volume step, partial close, duplicate-order guard (`src/trading/mt5_connector.py`, `execution_filter.py`).
- [ ] Reconnect & recovery sau mất mạng (`src/trading/mt5_connector.py`, `resilience.py`).
- [ ] News & session filter: chặn vào lệnh quanh tin mạnh, spread giãn (`src/data/event_intelligence.py`).

**Acceptance:** 0 duplicate order trong 1 tháng paper; đo được slippage/latency thực; reconnect OK.

---

## P2 — Risk & Portfolio (Tuần 7–10)

**Mục tiêu:** quản trị rủi ro cấp tổ chức.

- [ ] Risk sizing theo ATR/volatility/confidence + daily loss limit + max drawdown + consecutive-loss circuit breaker (`risk_engine.py`, `risk_manager.py`, `audited_risk_manager.py`).
- [ ] VaR & stress test cấp portfolio (historical/Monte Carlo), kịch bản sập.
- [ ] Rủi ro độc lập: tách risk check khỏi tín hiệu, fail-closed (`safety_supervisor.py`).
- [ ] Model health: auto-disable model suy giảm (đã có `src/monitoring/model_monitor.py`), tích hợp vào ensemble.
- [ ] Không tự tăng risk khi thua lỗ.

**Acceptance:** Max DD < 10–12% trên paper; circuit breaker hoạt động; risk/lệnh 0.25–0.5%.

---

## P3 — Validation, Compliance & Ops (Tuần 11–20)

**Mục tiêu:** bằng chứng + tuân thủ + vận hành.

- [ ] **Paper/Demo ≥ 6–12 tháng** với kết quả sau chi phí; lưu minh bạch.
- [ ] Walk-forward + out-of-sample riêng biệt, báo cáo Sharpe/Sortino/profit factor.
- [ ] Model validation độc lập + reproducibility (seed, version, data snapshot).
- [ ] Bảo mật & audit: quét CVE (`pip-audit`), rà secret, audit trail chuẩn (`audit_log.py`).
- [ ] HA/DR: failover, backup/restore đã kiểm thử (`docs/DISASTER_RECOVERY.md`).
- [ ] Giám sát 24/7 + alerting (Prometheus/Grafana/Telegram) + runbook.
- [ ] (Nếu float thật) xem xét pháp lý: đăng ký, tuân thủ broker/jurisdiction.

**Acceptance (Definition of Done):**
| Chỉ số | Mục tiêu |
|---|---|
| Profit Factor | > 1.3 |
| Max Drawdown | < 10–12% |
| Sharpe | > 1.5 |
| Out-of-sample | Sinh lời sau chi phí |
| Walk-forward | Ổn định nhiều cửa sổ |
| Duplicate orders | 0 |
| Risk/lệnh | 0.25–0.5% |

---

## Rủi ro & lưu ý

- **Không có bằng chứng = chưa institutional**, dù code đẹp đến đâu.
- Dữ liệu MT5 retail và execution retail là giới hạn cứng; muốn hơn cần prime broker/DMA.
- Tuân thủ pháp lý là bắt buộc nếu chênh lệch/lãi thật; không phải tùy chọn.

---

## Ưu tiên thực thi ngay (P0)

1. Pin Python 3.11 + constraints, CI xanh.
2. Thêm slippage/swap/latency vào backtester.
3. Báo cáo walk-forward 10 năm + baseline metrics.