# wind-tunnel-lab

用 RTX 3070 算 2D 流場的可行性研究（格子波茲曼法）。展示與學習用，**不能當工程設計依據**。

- 結論與數字：[docs/report.md](docs/report.md)
- 事先訂的標準：[docs/criteria.md](docs/criteria.md)
- 核心：`src/wtl/gpu.py`（GPU）、`src/wtl/cpu.py`（CPU 對照）

安裝：`python -m venv .venv`，再 `.venv\Scripts\python -m pip install -r requirements.txt`
