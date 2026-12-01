"""
Phase 1 探針 #1 三臂串行 launcher v2 (三臂優化版)
- 預計算 augmented cache 已就緒
- 依序跑 A → B → C
- 每臂 1 epoch (8 variants × 15,127 = 121,016 樣本 ≈ 8 epoch 原資料)
- 預估總耗時：~7-9 小時 (3 臂 × ~2.5-3 hr)
- 確定性：seed=42
- 即時 flush log
- 三臂優化：使用 subprocess 隔離每臂（記憶體釋放）、OMP_NUM_THREADS 避免 CPU oversubscription
"""
import os
import subprocess
import sys
import time
from pathlib import Path

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = Path(os.environ.get("SEATRASH_RUNS", str(REPO_ROOT / "runs")))

DATA_ROOT = REPO_ROOT
# 統一 LOG_DIR 與 train_probe1_arm_v2.py 一致（修正 2026-08-21 LOG_DIR typo 誤導）
LOG_DIR = RUNS_ROOT / "probe1_logs_v2"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LAUNCHER_LOG = LOG_DIR / "launcher.log"

# 三臂優化：環境變數避免 CPU oversubscription
# 24 cores / 4 workers per process (train+val) = 6 cores each, plus main orchestrator
ENV = {
    'PYTHONIOENCODING': 'utf-8',
    'OMP_NUM_THREADS': '4',  # 限制 OpenMP 執行緒（PyTorch + NumPy）
    'MKL_NUM_THREADS': '4',
    'TOKENIZERS_PARALLELISM': 'false',  # 避免 HF tokenizer fork 警告
}


def log(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LAUNCHER_LOG, 'a', encoding='utf-8') as f:
        f.write(line + "\n")


def main():
    log("=" * 60)
    log("Phase 1 探針 #1 v2 三臂串行 launcher 啟動 (pre-computed cache)")
    log("=" * 60)
    log("設定: imgsz=960, batch=10, epochs=1 (但 8x 樣本)")
    log("pre-computed cache: 8 variants/張 × 15,127 = 121,016 樣本")
    log("跳過 photometric/hflip in train (pre-computed)")
    log("保留 IoUCrop + ZoomOut (on-the-fly)")

    arms = ['A', 'B', 'C']
    results = {}
    total_t0 = time.time()
    for arm_idx, arm in enumerate(arms):
        log(f"\n>>> 啟動臂 {arm} (epochs=1, pre-computed cache) <<<")
        log(f"  log: {LOG_DIR}/arm_{arm}.log")
        t0 = time.time()
        cmd = [sys.executable, '-u',
               str(REPO_ROOT / 'research' / 'scripts' / 'train_probe1_arm_v2.py'),
               '--arm', arm, '--epochs', '1', '--batch-size', '10', '--imgsz', '960',
               '--output-dir', str(RUNS_ROOT / 'probe1_v2')]
        log_path = LOG_DIR / f"arm_{arm}.log"
        with open(log_path, 'a', encoding='utf-8', buffering=1) as logf:
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                 cwd=str(DATA_ROOT), env={**__import__('os').environ, **ENV})
        elapsed = time.time() - t0
        if proc.returncode == 0:
            log(f"  ✓ 臂 {arm} 完成: {elapsed/60:.1f} min")
            results[arm] = ('success', elapsed)
        else:
            log(f"  ✗ 臂 {arm} 失敗: returncode={proc.returncode}")
            results[arm] = ('failed', elapsed)
        log(f"  累計耗時: {(time.time()-total_t0)/60:.1f} min")
        # 三臂優化：每臂完成後建議釋放 VRAM（subprocess 已退出，理論上自動釋放）
        if arm_idx < len(arms) - 1:
            log(f"  → GPU VRAM 應已釋放，準備下一臂")

    total_elapsed = time.time() - total_t0
    log(f"\n=== 全部完成 ===")
    log(f"  總耗時: {total_elapsed/60:.1f} min ({total_elapsed/3600:.2f} hr)")
    for arm, (status, t) in results.items():
        log(f"  臂 {arm}: {status}, {t/60:.1f} min")


if __name__ == "__main__":
    main()
