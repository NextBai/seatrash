"""
3 臂訓練完成後自動啟動 SAM2 mask 抽取的 watcher
- 監控 launcher.log 直到出現 "=== 全部完成 ==="
- 自動啟動 sam2_mask_extractor.py
- 即時 flush log 記錄狀態
"""
import os
import subprocess
import sys
import time
from pathlib import Path

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = Path(os.environ.get("SEATRASH_RUNS", str(REPO_ROOT / "runs")))

ROOT = REPO_ROOT
LOG_DIR = RUNS_ROOT / "probe1_logs"
WATCHER_LOG = LOG_DIR / "sam2_watcher.log"

def log(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(WATCHER_LOG, 'a', encoding='utf-8') as f:
        f.write(line + "\n")

def is_training_done():
    """檢查 launcher.log 是否出現完成訊號"""
    log_path = LOG_DIR / "launcher.log"
    if not log_path.exists():
        return False, "launcher.log 不存在"
    text = log_path.read_text(encoding='utf-8', errors='replace')
    if "=== 全部完成 ===" in text:
        return True, "launcher.log 已記錄 === 全部完成 ==="
    # 額外檢查：arm_C 進度
    arm_c_log = LOG_DIR / "arm_C.log"
    if arm_c_log.exists():
        c_text = arm_c_log.read_text(encoding='utf-8', errors='replace')
        if "val macro mAP@0.5" in c_text and "=== 全部完成 ===" not in text:
            # arm_C 已完成最後 val，但 launcher 還沒記錄
            return True, "arm_C 已完成 val mAP@0.5"
    return False, f"目前 launcher.log 行數: {len(text.splitlines())}"

def wait_for_gpu_free(threshold_mb=25000, timeout=300):
    """等待 GPU VRAM 使用量低於閾值（訓練已釋放 VRAM）"""
    import subprocess
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            out = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                timeout=5
            ).decode().strip()
            used_mb = int(out)
            log(f"  GPU VRAM used: {used_mb} MB (閾值 {threshold_mb} MB)")
            if used_mb < threshold_mb:
                log(f"  [OK] GPU 已釋放，VRAM {used_mb} MB")
                return True
        except Exception as e:
            log(f"  [WARN] nvidia-smi 失敗: {e}")
        time.sleep(30)
    log(f"  [TIMEOUT] 等 GPU 釋放 VRAM 超過 {timeout}s")
    return False

def launch_sam2():
    """啟動 SAM2 mask 抽取"""
    log("\n>>> 啟動 SAM2 mask 抽取 (探針 #15) <<<")
    log("=" * 60)
    cmd = [sys.executable, '-u', str(ROOT / 'research' / 'scripts' / 'sam2_mask_extractor.py')]
    log_path = LOG_DIR / "sam2_mask.log"
    log(f"  cmd: {' '.join(cmd)}")
    log(f"  log: {log_path}")
    t0 = time.time()
    with open(log_path, 'a', encoding='utf-8', buffering=1) as logf:
        proc = subprocess.Popen(
            cmd, stdout=logf, stderr=subprocess.STDOUT,
            cwd=str(ROOT), env={**__import__('os').environ, 'PYTHONIOENCODING': 'utf-8'}
        )
        proc.wait()
    elapsed = time.time() - t0
    if proc.returncode == 0:
        log(f"  ✓ SAM2 完成: {elapsed/60:.1f} min")
    else:
        log(f"  ✗ SAM2 失敗: returncode={proc.returncode}")
    log(f"  總耗時: {elapsed/60:.1f} min")
    return proc.returncode == 0

def main():
    log("=" * 60)
    log("SAM2 watcher 啟動")
    log("監控 launcher.log 直到 3 臂完成")
    log("=" * 60)

    poll_interval = 60  # 1 min
    waited_min = 0
    while True:
        done, status = is_training_done()
        log(f"[{waited_min:5.0f} min] 訓練完成? {done} - {status}")
        if done:
            break
        time.sleep(poll_interval)
        waited_min += poll_interval / 60

    log(f"\n3 臂訓練已確認完成，等待 GPU 釋放 VRAM...")
    if not wait_for_gpu_free():
        log("[FATAL] GPU VRAM 遲未釋放，請手動確認")
        sys.exit(1)

    # 額外保險：再等 30s 讓 CUDA context 完整釋放
    log("\n額外等待 30s 確保 CUDA context 釋放...")
    time.sleep(30)

    success = launch_sam2()
    if success:
        log("\n=== SAM2 watcher 全部完成 ===")
    else:
        log("\n=== SAM2 watcher 部分失敗，請查 sam2_mask.log ===")

if __name__ == "__main__":
    main()
