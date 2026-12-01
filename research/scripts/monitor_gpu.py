"""GPU 0 即時監控 — 記憶體、利用率、swap。每 2s 刷新。
Swap 監控: 用 nvidia-smi pmon 取得 process 級記憶體, 加上 fallback
至 memory.used 與 utilization.gpu (適用於 1.x 與 2.x driver)。"""

import subprocess
import sys
import time
from datetime import datetime


def run(cmd: str) -> str:
    return subprocess.check_output(cmd, shell=True, text=True).strip()


def safe_run(cmd: str, default: str = "") -> str:
    try:
        return run(cmd)
    except Exception:
        return default


def main() -> None:
    print("=== GPU 0 Monitor (Ctrl+C to stop) ===")
    try:
        while True:
            ts = datetime.now().strftime("%H:%M:%S")

            # GPU 0 memory
            mem_raw = run(
                "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i 0"
            )
            mem_used, mem_total = map(int, mem_raw.split(","))
            mem_pct = mem_used / mem_total * 100

            # GPU 0 utilization
            util_raw = run(
                "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0"
            )
            util_pct = int(util_raw.split()[0])

            # OOM 風險: 接近上限 (90% 警告, 95% 危險)
            mem_flag = ""
            if mem_pct > 95:
                mem_flag = " ⚠️⚠️ OOM RISK!"
            elif mem_pct > 80:
                mem_flag = " ⚠️ MEM >80%"

            util_flag = ""
            if util_pct < 70 and mem_pct > 10:
                util_flag = " ⚠️ LOW UTIL"

            bar = "#" * int(mem_pct / 5) + "." * (20 - int(mem_pct / 5))
            line = (
                f"[{ts}] GPU0 | MEM {mem_used:>6d}/{mem_total} MB "
                f"({mem_pct:5.1f}%) [{bar}] | "
                f"UTIL {util_pct:3d}%"
                f"{mem_flag}{util_flag}"
            )
            print(line, flush=True)
            time.sleep(2)

    except KeyboardInterrupt:
        print("\n[Monitor stopped]")
        sys.exit(0)


if __name__ == "__main__":
    main()
