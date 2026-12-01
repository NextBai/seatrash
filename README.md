# SeaTrash — 海廢影像偵測（MDImageNet 34 類）

[![CI](https://github.com/NextBai/seatrash-marine-debris/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/seatrash-marine-debris/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/seatrash-marine-debris)
[![Results board](https://img.shields.io/badge/HF%20Space-results__board-orange)](https://huggingface.co/spaces/LawrenceBai/seatrash-results)

**2026 海廢影像辨識國際 AI 競賽**參賽實作的公開技術紀錄。
方法：**三個異構偵測器 + 加權盒子融合（WBF）**，不靠單一更大的模型。

> **零安裝速覽**：成績鏈、逐類實測、融合協定與證偽清單都整理成中英可切換的純靜態結果板，
> 託管在 Hugging Face 的免費 **Static** Space（Gradio／Docker Space 的免費 CPU 額度需要 PRO，
> 故選零依賴的靜態方案）：<https://huggingface.co/spaces/LawrenceBai/seatrash-results>。
> 三支 LIVE 權重（1.94 GB）在 <https://huggingface.co/LawrenceBai/seatrash-marine-debris>。
> GitHub 帳號是 `NextBai`、Hugging Face 帳號是 `LawrenceBai`，同一人的兩套身分。

> English: [README.en.md](README.en.md) · 授權與歸屬：[docs/LICENSE_AND_ATTRIBUTION.md](docs/LICENSE_AND_ATTRIBUTION.md)
> 定位：**賽後公開的技術紀錄**（初步階段截止 2026-09-01）。本倉不主張名次，
> 只主張「每個數字都能對應到一個檔案或腳本」。

---

## 成績

驗證集 1,512 圖、34 類 macro mAP@0.5（官方確認的口徑）：

| 配置 | mAP@0.5 |
|------|---------|
| D-FINE-X 單模 | 0.7219 |
| ECDet-X 單模 | 0.7091 |
| RF-DETR-L 單模（ep 21 EMA） | 0.6829 |
| **3 源 WBF 2:2:1（定檔）** | **0.7659** |
| 同一權重的閘門重跑 | 0.7624 |
| 競賽測試集提交 | **0.7416315** |

3 源勝過 2 源不是目測結論：1,000 次 bootstrap 得 Δ = +0.0068，
95% CI [+0.0019, +0.0122]，P(Δ>0) = 0.9950。
提交檔 SHA256 `ff8587d7…ffe58` 寫死在程式碼裡，腳本會**拒絕覆寫**它。

完整數字、統計檢定與兩組易混數字的溯源見 [docs/results.md](docs/results.md)。

## 30 秒理解方法

```
一張圖 → 960×960 letterbox
        ├─ D-FINE-X   （HGNetv2，CNN 家族）
        ├─ ECDet-X    （EC-ViT，邊緣計算家族）
        └─ RF-DETR-L  （DINOv2，ViT-DETR 家族）
                ↓  三者座標一律正規化到 [0, 1]
        WBF  weights [2, 2, 1] · iou 0.85 · conf avg · top-100/圖
                ↓
        34 類 macro mAP@0.5
```

三個來源在同一份資料上訓練，但 backbone 家族不同，錯誤分布不重疊——
這才是融合有增益的原因。RF-DETR-L 較弱，所以降權為 1。

**最重要的一次修復不是調參**：WBF 早期收到 pixel 座標，被 clamp 成零面積框而全數跳過，
看起來像「融合沒有效果」。同理，評估器少設一個 `params.imgIds` 會讓子集 mAP 掉到 0.03。
[docs/negative-results.md](docs/negative-results.md) §6 收了這類「尺不準」的案例。

## 被數據否決的方向

| 方向 | 實測結果 | 判定 |
|------|----------|------|
| SAHI 切片推論 | 全量 best 0.5723 vs 基線 0.7215；分層對 small AP +0.22 但被中大型抵銷 | 關閉 |
| TTA／水平翻轉 | 4 源 0.7590、6 源 0.7641，皆未過門檻 | 關閉 |
| 蒸餾進 RF-DETR | 續訓後 harness 0.6475（閘門 0.6929） | 暫停 |
| 偽標籤微調 | 3 輪重試最高 39 框／11 類（目標 2,000 框／25 類） | 取消 |
| 預測端事後過濾 | 刪 19% 預測，ΔmAP −0.0026，兩類 AP 完全不動 | 無效 |
| 解析度 1,120 | 與 960 同分 | 無增益 |

SAHI 為什麼在此賽必然失敗，答案在資料本身：MDImageNet 的實例面積分布是
small **0.3%** / medium 12.6% / large 87.1%。

## 快速開始

```bash
# 1) 環境（Python 3.12，本倉在 3.12.10 驗證匯入）
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock

# 2) 上游框架（不隨倉附上，錨定 commit）
mkdir -p external
git clone https://github.com/Peterande/D-FINE external/D-FINE
git -C external/D-FINE checkout 267a6da6d04c8ad52e54120692896515b9e55981
git clone https://github.com/Intellindust-AI-Lab/EdgeCrafter external/EdgeCrafter
git -C external/EdgeCrafter checkout 5085388d212e904af063e82124bd62cf6ba2f809

# 3) 資產指引與目錄（影像／標註需自行向來源取得，見 data/MANIFEST.json）
python scripts/fetch_data.py --guide
python scripts/fetch_data.py --mkdirs

# 4) 三個 LIVE 權重放進 models/（連結與 SHA256 見 models/README.md）

# 5) 先證明評估器可用，再跑推論
python eval_map50.py --self-test
python ensemble/scripts/optimized_inference.py --mode val
```

無 GPU 也能跑的檢查：

```bash
python -m pytest                              # 文件↔程式碼一致性測試
python tools/zh_variant_scan.py               # 繁體一致性閘門
python tools/repo_hygiene.py                  # 絕對路徑、行尾、編譯檢查、代理檔
```

## 這個倉有什麼、沒有什麼

| 隨倉附上 | 刻意不附（原因） |
|----------|------------------|
| 融合／推論／評估程式碼 | 影像與標註（體積約 11 GB、需各自同意） |
| 34 類設定、類別對映、**權威切分 id** | 訓練權重（1.94 GB，改放 Hugging Face） |
| `data/MANIFEST.json`（數量／SHA256／授權／驗證狀態） | 預測快取、log、tensorboard（執行期產物） |
| 探針腳本與 PHASE0/3/4 記錄 | 競賽原文、設計規格書（非公開素材） |
| 39 支失敗線腳本快照（`archive/`） | 失敗權重（體積，且刻意避免誤用） |

**評估器自洽性先過四關**（GT 當預測 = 1.0000、座標擾動 0.9422、
類別全打亂 **0.00537**、空預測 0）才允許引用任何分數。
第三關的 0.005 是本專案的關鍵先驗：失分在「認錯類別」而不是「框不準」。
原始輸出隨倉附上：[docs/evidence/E4_self_consistency.json](docs/evidence/E4_self_consistency.json)。

## 文件

| 想做的事 | 看這裡 |
|----------|--------|
| 核對分數與統計檢定 | [docs/results.md](docs/results.md) |
| 讀懂管線與契約常量 | [docs/architecture.md](docs/architecture.md) |
| 完整重現環境與指令 | [docs/reproduction.md](docs/reproduction.md) |
| 資料來源、類別分布、尾部處理 | [docs/dataset-sources.md](docs/dataset-sources.md) |
| 什麼別再試（負面結果） | [docs/negative-results.md](docs/negative-results.md) |
| 提交規格與定檔參數 | [docs/INFER.md](docs/INFER.md) |
| 實驗取捨的過程記錄 | [docs/ENSEMBLE.md](docs/ENSEMBLE.md) |
| 來源／版本／SHA256 速查 | [docs/SOURCES.md](docs/SOURCES.md) |
| 目錄與分層邏輯 | [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) |
| 權重下載 | [models/README.md](models/README.md) |

## 環境

| 項目 | 值 |
|------|-----|
| Python | 3.12 |
| PyTorch | 2.11.0+cu128（CUDA 12.8） |
| GPU | 單張 RTX 5090 32 GB，BF16 AMP |
| 吞吐 | 測試集 2,092 圖 @ 7.28 img/s（batch 8） |
| 依賴 | `requirements.lock`（研究支線的額外套件見 reproduction §1） |

## 授權與歸屬

- 本倉程式碼：**Apache-2.0**（[LICENSE](LICENSE)）。
- 上游：D-FINE、EdgeCrafter 均為 Apache-2.0（以留存 clone 的授權原文驗證）。
- 資料：MDImageNet 由**國家海洋研究院（NAMR，海洋委員會）**發布，CC BY 4.0；
  SeaClear 因授權狀態不明而在發布版本中停用。
- 這是**團隊參賽**作品。本倉對應偵測鏈那一部分的工作；
  指導與協作角色以角色稱呼表示，不列個人識別資訊（見 LICENSE_AND_ATTRIBUTION §5）。

## 引用

```bibtex
@misc{seatrash2026,
  title  = {SeaTrash: Multi-source WBF Ensemble for Marine Debris Detection (MDImageNet)},
  year   = {2026},
  url    = {https://github.com/NextBai/seatrash-marine-debris},
  note   = {Val mAP@0.5 0.7659 (3-source WBF); test submission 0.7416315. Data: MDImageNet (NAMR, CC BY 4.0).}
}
```
