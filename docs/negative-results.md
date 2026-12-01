# 失敗線（負面結果記錄）

本專案的定檔配置只有「3 個來源 + 1 組固定 WBF 參數」，看起來很精簡——
那是因為其餘分支都被量化數據否決了。本頁把這些否決留下來的數字寫出來，
理由很實際：只有正面結果的文件等於沒有文件，讀者無從判斷哪些路還值得走。

口徑統一為 `docs/results.md` §1 的 macro mAP@0.5（驗證集 1,512 圖），除非該條目另有註明。
每條都標出記錄位置；標為「僅存腳本」的條目代表本倉沒有找到當時的結論文書，
不把「腳本存在」解讀成「結論已驗證」。

---

## 1. SAHI 切片推論：整條線關閉

| 階段 | 實測 | 判定 |
|------|------|------|
| H3 slice=480 首跑 | mAP **0.306**（對照 0.732） | FAIL |
| J1 根因 | postprocessor `target_sizes` 誤用原圖維度；`box_slice_to_original` 未呼叫 | 鏈路修復 |
| N1 雙路徑召回閘門（20 圖） | 召回 **1.000**（門檻 ≥0.976） | PASS |
| N2 雙路徑全量 | best **0.5723**（門檻 0.732） | FAIL |
| P2 依尺寸分層 T=1024 | **0.7171**（Δ −0.004 vs 基準） | FAIL |
| P2 依尺寸分層 T=2048 | **0.7107**（Δ −0.011） | FAIL |

關鍵機制：切片帶來的碎片高置信 FP，在 `maxDets=100` 的預算下把中／大目標的真正 TP 擠了出去。
P2 的分層確實把 small AP 拉了 **+0.22**，但被 medium／large 的損失完全抵銷。

**這條線最合理的解釋在資料本身**：MDImageNet 的實例面積分布是
small **0.3%** / medium 12.6% / large 87.1%（`configs/dataset_config.json`）。
SAHI 的設計目標是「小物件太多、整圖推論吃不到細節」的場景，
而這裡 99.7% 的實例不是小物件——工具與資料特性不對口，修法再正也追不上基線 0.7215。

腳本：`archive/dead_scripts/sahi/`、`archive/dead_scripts/sahi_pkg/`、
`archive/dead_scripts/wbf_sweeps/p5_sahi_240.py`。
設計與排查過程：[`SAHI_DESIGN.md`](SAHI_DESIGN.md)。

## 2. TTA／水平翻轉：門檻前後皆不過

| 實驗 | 實測 | 門檻 | 判定 |
|------|------|------|------|
| W1 4 源 TTA WBF | **0.7590**（Δ +0.0022 vs 2 源 0.7568） | 0.7598 | 未過，回退 2 源 |
| H2 6 源（含 RF-hflip） | best **0.7641** | 0.7689 | FAIL，TTA 線結案 |
| M4 6 源 TTA WBF | **0.7598**（Δ −0.0061 vs F3 0.7659） | — | REJECT |
| 備援：RF-DETR 1.25× 尺度 TTA | 未實作 | — | 因上游 M2 失敗、G1–G3 已 FAIL，優先度判定為低 |

三次的增益（+0.0022）都小於評估噪聲與 bootstrap 區間下緣（+0.0019），
也就是「看不出來」而非「小幅有效」。另外 `train_rfs.py` 這條探針線曾把
**VerticalFlip 從增強裡移除**，理由是海廢物件上下不對稱——
同一個物理直覺在推論端也沒有換成分數。

腳本：`archive/dead_scripts/eval/h2_rfdetr_l_flip.py`、`archive/dead_scripts/wbf_sweeps/m4_tta.py`、
`archive/dead_scripts/wbf_sweeps/p4_adaptive_tta.py`。

## 3. 融合權重：3 源曾輸給 2 源

| 配置 | mAP@0.5 | Δ vs 2 源 |
|------|---------|-----------|
| 2 源 baseline（D+E，1:1） | **0.7568** | — |
| 3 源（D+E+RF，1:1:1） | 0.7453 | −0.0115 |
| 3 源（D+E+RF，2:2:1） | 0.7517 | −0.0051 |

當時 RF-DETR-L 用的還是 0.6282 那個 checkpoint，弱來源等權加入會把整體拉下來。
換成 epoch 21 EMA（單模 0.6829）並把權重改成 2:2:1 之後，同一組架構才在 H1
bootstrap 中穩定勝過 2 源（Δ +0.0068，95% CI [+0.0019, +0.0122]）。
**教訓：融合前的「來源強度」與「權重」要一起調；只調權重會誤判架構本身沒價值。**

腳本：`archive/dead_scripts/c1_5fold_v2/wbf_3src_sweep.py`、
`archive/dead_scripts/ensemble_eval/h1_bootstrap_3src_vs_2src.py`。

## 4. 蒸餾與偽標籤：兩條「看起來很合理」的線

| 實驗 | 實測 | 判定 |
|------|------|------|
| H4 Phase-A 蒸餾續訓（25 epoch，自 ep21 best_ema） | ep7 暫停：val/mAP_50 **0.674**，較 ep0 **−0.012**；且記錄到 `CONFIG_MISMATCH`（漏 `resume=` → optimizer 與 warmup 重啟） | PAUSED |
| G1 H4 final EMA 進 harness | **0.6475**（閘門 0.6929，Δ −0.0454） | FAIL |
| G3 解析度改 1,120 | **0.6475**（Δ = 0） | FAIL |
| M2 偽標籤 v1（3 輪 conf_scale 1.0/0.8/0.6） | 最高 39 框／11 類（目標 2,000 框／25 類） | PL_FAIL，G4 取消 |

G1 還揭露另一個重要事實：訓練迴圈自己報的 val 分數（0.6697）比獨立 harness（0.6475）
**高估 0.022**。從那時起，所有定檔判定都走獨立 harness，不採信訓練腳本自報數字。
M2 的根因是 F4 管線本身：`conf_type=avg` 使置信度中位數只有 **0.017**，
再疊加每圖 30 框的上限，等於自砍七成候選。

文件：[`../research/docs/PHASE3_DISTILLATION.md`](../research/docs/PHASE3_DISTILLATION.md)。
權重與啟動器：`archive/failed_weights/`（不隨倉附上）、`archive/night_push/scripts/`。

## 5. 預測端事後過濾：刪了框，分數不動

R2「Plan A filter」刪掉 **19%** 的預測框，mAP@0.5 從 0.7634 → 0.7608（**Δ −0.0026**），
且第 19、26 類的 AP 完全沒變——因為 COCO 的 PR 曲線看的是排序，
刪掉尾部低分框不會改變匹配順序。由此導出的結論是：
AF／other 這類混淆問題只能在 **loss 層**解決，事後過濾無效
（設計後續見 `research/docs/PHASE4_AF_OTHERS_DESIGN.md`）。

## 6. 評估鏈路自己的四個 bug（最貴的一組）

這四條不是「模型不夠好」，是「尺不準」，成本遠高於任何調參：

| 編號 | 症狀 | 根因 |
|------|------|------|
| U1 | 子集 mAP 掉到 **0.03** | COCOeval 未設 `params.imgIds` |
| F3 | 融合「沒有增益」 | WBF 收到 pixel 座標，被 clamp 成零面積框而跳過 |
| F1 | D-FINE 預測只有 30 類 | 未從 `checkpoint['ema']['module']` 載入 EMA |
| S2 | 兩份預測差 **100×** | `infer_submit.run_wbf3` 與 Z2 路徑實作不一致；修復後 50 圖 match rate 100%（327/327） |

另外 S1：文件曾出現 **0.7346** 這個數字，任何 `iouThrs` 設定都重現不出來，
比對後確認是 Q2 的代理數字寫錯，正確值 **0.7219**。
這條留下來是想說明：**引用一個無法重現的數字，比引用一個低的數字更糟。**

## 7. 未執行的選項

`configs/class_mapping.json` 的 notes 記錄了當時對 32 類 `aluminum_packaging`
（內部僅 13 例）的備援構想：以 FLUX.1-schnell 生成資料補尾端。
本倉**沒有生成腳本、沒有實驗數字**，因此它只是當年寫下的選項，
不算成果也不算失敗，列在這裡避免讀者以為生成式擴充已被嘗試並否決。

## 8. 僅存腳本、沒有結論書面的分支

| 腳本 | 推測用途 | 本倉能聲明的程度 |
|------|----------|------------------|
| `archive/dead_scripts/eval/c1_5fold_cv.py` | 5 折交叉驗證 | 僅知道被擱置；無正式結論文件 |
| `archive/dead_scripts/eval/c2_perclass_thresholds.py` + `c2_thresholds_v2/calibrate*.py` | 逐類置信度閾值校準 | 同上；其後的方向轉向 loss 層（見 §5） |
| `archive/dead_scripts/q1_resolution.py` | 推理解析度掃描 | 僅腳本留存 |
| `archive/dead_scripts/p1_pl_v2.py` | 偽標籤 v2 | 僅腳本留存；M2 線已在 §4 判 PL_FAIL |

這幾條的產物（CSV、預測 dump、log）依發布閘沒有隨倉附上，
所以本倉不為它們補任何數字。
