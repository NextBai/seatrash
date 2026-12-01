# 授權與歸屬

## 1. 本倉程式碼

| 項目 | 值 |
|------|-----|
| 授權 | Apache License 2.0 |
| 全文 | [`../LICENSE`](../LICENSE) |
| 版權聲明 | `Copyright 2026 SeaTrash research contributors` |

Apache-2.0 涵蓋的是**本倉的原始碼與文件**（腳本、設定檔、README、docs）。
它不涵蓋、也無法涵蓋以下三類東西，它們各有自己的條件：

1. 第三方資料集（本倉不隨附，但你重建資料時會碰到）
2. 上游預訓練權重與外部原始碼（各有來源授權）
3. 本專案訓練出的三個 checkpoint（衍生自 MDImageNet 標註）

## 2. 上游原始碼（已在本機驗證授權原文）

LIVE 管線把這兩個倉加進 `sys.path`，原始碼不隨倉附上，需自行 clone（指令見
[`reproduction.md`](reproduction.md) §2）。授權與 commit 為**留存 clone 內的 `LICENSE`
原文與 `git rev-parse HEAD` 實測值**，不是網頁轉述：

| 專案 | 上游 | 錨定 commit | 授權（本地驗證） |
|------|------|-------------|------------------|
| D-FINE | https://github.com/Peterande/D-FINE | `267a6da6d04c8ad52e54120692896515b9e55981` | Apache-2.0 |
| EdgeCrafter（ECDet） | https://github.com/Intellindust-AI-Lab/EdgeCrafter | `5085388d212e904af063e82124bd62cf6ba2f809` | Apache-2.0 |

`configs/dfine/`、`configs/ecdet/` 是本專案為 MDImageNet 34 類新增的設定檔，
目的位置（放進上游哪個目錄）列在 [`../configs/README.md`](../configs/README.md)。

其餘以 pip 套件形式使用的相依，授權依該套件發布版本為準：

| 套件 | 版本（lock） | 授權狀態 |
|------|--------------|----------|
| `rfdetr`（RF-DETR） | 1.9.3 | 本倉未重新驗證發布套件內的授權檔，使用前請自行確認 |
| `ensemble-boxes`（WBF） | 1.0.9 | 同上 |
| `pycocotools` | 2.0.8 | 同上 |
| `rembg` / U²-Net | 未列入 lock | 僅研究腳本使用，執行時會自行抓取模型檔；授權需自行確認 |
| `sam2` | 未列入 lock | 僅離線 mask 工具使用；上游 SAM 2 發布為 Apache-2.0（本倉依 `data/MANIFEST.json` 記錄，未重新驗證） |

> 註：本倉刻意不把「未驗證」寫成「已確認」。上表最後四列的狀態是**待你自行核對**，
> 因為它們只出現在研究支線，不進入 LIVE 推論與提交鏈。

## 3. 資料集授權與應盡的署名義務

| 來源 | 授權 | 使用方式 | 你需要做的事 |
|------|------|----------|--------------|
| MDImageNet | CC BY 4.0 | 主訓練／評估資料集（不隨倉散布） | 若散布衍生成果，須標示來源為國家海洋研究院、附 CC BY 4.0 連結、說明是否有修改 |
| TACO | 記錄為 MIT | 僅貢獻 Dense CP 物件銀行 | 本倉未驗證授權原文；實際取用前請自行確認 |
| SeaClear | **未知**（留存資產無授權原文） | 發布版本**預設停用** | 若你要重新啟用，先向發布管道確認授權 |
| Roboflow Universe `marine-debris-yolo.v1i.coco` | 各別授權 | 對映檢查全數 DROP，未影響結果 | 無 |
| 競賽 prelim test set（2,092 張） | 主辦方提供，未公開授權 | 只做自動化特性分析，禁人工檢視 | 不得散布；本倉未含任何測試集影像或 GT |

關於 CC BY 4.0 的一點精確說明：它是**開放定義（Open Definition）**認證的授權條款；
OSI 認證的是軟體授權清單，資料集不在該清單範圍。`data/MANIFEST.json` 欄位名叫
`license_osi_approved`，語意是「是否為開放授權」，請照此理解（該檔已加註說明）。

## 4. 本專案訓練的 checkpoint

三個 LIVE 權重放在 Hugging Face，連結與 SHA256 見 [`../models/README.md`](../models/README.md)：

| 檔名 | 來源架構 | 位元組 |
|------|----------|--------|
| `dfine_x_mdimg_epoch35_best.pth` | D-FINE-X（Apache-2.0） | 1,004,469,853 |
| `ecdet_x_mdimg_best.pth` | ECDet-X（Apache-2.0） | 799,959,213 |
| `checkpoint_best_ema.pth` | RF-DETR-L | 137,791,121 |

這些權重是在 MDImageNet 標註上訓練得到的**衍生成果**。程式碼部分依 Apache-2.0 散布；
至於權重本身是否構成資料集的衍生著作，各司法區見解不同，本倉不給法律意見。
保守且充分的實務做法是：**沿用權重時一併署名 MDImageNet 與其 CC BY 4.0 條款**，
並保留本倉的 Apache-2.0 版權聲明與 NOTICE。

## 5. 歸屬與貢獻說明

- 本專案為**團隊參賽**作品，由多人分工完成。本倉內容對應的是偵測鏈（資料管線、
  三源訓練、融合推論、評估）這一部分；其他工作不由本倉代表，也不在此歸屬他人成果。
- 指導與行政支援的角色（指導教授、實驗室、主辦窗口）在此以**角色稱呼**表示，
  不列個人識別資訊；如需正式作者列表與順序，以競賽與論文發布版本的署名為準。
- 主辦與資料來源：競賽由 DIGITIMES、國家海洋研究院（NAMR，海洋委員會）、AWS 與
  工研院 AIdea 共同辦理；MDImageNet 由 NAMR 發布。
- 提到的產品與機構名稱僅用於指明來源與設定檔對應關係，
  不構成任何一方的背書；本倉與主辦單位之間沒有額外授權或贊助關係。

## 6. 免責

本倉依 Apache-2.0 「AS IS」提供，不含任何明示或默示擔保。
特別地：

1. 競賽截止日已過（初步階段 2026-09-01），本倉不對名次、評審結論或決賽相關事項作任何主張。
2. 所有效能數字為**特定硬體與特定切分**上的實測值（RTX 5090 32 GB、
   MDImageNet LIVE 切分 13,615/1,512），換資料或換環境可能明顯不同。
3. 依本倉指令重建訓練不等於能重現提交分數；測試集 GT 不公開，
   本倉也沒有可用於驗證 test 分數的資料。
4. `archive/` 目錄是決策證據快照而非可執行套件，其中兩支腳本在原專案就未取得完整匯入，
   本倉刻意不回頭修（說明見 [`../archive/README.md`](../archive/README.md)）。

## 7. 建議引用方式

若你在研究或報告中引用本實作，建議包含：倉庫名稱與 URL、 commit、
使用的 checkpoint 檔名與 SHA256、以及「MDImageNet（NAMR, CC BY 4.0）」的資料來源聲明。
引用指標時請一併標明口徑（macro mAP@0.5、驗證集 1,512 圖），
因為 `docs/results.md` §6 記錄了兩組容易混用的相近數字。
