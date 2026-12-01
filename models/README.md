# models/ — 權重不進 Git，改由 Hugging Face 分發

GitHub 單檔上限 100 MB，本專案的 LIVE 權重最大 1.0 GB，而且權重本就不適合放 Git。
因此本倉只放**身分資訊**（檔名、位元組數、SHA256）與**取回方式**；實際檔案在下面這個
Hugging Face 倉庫，本目錄不隨倉附上任何 `.pth`。

Hugging Face 模型倉：https://huggingface.co/LawrenceBai/seatrash-marine-debris

## 本專案訓練出的 LIVE 權重（ensemble 的三個來源）

| 檔案 | 位元組 | 約 | SHA256 |
|---|---:|---:|---|
| `dfine/weights/dfine_x_mdimg_epoch35_best.pth` | 1,004,469,853 | 1.00 GB | `fa315784c4507d8f573497ded6f6cc3d1fbe69e511db594e2e6f49d71bd3aa2d` |
| `ecdet/weights/ecdet_x_mdimg_best.pth` | 799,959,213 | 0.80 GB | `e08a6bfa0ff1b829af8c384b069f3f84847ecf496e7ea9211db98a9c5f03fd95` |
| `rfdetr/weights/checkpoint_best_ema.pth` | 137,791,121 | 0.14 GB | `30be26bd90250107a773ef1eee85a025045febf6bcc9051f182b0e5057db89d4` |

合計 1,942,220,187 B（1.94 GB，十進位）。三個路徑就是 `ensemble/scripts/optimized_inference.py`
與 `infer_submit.py` 預設讀取的位置，WBF 融合權重為 `[2.0, 2.0, 1.0]`（D-FINE : ECDet : RF-DETR），
`iou_thr=0.85`、`skip_box_thr=0.001`、`conf_type="avg"`——這些常數直接取自該檔，未另外推測。

## 上游預訓練權重（自行下載，非本專案產出）

| 檔案 | 位元組 | 授權 | 公開直連 | SHA256 |
|---|---:|---|---|---|
| `dfine/weights/pretrained/dfine_x_obj2coco.pth` | 252,140,594 | Apache-2.0 | 已驗證 | `39361855c21f8c4757a9bb777a7ff134ae8aa110d0db67a374f081e44c2ce04b` |
| `ecdet/weights/pretrained/ecdet_x_o3652coco.pth` | 200,357,826 | Apache-2.0 | 未記錄 | `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c` |
| `ecdet/weights/ecvitsplus.pth` | 117,070,244 | Apache-2.0 | 未記錄 | `d620be57e4c81e9ab4ec57b716f529bf5ade7a9e422d60d9c0722113bb7fa0be` |
| `research/checkpoints/sam2_hiera_large/sam2.1_hiera_large.pt` | 898,083,611 | Apache-2.0 | 已驗證 | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` |

「未記錄」代表我們留存資產中查不到當初的下載 URL，刻意不編造連結；SHA256 是本機檔案實測值，
可用來辨識你手上的檔案是否同一份。兩支已驗證直連可用一行取得：

```bash
python scripts/fetch_data.py --weights        # 只抓 url_verified=true 的條目
```

## 取回 LIVE 權重

```bash
pip install huggingface_hub
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("LawrenceBai/seatrash-marine-debris", repo_type="model",
                  local_dir=".", allow_patterns=["dfine/**", "ecdet/**", "rfdetr/**"])
PY
```

下載後逐檔驗證（Windows 用 `certutil -hashfile <檔> SHA256`，Linux/macOS 用 `sha256sum`），
或一次跑完本倉的大小＋SHA256 檢查：

```bash
python scripts/fetch_data.py --verify-only
```

## 使用紅線

- **SAM 2.1 不進入訓練與推論權重。** 它只在離線階段為尾部 10 類產生 150 張 mask，
  餵給 `cut_dense_cp_bank.py`／`sam2_mask_extractor.py`；backbone 沒有蒸餾 SAM 知識。
- 三支 LIVE 權重是在 MDImageNet（CC BY 4.0）訓練所得，衍生權重需保留出處；
  詳細授權與歸屬見 [`../docs/LICENSE_AND_ATTRIBUTION.md`](../docs/LICENSE_AND_ATTRIBUTION.md)。
- `F4_ANCHOR_SHA256`（`ensemble/scripts/optimized_inference.py:75`）鎖住那份 0.7416315 的提交 CSV，
  指令碼會拒絕原地覆寫；若要重跑，請寫新檔名。

---

## English

Weights are not committed here (GitHub's 100 MB per-file limit; 1.94 GB total). The three LIVE checkpoints
used by the ensemble — D-FINE-X epoch-35 (1.00 GB), ECDet-X best (0.80 GB), RF-DETR-L best_ema (0.14 GB) —
live in the Hugging Face model repo linked above, and their exact byte sizes and SHA256 are recorded here so
any local copy can be verified with `python scripts/fetch_data.py --verify-only`. Upstream pretrained weights
are fetched from their official URLs when we have verified evidence for them, and left unlinked when we do not.
SAM 2.1 is strictly an offline masking tool: no SAM knowledge is distilled into the shipped backbones.
