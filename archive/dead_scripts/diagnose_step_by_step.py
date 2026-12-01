"""Step-by-step comparison of Z2 vs infer_submit run_wbf on img 15742."""
import sys
import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torchvision.ops as tvops
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pycocotools.coco import COCO

CACHE_DIR = Path(__file__).resolve().parent / "ensemble" / "outputs" / "cache"
NMS_IOU = 0.85

from infer_submit import run_wbf3
from ensemble.scripts.wbf_sweeps.z2_3src_wbf import run_wbf_3src

def load_cache(cp):
    with open(CACHE_DIR / cp) as f:
        c = json.load(f)
    return {x["image_id"]: x for x in c}

# Load specific image
print("=" * 70)
print("STEP-BY-STEP: img 15742")
print("=" * 70)

c_dfine = load_cache("dfine_cache.json")[15742]
c_ecdet = load_cache("ecdet_cache.json")[15742]
c_rfdetr = load_cache("rfdetr_l_cache.json")[15742]

print(f"\nRaw cache entries:")
print(f"  D-FINE: {len(c_dfine['boxes'])} boxes | ow={c_dfine.get('ow','?')} oh={c_dfine.get('oh','?')}")
print(f"  ECDet:  {len(c_ecdet['boxes'])} boxes | ow={c_ecdet.get('ow','?')} oh={c_ecdet.get('oh','?')}")
print(f"  RF-D:   {len(c_rfdetr['boxes'])} boxes | ow={c_rfdetr.get('ow','?')} oh={c_rfdetr.get('oh','?')}")

# Build numpy arrays
def _arr(d):
    ba = np.array(d["boxes"], dtype=np.float32) if d["boxes"] else np.empty((0, 4))
    sc = np.array(d["scores"], dtype=np.float32) if d["scores"] else np.empty(0)
    lb = np.array(d["labels"], dtype=np.int64) if d["labels"] else np.empty(0, dtype=np.int64)
    return ba, sc, lb

bd, sd, ld = _arr(c_dfine)
be, se, le = _arr(c_ecdet)
br, sr, lr = _arr(c_rfdetr)
ow, oh = c_dfine.get("ow", 1), c_dfine.get("oh", 1)

print(f"\nAfter conversion (before NMS):")
print(f"  D: boxes.shape={bd.shape}, scores.shape={sd.shape}, labels.shape={ld.shape}")
print(f"  E: boxes.shape={be.shape}, scores.shape={se.shape}, labels.shape={le.shape}")
print(f"  R: boxes.shape={br.shape}, scores.shape={sr.shape}, labels.shape={lr.shape}")

# Apply NMS
def nms(b, s, l):
    if len(b) == 0:
        return b, s, l
    keep = tvops.batched_nms(torch.from_numpy(b).float(), torch.from_numpy(s).float(),
                             torch.from_numpy(l).long(), NMS_IOU)
    return b[keep], s[keep], l[keep]

bd, sd, ld = nms(bd, sd, ld)
be, se, le = nms(be, se, le)
br, sr, lr = nms(br, sr, lr)

print(f"\nAfter NMS 0.85:")
print(f"  D: {len(bd)} boxes, labels={np.unique(ld) if len(ld)>0 else '[]'}, min_score={sd.min():.4f} max={sd.max():.4f}" if len(sd)>0 else "  D: EMPTY")
print(f"  E: {len(be)} boxes, labels={np.unique(le) if len(le)>0 else '[]'}, min_score={se.min():.4f} max={se.max():.4f}" if len(se)>0 else "  E: EMPTY")
print(f"  R: {len(br)} boxes, labels={np.unique(lr) if len(lr)>0 else '[]'}, min_score={sr.min():.4f} max={sr.max():.4f}" if len(sr)>0 else "  R: EMPTY")

# Count per-class boxes BEFORE WBF
print(f"\nPer-class box counts (after NMS, before WBF):")
for cls in range(min(max(np.concatenate([ld, le, lr]).max()+1, 1), 34)):
    cd = int((ld==cls).sum())
    ce = int((le==cls).sum())
    cr = int((lr==cls).sum())
    total = cd + ce + cr
    if cd > 0 or ce > 0 or cr > 0:
        print(f"  Class {cls}: D={cd} E={ce} R={cr} total={total}")

# ===== RUN BOTH PATHS =====
print(f"\n{'='*70}")
print(f"Running Z2 path...")
fb_z, fs_z, fl_z = run_wbf_3src(
    bd, sd, ld, be, se, le, br, sr, lr,
    ow, oh, 0.85, 2.0, 2.0, 1.0, 'avg',
)
print(f"Z2 result: {len(fb_z)} fused boxes")

print(f"Running infer_submit path...")
fb_i, fs_i, fl_i = run_wbf3(bd, sd, ld, be, se, le, br, sr, lr, ow, oh)
print(f"Infer_submit result: {len(fb_i)} fused boxes")

# Deep comparison: compare per-class intermediate data
print(f"\n{'='*70}")
print(f"PER-CLASS DEEP COMPARISON")
print(f"{'='*70}")

all_classes = sorted(set(np.unique(ld).tolist() + np.unique(le).tolist() + np.unique(lr).tolist())) if any(len(x) for x in [ld, le, lr]) else []

for cls_id in all_classes:
    # Z2 per-class data
    nd = bd.astype(np.float32).copy(); nd[:, [0,2]] /= ow; nd[:, [1,3]] /= oh; nd = np.clip(nd, 0.0, 1.0)
    ne = be.astype(np.float32).copy(); ne[:, [0,2]] /= ow; ne[:, [1,3]] /= oh; ne = np.clip(ne, 0.0, 1.0)
    nr = br.astype(np.float32).copy(); nr[:, [0,2]] /= ow; nr[:, [1,3]] /= oh; nr = np.clip(nr, 0.0, 1.0)

    zd = nd[ld==cls_id].copy() if len(ld) > 0 else np.empty((0,4))
    ze = ne[le==cls_id].copy() if len(le) > 0 else np.empty((0,4))
    zr = nr[lr==cls_id].copy() if len(lr) > 0 else np.empty((0,4))

    def _zfilt(ba, sa):
        if len(ba) == 0: return ba, sa
        areas = (ba[:,2]-ba[:,0])*(ba[:,3]-ba[:,1])
        return ba[areas>1e-6], sa[areas>1e-6]
    zd, zds = _zfilt(zd, sd[ld==cls_id])
    ze, zes = _zfilt(ze, se[le==cls_id])
    zr, zrs = _zfilt(zr, sr[lr==cls_id])

    zb_z = []; sb_z = []
    for b, s, w in [(zd, zds, 2.0), (ze, zes, 2.0), (zr, zrs, 1.0)]:
        if len(b) > 0: zb_z.append(b.tolist()); sb_z.append(s.tolist())

    # Infer submit per-class data
    db = bd[ld==cls_id].copy().astype(np.float32) if len(ld) > 0 else np.empty((0,4))
    eb = be[le==cls_id].copy().astype(np.float32) if len(le) > 0 else np.empty((0,4))
    rb = br[lr==cls_id].copy().astype(np.float32) if len(lr) > 0 else np.empty((0,4))

    def _inorm(b):
        if len(b)==0: return b
        b=b.copy(); b[:,[0,2]]/=ow; b[:,[1,3]]/=oh; return np.clip(b,0.0,1.0)
    ind = _inorm(db); ie = _inorm(eb); ir = _inorm(rb)

    def _filt(b,s):
        if len(b)==0: return b,s
        areas=(b[:,2]-b[:,0])*(b[:,3]-b[:,1]); return b[areas>1e-6], s[areas>1e-6]
    ind, ids = _filt(ind, sd[ld==cls_id]); ie, ies = _filt(ie, se[le==cls_id]); ir, ird = _filt(ir, sr[lr==cls_id])

    ib = []; isb = []
    if len(ind)>0: ib.append(ind.tolist()); isb.append(ids.tolist())
    if len(ie)>0: ib.append(ie.tolist()); isb.append(ies.tolist())
    if len(ir)>0: ib.append(ir.tolist()); isb.append(ird.tolist())

    # Compare pre-WBF data
    z_bl_count = len(zb_z); i_bl_count = len(ib)
    z_total_boxes = sum(len(x) for x in zb_z); i_total_boxes = sum(len(x) for x in ib)

    match = (z_bl_count == i_bl_count and z_total_boxes == i_total_boxes)
    print(f"  Class {cls_id}: Z2(bl={z_bl_count},boxes={z_total_boxes}) vs IS(bl={i_bl_count},boxes={i_total_boxes}) {'MATCH' if match else 'MISMATCH'}")

# Run WBF individually for a few classes to see the difference
print(f"\n{'='*70}")
print(f"WBF INDIVIDUAL CALL COMPARISON (first 5 classes with data)")
print(f"{'='*70}")
from ensemble_boxes import weighted_boxes_fusion

count = 0
for cls_id in all_classes:
    if count >= 5:
        break

    # Z2-style data
    nd = bd.astype(np.float32).copy(); nd[:, [0,2]] /= ow; nd[:, [1,3]] /= oh; nd = np.clip(nd, 0.0, 1.0)
    ne = be.astype(np.float32).copy(); ne[:, [0,2]] /= ow; ne[:, [1,3]] /= oh; ne = np.clip(ne, 0.0, 1.0)
    nr = br.astype(np.float32).copy(); nr[:, [0,2]] /= ow; nr[:, [1,3]] /= oh; nr = np.clip(nr, 0.0, 1.0)
    zd = nd[ld==cls_id]; ze = ne[le==cls_id]; zr = nr[lr==cls_id]
    zd, zds = _zfilt(zd, sd[ld==cls_id]); ze, zes = _zfilt(ze, se[le==cls_id]); zr, zrs = _zfilt(zr, sr[lr==cls_id])
    zb_z = []; sb_z = []
    for b, s in [(zd, zds), (ze, zes), (zr, zrs)]:
        if len(b) > 0: zb_z.append(b.tolist()); sb_z.append(s.tolist())

    # Infer submit style data
    db = bd[ld==cls_id].copy().astype(np.float32) if len(ld)>0 else np.empty((0,4))
    eb = be[le==cls_id].copy().astype(np.float32) if len(le)>0 else np.empty((0,4))
    rb = br[lr==cls_id].copy().astype(np.float32) if len(lr)>0 else np.empty((0,4))
    ind = _inorm(db); ie = _inorm(eb); ir = _inorm(rb)
    ind, ids = _filt(ind, sd[ld==cls_id]); ie, ies = _filt(ie, se[le==cls_id]); ir, ird = _filt(ir, sr[lr==cls_id])
    ib = []; isb = []
    if len(ind)>0: ib.append(ind.tolist()); isb.append(ids.tolist())
    if len(ie)>0: ib.append(ie.tolist()); isb.append(ies.tolist())
    if len(ir)>0: ib.append(ir.tolist()); isb.append(ird.tolist())

    if not zb_z and not ib:
        continue
    if len(zb_z) != len(ib) or sum(len(x) for x in zb_z) != sum(len(x) for x in ib):
        print(f"\n  *** MISMATCH at class {cls_id} ***")
        print(f"    Z2:    bl_len={len(zb_z)}, boxes={[len(x) for x in zb_z]}")
        print(f"    IS:    bl_len={len(ib)},  boxes={[len(x) for x in ib]}")

        # Compare the actual box values
        for i in range(min(len(zb_z), len(ib))):
            zb = np.array(zb_z[i])
            ib_arr = np.array(ib[i])
            if not np.allclose(zb, ib_arr, atol=1e-5):
                print(f"    Box list[{i}] DIFFERS!")
                print(f"      Z2 shape: {zb.shape}, sample: {zb[:3]}")
                print(f"      IS shape: {ib_arr.shape}, sample: {ib_arr[:3]}")
                diff = np.abs(zb - ib_arr)
                print(f"      Max abs diff: {diff.max()}")
                print(f"      Mean abs diff: {diff.mean()}")

        # Try WBF with each
        wl = [2.0]*len(zb_z)
        if zb_z:
            lz = [np.zeros(len(x), dtype=int).tolist() for x in zb_z]
            fz, _, _ = weighted_boxes_fusion(zb_z, sb_z, labels_list=lz, weights=wl, iou_thr=0.85, skip_box_thr=0.001, conf_type='avg')
            print(f"      WBF(Z2) -> {len(fz)} boxes")
        if ib:
            li = [np.zeros(len(x), dtype=int).tolist() for x in ib]
            wi = [2.0]*len(ib)
            fi, _, _ = weighted_boxes_fusion(ib, isb, labels_list=li, weights=wi, iou_thr=0.85, skip_box_thr=0.001, conf_type='avg')
            print(f"      WBF(IS) -> {len(fi)} boxes")
    else:
        print(f"  Class {cls_id}: PRE-WBF data MATCHES ({len(zb_z)} sources, {sum(len(x) for x in zb_z)} boxes)")

    count += 1
