from __future__ import annotations
import csv, json, sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT=Path(r"C:\Dev\HPBarWatcher")
sys.path.insert(0,str(ROOT))
from tools.hud_lab import detector as det, real_occlusion as ro, occlusion as occ
OUT=ROOT/"lab_data"/"reports"/"frame_policy_comparison"
OUT.mkdir(parents=True,exist_ok=True)
CFG=det.DetectorConfig()
ORIG=ro._evaluate_candidate
SOURCES=sorted((ROOT/"lab_data"/"reference"/"original").glob("*.png"))
STYLES=occ.OCCLUDER_STYLES

def body_eval(rgb,x,y,cfg):
 r=cfg.renderer; w=r.body_width; bx=x+r.body_x-r.side_left_x
 hy=y+r.body_y-r.top_y; my=y+r.mana_y_offset+r.body_y-r.top_y
 hp=rgb[hy:hy+r.body_height,bx:bx+w,:]
 mana=rgb[my:my+r.body_height,bx:bx+w,:]
 if hp.shape!=(r.body_height,w,3) or mana.shape!=(r.body_height,w,3): return None
 hpx,espx,he,_,hm=det._fit_hp_es_body(hp,r)
 mpx,me,_,mm=det._fit_mana_body(mana,r)
 hr=[det._fit_hp_es_row(hp[j],j,r) for j in range(r.body_height)]
 mr=[det._fit_mana_row(mana[j],j,r) for j in range(r.body_height)]
 if len(set(hr))!=1 or len(set(mr))!=1 or hr[0]!=(hpx,espx) or mr[0]!=mpx: return None
 hd=np.abs(hp.astype(np.int16,copy=False)-he); md=np.abs(mana.astype(np.int16,copy=False)-me)
 mean=float((hd.sum()+md.sum())/(hd.size+md.size)); mx=int(max(hm,mm))
 if mx>cfg.max_channel_delta or mean>cfg.max_mean_absolute_error: return None
 return det._Candidate(x,y,hpx,espx,mpx,mean,mx)

def fresh():
 return {"cases":0,"detected":0,"rejected":0,"wrong":0,
 "accepted_no_body_overlap":0,"accepted_body_overlap":0,
 "accepted_body_overlap_wrong":0,"accepted_body_overlap_correct":0,
 "max_abs_resource_error":0}
stats={"current":fresh(),"body_only":fresh()}
per_source=defaultdict(lambda:{"current":fresh(),"body_only":fresh()})
by_zone=defaultdict(lambda:{"current":fresh(),"body_only":fresh()})
diff={"body_only_accepts_current_rejects":0,"current_accepts_body_only_rejects":0}
csv_path=OUT/"cases.csv"; total=0

with csv_path.open("w",newline="",encoding="utf-8-sig") as f:
 fields=["source","case_id","bar","location","shape","body_overlap_pixels",
 "style","current_detected","body_only_detected","hp_error","es_error","mana_error"]
 wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
 for src in SOURCES:
  image,info=ro.decode_png(src); rgb=image[:,:,:3]
  manifest_path=ROOT/"lab_data"/"reports"/"real_background_occlusion_final_all"/src.stem/"manifest.json"
  if manifest_path.exists():
   meta=json.loads(manifest_path.read_text(encoding="utf-8"))["baseline_detection"]
   o=meta["origin"]; px=meta["resource_pixels"]
   base=det.HudDetection(detected=True,x=o["x"],y=o["y"],hp_pixels=px["hp"],es_pixels=px["es"],mana_pixels=px["mana"],confidence=meta.get("confidence",0.0),message="Imported known-good baseline")
  else:
   base=det.detect_hud(rgb,CFG)
  if not base.detected or any(v is None for v in (base.x,base.y,base.hp_pixels,base.es_pixels,base.mana_pixels)):
   raise RuntimeError(f"baseline unavailable {src.name}: {base.message}")
  baseline_current_valid=det._evaluate_candidate(rgb.astype(np.int16),base.x,base.y,CFG) is not None
  baseline_body_valid=body_eval(rgb.astype(np.int16),base.x,base.y,CFG) is not None
  per_source[src.name]["baseline_current_valid"]=baseline_current_valid
  per_source[src.name]["baseline_body_only_valid"]=baseline_body_valid
  r=CFG.renderer; off=(base.x-r.side_left_x,base.y-r.top_y)
  cases=[replace(c,x=c.x+off[0],y=c.y+off[1]) for c in occ.build_occlusion_cases(
   base.hp_pixels/r.body_width*100,base.es_pixels/r.body_width*100,
   base.mana_pixels/r.body_width*100,r)]
  truth={"hp_pixels":base.hp_pixels,"es_pixels":base.es_pixels,"mana_pixels":base.mana_pixels}
  for case in cases:
   for style in STYLES:
    damaged=occ.apply_occlusion(rgb,case,style=style,renderer_offset=off)
    ro._evaluate_candidate=ORIG
    cur=ro.detect_hud_after_mask(damaged,base,case,CFG)
    ro._evaluate_candidate=body_eval
    bod=ro.detect_hud_after_mask(damaged,base,case,CFG)
    ro._evaluate_candidate=ORIG
    err=tuple(None if not bod.detected or getattr(bod,k) is None else getattr(bod,k)-truth[k]
      for k in ("hp_pixels","es_pixels","mana_pixels"))
    wr.writerow({"source":src.name,"case_id":case.case_id,"bar":case.bar,
     "location":case.location,"shape":case.shape,"body_overlap_pixels":case.body_overlap_pixels,
     "style":style,"current_detected":cur.detected,"body_only_detected":bod.detected,
     "hp_error":err[0],"es_error":err[1],"mana_error":err[2]})
    for mode,d in (("current",cur),("body_only",bod)):
     for st in (stats[mode],per_source[src.name][mode],by_zone[f"{case.bar}/{case.location}"][mode]):
      st["cases"]+=1
      if not d.detected: st["rejected"]+=1; continue
      st["detected"]+=1
      st["accepted_no_body_overlap" if case.body_overlap_pixels==0 else "accepted_body_overlap"]+=1
      es=tuple(None if getattr(d,k) is None else getattr(d,k)-truth[k] for k in ("hp_pixels","es_pixels","mana_pixels"))
      ae=[abs(v) for v in es if v is not None]
      if any(ae): st["wrong"]+=1
      st["max_abs_resource_error"]=max(st["max_abs_resource_error"],max(ae,default=0))
      if mode=="body_only" and case.body_overlap_pixels>0:
       st["accepted_body_overlap_wrong" if any(ae) else "accepted_body_overlap_correct"]+=1
    if bod.detected and not cur.detected: diff["body_only_accepts_current_rejects"]+=1
    if cur.detected and not bod.detected: diff["current_accepts_body_only_rejects"]+=1
    total+=1
  print(json.dumps({"source":src.name,"size":[info["width"],info["height"]],
   "baseline_px":[base.hp_pixels,base.es_pixels,base.mana_pixels],
   "origin":[base.x,base.y],"cases":len(cases)*len(STYLES),"total_done":total},ensure_ascii=False))

summary={"experiment":"frame_color_policy_comparison","sources":[p.name for p in SOURCES],
 "source_count":len(SOURCES),"styles":list(STYLES),"total_cases":total,
 "variants":stats,"comparisons":diff,"per_source":dict(per_source),"by_zone":dict(by_zone),
 "notes":["Current is the saved detector unchanged.",
 "Body-only checks HP/ES and Mana body palettes, fixed dimensions, and identical fill extents across all five rows.",
 "Body-only does not compare frame, rails, corners or shadow colors.",
 "Each mask is evaluated from the known original HUD position. Nearby candidate search still uses the existing top-left anchor; full anchor-free scene search is not tested.",
 "Resource errors are relative to the baseline pixel counts from each original image."]}
(OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
lines=["# Frame color policy comparison","",f"Sources: {len(SOURCES)}; cases: {total}.","",
 "| Variant | Accepted | Rejected | Wrong resource measurements |","|---|---:|---:|---:|",
 f"| Current detector | {stats['current']['detected']} | {stats['current']['rejected']} | {stats['current']['wrong']} |",
 f"| Body geometry only | {stats['body_only']['detected']} | {stats['body_only']['rejected']} | {stats['body_only']['wrong']} |","",
 f"- Body-only accepts / current rejects: {diff['body_only_accepts_current_rejects']}",
 f"- Current accepts / body-only rejects: {diff['current_accepts_body_only_rejects']}",
 f"- Body-only accepted body overlaps: {stats['body_only']['accepted_body_overlap']}",
 f"- Of these, wrong measurements: {stats['body_only']['accepted_body_overlap_wrong']}",
 f"- Of these, correct measurements: {stats['body_only']['accepted_body_overlap_correct']}",
 "","See summary.json for per-source and per-zone breakdowns; cases.csv lists individual cases.",
 "This is a controlled comparison at known HUD positions, not a full anchor-free scene search."]
(OUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps({"complete":True,"output":str(OUT),"cases":total,"stats":stats,"diff":diff},ensure_ascii=False))
