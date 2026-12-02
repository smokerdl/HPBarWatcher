from pathlib import Path
from dataclasses import replace
import sys, json
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.occlusion import build_occlusion_cases,apply_occlusion
from tools.hud_lab.body_search import search_hud_by_bodies,_validate_body_pair
from tools.hud_lab.detector import DetectorConfig
cfg0=DetectorConfig(); r=cfg0.renderer
out={"baseline":[],"checks":[],"wrong":[]}
for limit in (36,16,14):
 cfg=replace(cfg0,max_channel_delta=limit)
 for p in sorted((ROOT/"lab_data/reference/original").glob("*.png")):
  rgba,_=decode_png(p); rgb=rgba[:,:,:3]
  q=search_hud_by_bodies(rgb,cfg); c=q.candidate
  out["baseline"].append({"limit":limit,"file":p.name,"ok":q.detected,"pixels":None if c is None else [c.hp_pixels,c.es_pixels,c.mana_pixels],"pos":None if c is None else [c.hud_x,c.hud_y],"max":None if c is None else c.max_error})
for p in sorted((ROOT/"lab_data/reference/original").glob("*.png"))[:6]:
 rgba,_=decode_png(p); rgb=rgba[:,:,:3]
 b=search_hud_by_bodies(rgb,cfg0)
 if not b.detected or b.candidate is None: continue
 c=b.candidate; truth={"hp":c.hp_pixels,"es":c.es_pixels,"mana":c.mana_pixels}
 off=(c.hud_x-r.side_left_x,c.hud_y-r.top_y)
 cases=build_occlusion_cases(*(truth[k]/r.body_width*100 for k in ("hp","es","mana")),r)
 for case in cases:
  if case.location not in {"body_interior","hp_fill_boundary","es_fill_boundary","mana_fill_boundary","left_side","top_frame"}: continue
  if case.shape not in {"block_6","line_2v","line_5h","line_5v","pixel_1"}: continue
  shifted=replace(case,x=case.x+off[0],y=case.y+off[1])
  for style in ("dark_brown_flat","mana_blue_flat","palette_confuser"):
   damaged=apply_occlusion(rgb,shifted,style=style,renderer_offset=off)
   row={"file":p.name,"case":shifted.case_id,"style":style,"overlap":shifted.body_overlap_pixels}
   for limit in (36,16):
    cfg=replace(cfg0,max_channel_delta=limit)
    m=_validate_body_pair(damaged.astype("int16"),c.body_x,c.body_y,cfg)
    row[str(limit)]=None if m is None else {"pixels":[m.hp_pixels,m.es_pixels,m.mana_pixels],"mean":round(m.mean_error,5),"max":m.max_error}
   if any(row[str(l)] is not None and row[str(l)]["pixels"]!=[truth[k] for k in ("hp","es","mana")] for l in (36,16)):
    out["wrong"].append(row)
   if (case.location=="left_side" and case.shape=="block_6" and style=="dark_brown_flat") or (case.location in {"hp_fill_boundary","mana_fill_boundary"} and case.shape=="line_5v" and style=="palette_confuser"):
    cfg=replace(cfg0,max_channel_delta=16); full=search_hud_by_bodies(damaged,cfg); fc=full.candidate
    row["full16"]={"detected":full.detected,"position":None if fc is None else [fc.hud_x,fc.hud_y],"pixels":None if fc is None else [fc.hp_pixels,fc.es_pixels,fc.mana_pixels],"max":None if fc is None else fc.max_error,"margin":full.score_margin}
    out["checks"].append(row)
target=ROOT/"lab_data/reports/body_search_occlusion_validation/threshold_sweep.json"
target.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"baseline":out["baseline"],"wrong_count":len(out["wrong"]),"wrong":out["wrong"][:50],"checks":out["checks"],"report":str(target)},ensure_ascii=False,indent=2))
