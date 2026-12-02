from pathlib import Path
import sys, json
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.body_search_branch_test import search_hud_by_bodies
expected={
 "*125659.png":(35,82,82),"*131438.png":(82,41,82),"*132457.png":(82,0,82),
 "*145129.png":(43,0,82),"*165602.png":(82,0,45),"*174340.png":(30,82,82),
 "*075230.png":(82,82,82),"*075329.png":(82,82,82),"*075559.png":(82,82,82),
}
rows=[]
for pattern,want in expected.items():
 p=next((ROOT/"lab_data/reference/original").glob(pattern))
 rgba,_=decode_png(p)
 result=search_hud_by_bodies(rgba[:,:,:3])
 c=result.candidate
 got=None if c is None else (c.hp_pixels,c.es_pixels,c.mana_pixels)
 rows.append({
  "file":p.name,"detected":result.detected,"expected_pixels":want,"actual_pixels":got,
  "expected_xy":None,
  "actual_xy":None if c is None else (c.hud_x,c.hud_y),
  "candidate_count":result.candidate_count,"margin":result.score_margin,
  "exact":result.detected and got==want,
 })
out={"total":len(rows),"passed":sum(x["exact"] for x in rows),"failed":[x for x in rows if not x["exact"]],"rows":rows}
f=ROOT/"lab_data/reports/body_search_occlusion_validation/branch_algorithm_nine_baseline.json"
f.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"total":out["total"],"passed":out["passed"],"failed":out["failed"],"report":str(f)},ensure_ascii=False,indent=2))
