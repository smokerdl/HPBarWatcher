"""Semantic risk labels for HUD occlusion masks; lab-only, no detector behavior."""
from dataclasses import dataclass
from .render_hp_es import RendererConfig

@dataclass(frozen=True)
class ZoneHit:
    zone: str
    bar: str
    overlap_pixels: int
    criticality: str
    reason: str

@dataclass(frozen=True)
class OcclusionAssessment:
    hits: tuple[ZoneHit, ...]
    @property
    def touches_resource_measurement(self):
        return any(h.criticality == 'measurement_critical' for h in self.hits)
    @property
    def touches_geometry(self):
        return any(h.criticality == 'geometry_critical' for h in self.hits)
    @property
    def outside_required_hud(self):
        return not self.hits

def _area(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))

def _zones(bar, r):
    sx0, sx1 = r.side_left_x, r.side_right_x + 2
    bx0, bx1 = r.body_x, r.body_x + r.body_width
    if bar == 'hp_es':
        top, by, bottom = r.top_y, r.body_y, r.bottom_y
        z = [
          ('resource_body',(bx0,by,bx1,by+r.body_height),'measurement_critical','All body columns contribute to HP/ES measurement.'),
          ('top_frame',(bx0,top,bx1,top+1),'geometry_critical','Upper frame validates ES extent and geometry.'),
          ('bottom_frame',(bx0,bottom,bx1,bottom+1),'geometry_critical','Lower frame validates ES extent and geometry.'),
          ('left_side',(sx0,by,sx0+2,by+r.body_height),'geometry_critical','Left side anchors bar geometry.'),
          ('right_side',(sx1-2,by,sx1,by+r.body_height),'geometry_critical','Right side anchors fixed bar length.'),
          ('top_corners',(sx0,top,sx1,top+1),'geometry_critical','Top corners are structural anchors.'),
          ('bottom_corners',(sx0,bottom,sx1,bottom+1),'geometry_critical','Bottom corners are structural anchors.'),
        ]
        if r.draw_bottom_shadow:
            z.append(('bottom_shadow',(sx0,r.bottom_shadow_y,sx1,r.bottom_shadow_y+1),'geometry_critical','Shadow row is part of the validated HP shape.'))
        return z
    if bar == 'mana':
        top, by, bottom = r.top_y+r.mana_y_offset, r.body_y+r.mana_y_offset, r.bottom_y+r.mana_y_offset
        return [
          ('resource_body',(bx0,by,bx1,by+r.body_height),'measurement_critical','All body columns contribute to Mana measurement.'),
          ('top_frame',(bx0,top,bx1,top+1),'geometry_critical','Mana upper frame distinguishes filled and empty extent.'),
          ('bottom_frame',(bx0,bottom,bx1,bottom+1),'geometry_critical','Mana lower frame validates geometry.'),
          ('left_side',(sx0,by,sx0+2,by+r.body_height),'geometry_critical','Mana left side anchors geometry.'),
          ('right_side',(sx1-2,by,sx1,by+r.body_height),'geometry_critical','Mana right side anchors fixed length.'),
          ('top_corners',(sx0,top,sx1,top+1),'geometry_critical','Mana top corners are structural anchors.'),
          ('bottom_corners',(sx0,bottom,sx1,bottom+1),'geometry_critical','Mana bottom corners are structural anchors.'),
        ]
    raise ValueError(f'unknown HUD bar: {bar}')

def classify_occlusion_rect(rect, config=RendererConfig(), *, hp_pixels=None, es_pixels=None, mana_pixels=None):
    """Classify a half-open canonical-canvas rectangle (x0,y0,x1,y1).

    Optional current fill counts add explicit one-column-on-either-side
    boundary annotations. These are still measurement-critical, never a
    permitted-overlap band. Counts are pixels, not percentages.
    """
    if len(rect) != 4 or rect[2] <= rect[0] or rect[3] <= rect[1]:
        raise ValueError('rect must be a non-empty half-open rectangle')
    hits=[]
    for bar in ('hp_es','mana'):
        for name,bounds,level,reason in _zones(bar,config):
            n=_area(rect,bounds)
            if n: hits.append(ZoneHit(name,bar,n,level,reason))

    boundary_specs = (
        ('hp', hp_pixels, 'hp_es', config.body_y, 'HP'),
        ('es', es_pixels, 'hp_es', config.body_y, 'ES'),
        ('mana', mana_pixels, 'mana', config.body_y + config.mana_y_offset, 'Mana'),
    )
    for resource, pixels, bar, body_y, label in boundary_specs:
        if pixels is None:
            continue
        if not isinstance(pixels, int) or not 0 <= pixels <= config.body_width:
            raise ValueError(f'{resource}_pixels must be an integer from 0 to body_width')
        boundary_x = config.body_x + pixels
        boundary = (max(config.body_x, boundary_x - 1), body_y,
                    min(config.body_x + config.body_width, boundary_x + 1),
                    body_y + config.body_height)
        n = _area(rect, boundary)
        if n:
            hits.append(ZoneHit(f'{resource}_fill_boundary', bar, n,
                                'measurement_critical',
                                f'{label} fill transition is especially sensitive to a one-column state substitution.'))
    return OcclusionAssessment(tuple(hits))
