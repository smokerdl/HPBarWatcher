import unittest
from tools.hud_lab.render_hp_es import RendererConfig
from tools.hud_lab.zones import classify_occlusion_rect

class HudOcclusionZoneTests(unittest.TestCase):
    def setUp(self): self.r = RendererConfig()
    def test_hp_fill_boundary_is_measurement_critical(self):
        x=self.r.body_x+40; a=classify_occlusion_rect((x,self.r.body_y,x+1,self.r.body_y+self.r.body_height),self.r)
        self.assertTrue(a.touches_resource_measurement); self.assertFalse(a.touches_geometry)
        self.assertIn('resource_body',{h.zone for h in a.hits})
    def test_mana_body_is_measurement_critical(self):
        y=self.r.body_y+self.r.mana_y_offset
        a=classify_occlusion_rect((self.r.body_x+20,y,self.r.body_x+21,y+1),self.r)
        self.assertTrue(a.touches_resource_measurement)
    def test_hp_shadow_is_geometry_critical(self):
        x=self.r.body_x+20; y=self.r.bottom_shadow_y
        a=classify_occlusion_rect((x,y,x+1,y+1),self.r)
        self.assertTrue(a.touches_geometry); self.assertFalse(a.touches_resource_measurement)
        self.assertIn('bottom_shadow',{h.zone for h in a.hits})
    def test_left_side_is_geometry_critical(self):
        x=self.r.side_left_x
        a=classify_occlusion_rect((x,self.r.body_y,x+1,self.r.body_y+1),self.r)
        self.assertTrue(a.touches_geometry)
    def test_outside_template_is_not_assigned_tolerance(self):
        a=classify_occlusion_rect((0,0,2,2),self.r)
        self.assertTrue(a.outside_required_hud); self.assertEqual(a.hits,())
    def test_invalid_rectangle_is_rejected(self):
        with self.assertRaises(ValueError): classify_occlusion_rect((4,4,4,5),self.r)
    def test_fill_boundary_gets_an_explicit_critical_annotation(self):
        hp_pixels=41; x=self.r.body_x+hp_pixels
        a=classify_occlusion_rect((x,self.r.body_y,x+1,self.r.body_y+self.r.body_height),self.r,hp_pixels=hp_pixels)
        self.assertIn('hp_fill_boundary',{h.zone for h in a.hits})
        hit=next(h for h in a.hits if h.zone=='hp_fill_boundary')
        self.assertEqual(hit.criticality,'measurement_critical')
    def test_fill_boundary_pixel_count_must_be_in_range(self):
        with self.assertRaises(ValueError): classify_occlusion_rect((10,9,11,14),self.r,hp_pixels=83)

if __name__ == '__main__': unittest.main()
