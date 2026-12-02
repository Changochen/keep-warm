"""preview.py -- view pose outfile [spp] [W H]"""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
view, pose, out = argv[0], argv[1], argv[2]
spp = int(argv[3]) if len(argv) > 3 else 48
W = int(argv[4]) if len(argv) > 4 else 900
H = int(argv[5]) if len(argv) > 5 else 900
bpy.ops.wm.open_mainfile(filepath=BUILD + '/chick.blend')
gpu()
sc = bpy.context.scene
render_setup(sc, W, H, spp)
sc.render.use_motion_blur = False
R = bpy.data.objects['ChickRig']
pb = R.pose.bones
D = math.radians
def lids(u, d, roll=-6, sides='LR', au=0.55, ad=-0.55):
    for s in sides:
        pb['lidU_' + s].rotation_euler.x = D(u)
        pb['lidD_' + s].rotation_euler.x = D(d)
        pb['socket_' + s].rotation_euler.y = D(roll) * (1 if s == 'L' else -1)
        bpy.data.objects['LidU_' + s].data.shape_keys.key_blocks['arch'].value = au
        bpy.data.objects['LidD_' + s].data.shape_keys.key_blocks['arch'].value = ad
def key(**k):
    kb = bpy.data.objects['Body'].data.shape_keys.key_blocks
    for n, v in k.items():
        if n + '_L' in kb:
            kb[n + '_L'].value = v; kb[n + '_R'].value = v
        else: kb[n].value = v
def look(yaw, pitch):
    for s in 'LR':
        pb['eye_' + s].rotation_euler = (D(pitch), 0, D(yaw))
P = {
 'neutral': lambda: (lids(44, -42), ),
 'wide': lambda: (lids(60, -54), key(browUp=1)),
 'sad': lambda: (lids(40, -40, -17), key(browSad=1.0), look(0, -14)),
 'happy': lambda: (lids(24, 24, -2, 'LR', 1.0, 1.0), key(cheek=1.0, browUp=.5)),
 'sleep': lambda: (lids(-20, -20, -6, 'LR', -0.9, -0.9), key(browSad=.2)),
 'squeeze': lambda: (lids(-2, -2, 8, 'LR', .2, .2), key(browDn=1, cheek=.5)),
 'smile': lambda: (lids(46, -14, -6, 'LR', .6, .5), key(cheek=1.0, browUp=.6)),
}
P[pose]()
if len(argv) > 6:
    pb['jaw'].rotation_euler.x = D(-float(argv[6]))
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (.32, .36, .45, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = .55
def area(loc, tgt, e, size, col):
    l = bpy.data.lights.new('a', 'AREA'); l.energy = e; l.size = size; l.color = col
    o = bpy.data.objects.new('a', l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o
area((-3, -4, 4.2), (0, 0, 1.1), 330, 1.8, (1, .93, .84))
area((4, -2, 2), (0, 0, 1), 60, 3, (.7, .82, 1))
area((1.8, 4, 3.4), (0, 0, 1.1), 380, 1.5, (.75, .86, 1))
bpy.ops.mesh.primitive_plane_add(size=40); g = bpy.context.object
gm, t = new_mat('g'); p = t.n('ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = (.55, .6, .68, 1)
p.inputs['Roughness'].default_value = .8
t.link(p, t.n('ShaderNodeOutputMaterial').inputs[0]); g.data.materials.append(gm)
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
V = {'front': ((0, -8.0, 1.15), (0, 0, 1.02), 85), 'q': ((-3.9, -6.6, 1.5), (0, 0, 1.02), 85), 'side': ((-8, -0.0, 1.2), (0, 0, 1.02), 85),
     'back': ((3, 7.2, 1.8), (0, 0, 1.0), 85), 'face': ((-0.9, -4.6, 1.55), (0, -.1, 1.42), 110), 'facef': ((0, -4.6, 1.5), (0, -.1, 1.42), 110),
     'eye': ((-0.2, -3.0, 1.5), (.12, -.3, 1.42), 160), 'beak': ((-1.35, -1.75, 1.45), (0, -.52, 1.31), 75), 'beakf': ((-0.25, -2.4, 1.25), (0, -.52, 1.31), 90), 'rim': ((1.6, -1.9, 1.35), (.22, -.45, 1.40), 95), 'rimb': ((-0.6, -2.3, 1.0), (-.2, -.45, 1.34), 110), 'feet': ((-1.0, -3.6, .7), (0, -.2, .15), 100), 'low': ((-1.6, -5, .35), (0, 0, 1.0), 60)}[view]
co.location = V[0]; co.rotation_euler = (Vector(V[1]) - Vector(V[0])).to_track_quat('-Z', 'Y').to_euler(); cam.lens = V[2]
sc.render.image_settings.file_format = 'PNG'
sc.render.filepath = out
import time; t0 = time.time()
bpy.ops.render.render(write_still=True)
print('RENDERED', view, pose, '%.1fs' % (time.time() - t0))
