"""KEEP WARM - shot assembly + animation.  blender -b -P film.py -- <shot>"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
from geo import sstep, lerp, unit
import world as W
from anim import *
from mathutils import Vector, Matrix

LEN = {1: 78, 2: 74, 3: 56, 4: 84, 5: 104, 6: 84}      # 480 frames = 20.0 s
OFF = {5: 6}
HEAD = 62.0
_h = math.radians(HEAD)
FWD = np.array([math.sin(_h), -math.cos(_h), 0.0])
LEFT = np.array([math.cos(_h), math.sin(_h), 0.0])
UP = np.array([0, 0, 1.0])
STAR_REST = np.array([0.0, 0.0, -0.085])
STAR_ROT = (-54.0, 9.0, HEAD - 8.0)
STAR_FLAT = np.array([0.0, 0.0, -0.118])
STAR_ROT_FLAT = (-88.0, 2.0, HEAD - 8.0)


def P3(u, l, z):
    return FWD * u + LEFT * l + UP * z


class Ctx: pass


def base(shot, hollow=1.0, prints=(), view=(0, 0, 0, 50, 0.5, 800, 520), ice=True, crumbs=True, snow_sss=True, sparkle=0.6, sss_r=1.15):
    reset()
    c = Ctx(); c.shot = shot; N = LEN[shot]; c.N = N
    sc = bpy.context.scene; c.sc = sc
    render_setup(sc, 1920, 804, 32)
    sc.frame_start = 1; sc.frame_end = N
    c.clip = Clip(N, OFF.get(shot, 0))
    env = bpy.data.collections.new('ENV'); sc.collection.children.link(env); c.env = env
    with bpy.data.libraries.load(BUILD + '/chick.blend') as (src, dst):
        dst.collections = ['CHICK']
    cc = dst.collections[0]; sc.collection.children.link(cc); c.cc = cc
    rig = bpy.data.objects['ChickRig']; body = bpy.data.objects['Body']
    furs = [o for o in cc.objects if o.type == 'CURVES']
    lids = {p + s: bpy.data.objects[f'Lid{p}_{s}'] for p in 'UD' for s in 'LR'}
    c.rig = rig; c.body = body
    c.ck = ChickCtl(c.clip, rig, body, furs, lids)
    c.snow = W.snow_mat(snow_sss, sparkle, sss_r)
    c.ground = W.build_ground(prints, c.snow, 0, env, hollow, view=view)
    print('ground verts', len(c.ground.data.vertices))
    if crumbs and hollow > 0:
        c.crumbs = W.build_crumbs(c.snow, env)
    if ice:
        im = W.ice_mat()
        lay = [(-8.5, 9.5, 2.6, 2.0, 1.5, .35, .25, .4, 1), (-5.0, 12.5, 3.0, 2.4, 2.5, -.35, -.40, 1.1, 2),
               (-12.0, 8.0, 3.2, 2.6, 2.3, .2, .55, 2.0, 7), (-1.6, 14.5, 2.2, 1.8, 1.1, .5, -.3, .2, 3),
               (-14.5, 13.0, 4.0, 3.2, 3.6, -.2, .40, .9, 4), (3.6, 13.0, 2.6, 2.1, 1.9, .4, .3, 2.2, 17),
               (-11.5, 2.5, 2.2, 1.9, 1.2, .25, -.45, 2.8, 5), (-14, -2.0, 2.8, 2.4, 2.1, -.3, .3, 1.6, 11)]
        c.ice = W.build_ice(env, lay, im)
    c.star, c.sl = W.build_star()
    c.sl.data.energy = 0
    # inner light : passes through the body skin (not the down) so the feathers glow from within
    l = c.sl.data.copy(); l.name = 'StarInner'
    c.si = bpy.data.objects.new('StarInner', l); bpy.data.collections['STAR'].objects.link(c.si); c.si.parent = None
    l.shadow_soft_size = 0.16
    bc = bpy.data.collections.new('BLOCK')
    bc.objects.link(body)
    for s in 'LR':
        bc.objects.link(bpy.data.objects['Flip_' + s])
    c.si.light_linking.blocker_collection = bc
    for co_ in bc.collection_objects:
        co_.light_linking.link_state = 'EXCLUDE'
    # eye light : only the corneas see it
    ec = bpy.data.collections.new('EYES')
    for s in 'LR': ec.objects.link(bpy.data.objects['Cornea_' + s])
    c.eyecoll = ec
    cam = bpy.data.cameras.new('Cam'); co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co
    cam.clip_start = 0.02; cam.clip_end = 3000; cam.sensor_width = 36
    c.cam = cam; c.co = co
    return c


def atmosphere(c, sigma, low, high, sun=(0, 0, 0), sundir=(0, 1, 0.3), glowpos=None, glow=None, clouds=0.35, campos=None, clear=None, start=4.0):
    """animate the analytic atmosphere on both the material group and the world"""
    k = c.clip
    W.apply_atmosphere()
    trees = [bpy.data.node_groups['ATMOS'], c.sc.world.node_tree]
    vec = lambda a: np.broadcast_to(np.asarray(a, float), (k.n, 3))
    sca = lambda a: np.broadcast_to(np.asarray(a, float), (k.n,))
    for nt in trees:
        bake(nt, 'nodes["SIGMA"].outputs[0].default_value', k.bf, sca(sigma))
        for nm, a in (('HAZE_LOW', low), ('HAZE_HIGH', high), ('HAZE_SUN', sun)):
            bake(nt, f'nodes["{nm}"].outputs[0].default_value', k.bf, vec(a))
        for j in range(3):
            nt.nodes['SUNDIR'].inputs[j].default_value = sundir[j]
        if glowpos is not None:
            for j in range(3):
                bake(nt, f'nodes["GLOWPOS"].inputs[{j}].default_value', k.bf, glowpos[:, j])
            bake(nt, 'nodes["GLOW"].outputs[0].default_value', k.bf, sca(glow))
    bake(trees[0], 'nodes["START"].outputs[0].default_value', k.bf, sca(start))
    nt = c.sc.world.node_tree
    for j in range(3):
        bake(nt, f'nodes["CAMPOS"].inputs[{j}].default_value', k.bf, campos[:, j])
    bake(nt, 'nodes["TIME"].outputs[0].default_value', k.bf, k.t)
    bake(nt, 'nodes["CLOUDS"].outputs[0].default_value', k.bf, sca(clouds))
    if clear is not None:
        bake(nt, 'nodes["CLEAR"].outputs[0].default_value', k.bf, sca(clear))


def eye_light(c, loc, target, e=40, size=0.9, color=(1, 1, 1)):
    o = W.add_light(c.env, 'AREA', 'EyeLight', loc, target, e, color, size=size)
    o.light_linking.receiver_collection = c.eyecoll
    return o


def camera(c, pos, tgt, lens, focus, fstop, roll=None):
    """pos,tgt: Nx3; lens: N; focus: Nx3 world focus points"""
    k = c.clip
    c.co.rotation_mode = 'QUATERNION'
    qs = np.zeros((k.n, 4)); prev = None; fd = np.zeros(k.n)
    for i in range(k.n):
        d = Vector(tgt[i]) - Vector(pos[i])
        q = d.to_track_quat('-Z', 'Y')
        if roll is not None:
            q = q @ Quaternion((0, 0, 1), math.radians(roll[i]))
        if prev is not None and prev.dot(q) < 0: q.negate()
        prev = q; qs[i] = q
        dn = d.normalized()
        fd[i] = max(0.1, (Vector(focus[i]) - Vector(pos[i])).dot(dn))
    bake(c.co, 'location', k.bf, pos); bake(c.co, 'rotation_quaternion', k.bf, qs)
    bake(c.cam, 'lens', k.bf, np.broadcast_to(lens, (k.n,)))
    c.cam.dof.use_dof = True
    c.cam.dof.aperture_blades = 0
    bake(c.cam.dof.id_data, 'dof.focus_distance', k.bf, fd)
    bake(c.cam.dof.id_data, 'dof.aperture_fstop', k.bf, np.broadcast_to(fstop, (k.n,)))


def star_anim(c, pos, rot, glow, scale=None, curl=None, swirl=None, droop=None, e_out=22.0, w_in=None, tspeed=1.0):
    k = c.clip; s = c.star
    bake(s, 'location', k.bf, pos)
    bake(s, 'rotation_euler', k.bf, np.radians(rot))
    if scale is None: scale = np.ones((k.n, 3))
    bake(s, 'scale', k.bf, scale)
    bake(s, '["glow"]', k.bf, glow)
    bake(s, '["stime"]', k.bf, k.t * tspeed)
    for n, a in (('curl', curl), ('swirl', swirl), ('droop', droop)):
        if a is not None: bake(s.data.shape_keys, f'key_blocks["{n}"].value', k.bf, a)
    wi = np.zeros(k.n) if w_in is None else w_in
    bake(c.sl.data, 'energy', k.bf, e_out * glow * (1 - wi))
    bake(c.si.data, 'energy', k.bf, e_out * glow * wi * 0.85)
    bake(c.sl.data, 'energy', k.bf, e_out * glow * (1 - 0.35 * wi))
    ip = pos + np.array([0, 0, 1.0]) * (0.33 * wi)[:, None]
    bake(c.si, 'location', k.bf, ip)


def flakes(c, name, n, bmin, bmax, r0, r1, vel, turb, seed=1):
    k = c.clip
    o = W.build_snowfall(c.env, n, bmin, bmax, r0, r1, seed, name)
    ids = o['ids'].to_dict()
    off = np.cumsum(vel, 0) / 24.0
    off -= off[PAD]
    for j, nm in enumerate(('OffX', 'OffY', 'OffZ')):
        bake(o, f'modifiers["gn"]["{ids[nm]}"]', k.bf, off[:, j])
    bake(o, f'modifiers["gn"]["{ids["Turb"]}"]', k.bf, np.broadcast_to(turb, (k.n,)))
    bake(o, f'modifiers["gn"]["{ids["Time"]}"]', k.bf, k.t)
    return o


def gz(x, y, hollow=1.0):
    return W.height(np.asarray(x, float), np.asarray(y, float), (), False, hollow)


def plant_feet(c, root, heading, lat=0.205, ground=None, splay=0.0, sink=0.013):
    k, ck = c.clip, c.ck; ck.feet = {}
    h = math.radians(heading)
    for sn, sg in (('L', 1), ('R', -1)):
        lx, ly = sg * lat, -0.06
        x = root[0] + lx * math.cos(h) - ly * math.sin(h); y = root[1] + lx * math.sin(h) + ly * math.cos(h)
        # rest on the highest snow under the sole so nothing hovers
        gx = x + np.array([0, .08, -.08, 0, 0]); gy = y + np.array([0, 0, 0, .10, -.10])
        z = float(np.mean(ground(gx, gy))) - sink
        ck.feet[sn] = (np.tile([x, y, z], (k.n, 1)), k.const(heading + sg * splay), k.const(0))


def _mesh_world(ob, dg):
    e = ob.evaluated_get(dg); me = e.to_mesh()
    a = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', a); a = a.reshape(-1, 3)
    M = np.array(e.matrix_world); P = [tuple(p.vertices) for p in me.polygons]
    e.to_mesh_clear()
    return a @ M[:3, :3].T + M[:3, 3], P


def inside(bt, p):
    """parity test, robust to carved sockets"""
    n = 0; o = Vector(p); d = Vector((0.013, 0.021, 1.0)).normalized()
    for _ in range(40):
        h = bt.ray_cast(o, d)
        if h[0] is None: break
        n += 1; o = h[0] + d * 1e-5
    return n % 2 == 1


def resolve_flippers(c, margin=0.020, iters=4):
    """open the flippers per frame until they clear the deforming body (measured on real geometry)"""
    from mathutils.bvhtree import BVHTree
    k, ck = c.clip, c.ck
    hid = [(o, o.hide_viewport) for o in c.cc.objects if o.type == 'CURVES']
    for o, _ in hid: o.hide_viewport = True
    sel = {}
    for sn in 'LR':
        me = bpy.data.objects['Flip_' + sn].data
        z = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', z)
        sel[sn] = np.nonzero(z.reshape(-1, 3)[:, 2] < 0.74)[0][::6]
    for it in range(iters):
        need = {'L': np.zeros(k.n), 'R': np.zeros(k.n)}
        for i, fr in enumerate(k.bf):
            c.sc.frame_set(int(fr)); dg = bpy.context.evaluated_depsgraph_get()
            B, pol = _mesh_world(bpy.data.objects['Body'], dg)
            bt = BVHTree.FromPolygons([Vector(v) for v in B], pol)
            for sn in 'LR':
                F, _ = _mesh_world(bpy.data.objects['Flip_' + sn], dg)
                m = -9
                for p in F[sel[sn]]:
                    q = bt.find_nearest(Vector(p))
                    dd = q[3] if inside(bt, p) else -q[3]
                    m = max(m, dd)
                need[sn][i] = max(0.0, m + margin)
        worst = max(need['L'].max(), need['R'].max())
        print('   flipper solve it', it, 'worst need %.3f' % worst)
        if worst < 0.004: break
        for sn in 'LR':
            a = np.degrees(need[sn] / 0.42) * 1.15
            # dilate then smooth so the correction eases in ahead of the contact
            d = a.copy()
            for _ in range(3): d = np.maximum(d, np.maximum(np.roll(d, 1), np.roll(d, -1)))
            ck.ch['abd' + sn] = ck.ch['abd' + sn] + smooth(d, 3)
        ck.bake_all()
    for o, h in hid: o.hide_viewport = h


def bone_tip(c, obname, frame, pick):
    c.sc.frame_set(int(math.floor(frame)), subframe=frame - math.floor(frame))
    dg = bpy.context.evaluated_depsgraph_get()
    V, _ = _mesh_world(bpy.data.objects[obname], dg)
    me = bpy.data.objects[obname].data
    a = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', a)
    return V[pick(a.reshape(-1, 3))]


def eye_mid(c):
    """world-space midpoint of the two eyes for every baked frame (real FK)"""
    k = c.clip; E = np.zeros((k.n, 3))
    for i, fr in enumerate(k.bf):
        c.sc.frame_set(int(fr))
        Mh = c.rig.matrix_world @ c.rig.pose.bones['head'].matrix @ c.rig.data.bones['head'].matrix_local.inverted()
        E[i] = Mh @ ((c.rig.data.bones['eye_L'].head_local + c.rig.data.bones['eye_R'].head_local) / 2 + Vector((0, -0.16, 0)))
    return E


def follow_through(c, strength=1.0):
    """tuft + flippers lag behind the head / body"""
    k, ck = c.clip, c.ck
    h = np.radians(ck.ch['heading'])
    # head tip motion estimate in rig space
    tipx = (ck.roll + ck.croll + ck.hroll) * 0.030 + ck.swayx * 1.0
    tipy = -(ck.lean + ck.clean + ck.hpitch) * 0.030 + ck.swayy
    tipz = ck.bob * 1.6 + (ck.squash - 1) * 2.0
    yaw = (ck.twist + ck.ctwist + ck.hyaw)
    rx = ck.rootx * np.cos(h) + ck.rooty * np.sin(h); ry = -ck.rootx * np.sin(h) + ck.rooty * np.cos(h)
    X = np.stack([tipx + rx * 0.6 + yaw * 0.006, tipy + ry * 0.6, tipz], -1)
    S = k.spring(X, 3.3, 0.22)
    lag = (S - X) * 0.75 * strength
    lag = np.clip(lag, -0.22, 0.22)
    ck.add(tx=lag[:, 0], ty=lag[:, 1], tz=lag[:, 2] * 0.8)
    return lag


# ============================================================================ SHOT 5 : the glow
def shot5():
    az0 = math.radians(HEAD - 42)
    c = base(5, view=(7.6 * math.sin(az0), -7.6 * math.cos(az0), HEAD - 42 + 180, 34, 1.2, 760, 430), crumbs=False)
    k, ck = c.clip, c.ck
    K = k.c
    # ---- star
    beats = [(10, 0.10), (24, 0.26), (37, 0.42), (49, 0.45)]
    glow = K((1, 0.0), (9, 0.0), (22, 0.015), (36, 0.07), (47, 0.22), (60, 0.78), (72, 1.0), (110, 1.0)) + k.pulse(beats)
    glow += k.pulse([(88, 0.18)], 1.6)
    camaz = HEAD - 42
    az_ = math.radians(camaz); cr_ = np.array([math.cos(az_), math.sin(az_), 0.0])
    LEAN = 38.0
    arm = -math.sin(math.radians(LEAN)) * cr_ + math.cos(math.radians(LEAN)) * UP     # direction of the arm that boops

    def star_path(tip):
        boop = tip - arm * 0.1965
        back = boop + cr_ * 0.17 - UP * 0.07 - FWD * 0.02
        p = k.v((1, STAR_FLAT), (49, STAR_FLAT), (54, P3(0.07, 0, -0.095)), (59, P3(0.36, 0.0, 0.015)), (64, P3(0.80, -0.02, 0.17)), (70, P3(1.14, -0.10, 0.52)),
                (77, P3(1.12, 0.00, 0.92)), (81.5, back + UP * 0.06), (85.0, back), (88.2, boop), (89.0, boop), (93.5, P3(1.06, 0.0, 1.05)),
                (99, P3(1.10, 0.03, 1.20)), (105, P3(1.08, 0.0, 1.15)), (110, P3(1.07, 0.0, 1.18)))
        q = smooth(p, 1)
        wl = np.exp(-((k.f - 88.5) / 1.6) ** 2)[:, None]           # exact at the instant of contact
        return q * (1 - wl) + p * wl
    tip = P3(0.685, 0, 1.285)
    pos = star_path(tip)
    bobw = K((70, 0), (84, 1), (86, 0), (90, 0), (97, 1), (110, 1))
    pos[:, 2] += bobw * 0.012 * np.sin(k.t * 2 * math.pi * 1.2)
    # orientation: lying -> upright facing camera with a happy spin
    rx = K((50, STAR_ROT_FLAT[0]), (59, -72), (70, -14), (80, 0), (110, 0))
    rz = K((50, STAR_ROT_FLAT[2]), (70, camaz), (110, camaz))
    spin = K((54, 0), (60, 10), (80, 362), (85, 336), (88.2, 360 - LEAN), (89, 360 - LEAN), (94, 374), (98.5, 342), (103, 376), (107, 352), (110, 362))
    ry = K((50, STAR_ROT_FLAT[1]), (70, 0), (110, 0)) + spin
    rot = np.stack([rx, ry, rz], -1)
    vz = np.gradient(pos[:, 2]) * 24
    st = 1 + np.clip(vz, -2, 2) * 0.07
    st = k.spring(st, 4.5, 0.35) * (1 + 0.05 * k.pulse(beats, 1.0) / 0.45) * K((84, 1.0), (87.4, 1.0), (88.6, 1.0), (90, 0.90), (93, 1.05), (96, 1.0))
    scl = np.stack([1 / np.sqrt(st), 1 / np.sqrt(st), st], -1)
    curl = K((1, 0.1), (58, 0.1), (70, -0.15), (80, 0.0), (110, 0.0))
    swirl = -k.spring(np.gradient(np.radians(spin)) * 1.6, 3.0, 0.4) * 1.1
    w_in = K((56, 1.0), (64, 0.0))
    star_anim(c, pos, rot, glow, scl, curl, np.clip(swirl, -0.9, 0.9), None, e_out=30.0, w_in=w_in)
    # ---- wind dies as the star wakes
    storm = K((1, 1.0), (44, 0.85), (74, 0.0), (110, 0.0))
    # ---- chick
    ck.set(heading=HEAD)
    ck.set(rootz=0.0)
    sit = K((1, 1.0), (46, 1.0), (50, 1.06), (62, 0.30), (70, 0.10), (84, 0.14), (110, 0.12))
    thump = k.spring(k.pulse([(10, 0.15), (24, 0.5), (37, 0.8), (49, 0.9)]), 5, 0.5)
    ck.set(sit=sit, bob=sit * -0.066 + K((50, 0), (58, 0.075), (64, 0.070), (72, 0.0), (84, 0)) + K((84, 0), (86.5, 0.008), (90, -0.020), (95, 0.022), (100, -0.010), (105, 0.010), (112, 0)),
           puff=K((1, 1.0), (50, 1.0), (70, 0.4), (110, 0.4)), furpuff=K((1, 0.030), (50, 0.032), (66, 0.008), (110, 0.006)),
           inhale=0.35 * np.sin(k.t * 2 * math.pi * 0.62) * K((1, 1), (52, 1), (60, 0.4), (110, 0.5)) + K((48, 0), (55, 1.0), (66, 0.2), (110, 0.0)) + 0.35 * thump,
           squash=K((1, 1.0), (46, 1.0), (50, 0.975), (60, 1.035), (68, 0.992), (74, 1.0), (84, 1.0), (86.5, 1.010), (90, 0.966), (95, 1.022), (100, 0.986), (105, 1.008), (112, 1.0)))
    ck.set(lean=K((1, 7), (40, 7), (48, 10), (60, -4), (70, -1), (83, -1.5), (88, -5), (94, 1), (110, 1)),
           clean=K((1, 4), (48, 6), (62, -2), (72, 2), (84, 1), (89, -3), (95, 2), (110, 2)),
           hpitch=K((1, 21), (23, 21), (27, 18), (33, 20), (44, 28), (50, 29), (58, 20), (64, 25), (76, 17), (83, 15), (87.5, 9), (90, 8), (95, 3), (110, 5)),
           hroll=K((1, -4), (24, -4), (28, -2), (38, -6), (52, 0), (66, 4), (80, -3), (90, 1), (97, 9), (110, 7)),
           hyaw=K((1, 2), (40, 2), (60, 0), (72, 5), (86, 1), (110, 2)),
           roll=K((90, 0), (97, 2.5), (110, 1.5)))
    # lids : one sleepy eye, then both
    closedR = K((1, 1.0), (28, 1.0), (33, 0.46), (36, 0.52), (39.5, 0.0), (110, 0.0))
    closedL = K((1, 1.0), (36, 1.0), (41, 0.0), (110, 0.0))
    joy = K((89, 0), (94.5, 1), (110, 1))
    lU0 = K((38, 34), (48, 42), (56, 57), (70, 52), (84, 50), (88, 57), (90, 40), (94.5, 23), (110, 23))
    lD0 = K((38, -36), (56, -46), (84, -42), (90, -20), (94.5, 23), (110, 23))
    ck.set(lidU=lU0, lidD=lD0,
           arcU=K((50, 0.55), (89, 0.55), (94.5, 1.05), (110, 1.05)), arcD=K((50, -0.55), (86, -0.55), (94.5, 1.05), (110, 1.05)),
           lroll=K((1, -8), (50, -10), (60, -7), (86, -7), (95, -3), (110, -3)))
    c.closed = (closedL, closedR)
    ck.set(sad=K((1, 0.45), (30, 0.4), (50, 0.5), (60, 0.15), (70, 0.0), (110, 0.0)),
           up=K((38, 0), (50, 0.4), (58, 1.0), (72, 0.8), (84, 0.7), (88, 1.1), (96, 0.6), (110, 0.6)),
           cheek=K((60, 0.0), (74, 0.35), (84, 0.45), (90, 0.5), (95, 0.9), (110, 0.9)), squint=K((88, 0.0), (95, 1.0), (110, 0.95)),
           jaw=K((46, 0), (54, 9), (62, 6), (72, 3), (80, 2), (87, 0.5), (91, 3), (96, 15), (103, 11), (110, 13)))
    flap = K((88, 0), (94, 1), (107, 1), (112, 0.6)) * (24 + 13 * np.sin(2 * math.pi * 2.6 * k.t))
    ab = K((1, -4), (44, -4), (58, 22), (70, 10), (84, 9), (90, 12), (112, 12)) + flap
    ck.set(abdL=k.delay(ab, 1.0), abdR=ab,
           fwdL=K((1, 12), (48, 12), (62, 22), (84, 14), (96, 4), (110, 4)), fwdR=K((1, 12), (48, 12), (62, 20), (84, 14), (96, 4), (110, 4)))
    for s_ in 'LR':
        a = ck.ch['abd' + s_]
        ck.ch['curl' + s_] = (k.spring(a, 3.2, 0.35) - a) * 1.3 + K((1, -10), (50, -10), (64, 4), (110, 4))
    ck.set(windx=storm * -0.050, windy=storm * -0.012, windz=0.0, flutter=0.018 + 0.060 * storm)
    ck.add(tx=storm * -0.07 * (0.7 + 0.5 * np.sin(k.t * 9)), ty=storm * 0.05)
    # planted feet, straddling the hollow
    ck.feet = {}
    for sn, sg in (('L', 1), ('R', -1)):
        p = P3(0.06, sg * 0.37, 0)
        z = float(gz([p[0]], [p[1]])[0]) - 0.012
        ck.feet[sn] = (np.tile([p[0], p[1], z], (k.n, 1)), k.const(HEAD + sg * 14), k.const(0))
    follow_through(c)

    # per-eye closing on top of shared lids
    def post(ck_):
        pass
    U0, D0 = ck.ch['lidU'].copy(), ck.ch['lidD'].copy()
    ck.lid_close = {'L': closedL, 'R': closedR}
    ck.bake_all()
    tipw = bone_tip(c, 'BeakU', 88.2 - OFF[5], lambda v: int(np.argmin(v[:, 1])))
    print('   beak tip at boop', np.round(tipw, 4))
    pos = star_path(tipw)
    pos[:, 2] += bobw * 0.012 * np.sin(k.t * 2 * math.pi * 1.2)
    star_anim(c, pos, rot, glow, scl, curl, np.clip(swirl, -0.9, 0.9), None, e_out=30.0, w_in=w_in)
    ck.aim_eyes(pos, weight=K((30, 0.0), (38, 1.0), (110, 1.0)), conv=K((60, 0.2), (80, 0.3), (87, 1.0), (91, 0.8), (110, 0.3)), maxyaw=5, maxpitch=14, bias=-8, maxconv=K((78, 1.5), (87, 9.0), (90, 8.0), (95, 2.0)))

    # ---- camera : low & wide on the glow -> rises with the star into the faces
    az = math.radians(camaz)
    cd = np.array([math.sin(az), -math.cos(az), 0]); cr = np.array([math.cos(az), math.sin(az), 0])
    dist = smooth(K((1, 7.75), (50, 7.45), (88, 5.05), (110, 4.80)), 8)
    cz = smooth(K((1, 0.66), (56, 0.70), (88, 1.16), (110, 1.20)), 8)
    tz = smooth(K((1, 0.93), (58, 0.93), (88, 1.26), (110, 1.30)), 8)
    tr = smooth(K((1, 0.46), (50, 0.46), (88, 0.42), (110, 0.42)), 8)
    campos = cd[None] * dist[:, None] + cr[None] * tr[:, None] * 0.6 + UP[None] * cz[:, None]
    tgt = cr[None] * tr[:, None] + UP[None] * tz[:, None]
    foc = k.v((1, P3(0.42, -0.1, 1.2)), (56, P3(0.42, -0.1, 1.2)), (110, P3(0.46, -0.1, 1.35)))
    camera(c, campos, tgt, k.const(50), foc, k.const(0.42))

    # ---- light
    W.set_world(c.sc, (0.070, 0.112, 0.175), (0.022, 0.036, 0.074), 1.0)
    bake(c.sc.world.node_tree, 'nodes["BG"].inputs[1].default_value', k.bf, K((1, 0.70), (50, 0.66), (80, 0.62), (110, 0.62)))
    back = -cd * 5 - cr * 4
    sun = W.add_light(c.env, 'SUN', 'Moon', tuple(-cd * 5 - cr * 5.5 + UP * 5.2), (0, 0, 0), 1.05, (0.52, 0.73, 1.0), angle=0.18)
    W.add_light(c.env, 'AREA', 'Rim', back + UP * 4.6, (0, 0, 1.2), 190, (0.50, 0.74, 1.0), size=2.2)
    W.add_light(c.env, 'AREA', 'RimR', -cd * 4.5 + cr * 4.4 + UP * 3.0, (0, 0, 1.1), 85, (0.42, 0.74, 1.0), size=2.0)
    ea = math.radians(camaz + 47)
    eye_light(c, np.array([math.sin(ea), -math.cos(ea), 0]) * 5 + UP * 4.0, tuple(P3(0.3, 0, 1.45)), 75, 1.3, (0.90, 0.95, 1.0))
    e_glow = glow * (1 - 0.8 * w_in)
    atmosphere(c, K((1, 0.050), (50, 0.050), (92, 0.030), (110, 0.030)), (0.052, 0.090, 0.148), (0.021, 0.037, 0.076),
               sun=(0.05, 0.08, 0.115), sundir=tuple(-cd * 5 - cr * 5.5 + UP * 2.6), glowpos=pos, glow=0.95 * e_glow, clouds=0.40, campos=campos, start=dist + 0.2)
    rays = W.build_rays(c.env, 2.5)
    rays.rotation_mode = 'QUATERNION'
    bake(rays, 'location', k.bf, pos + (pos - campos) / np.linalg.norm(pos - campos, axis=1, keepdims=True) * 0.03)
    bake(rays, 'rotation_quaternion', k.bf, np.array([tuple((Vector(campos[i]) - Vector(pos[i])).to_track_quat('Z', 'Y')) for i in range(k.n)]))
    bake(rays, '["amp"]', k.bf, 0.085 * np.clip(e_glow - 0.2, 0, 2)); bake(rays, '["stime"]', k.bf, k.t)
    # ---- snow
    vel = np.stack([storm * -5.2 - 0.12, storm * -1.1 - 0.05, -0.34 - storm * 0.85], -1)
    flakes(c, 'FlakesA', 6500, (-6.5, -7.5, -0.1), (6.5, 6.0, 4.6), 0.0055, 0.0135, vel, 0.05, 1)
    vel2 = np.stack([storm * -6.8 - 0.1, storm * -1.5, -0.2 - storm * 0.3], -1)
    flakes(c, 'Drift', 5000, (-6, -6, -0.12), (6, 5, 0.42), 0.0030, 0.0062, vel2, 0.03, 2)
    return c


def storm_fur(c, amt=1.0, gust=None, wx=-0.055, wy=-0.014):
    k, ck = c.clip, c.ck
    g = (0.85 + 0.28 * np.sin(k.t * 3.1 + 0.6) + 0.14 * np.sin(k.t * 7.3)) if gust is None else gust
    g = g * amt
    ck.set(windx=wx * g, windy=wy * g, flutter=0.018 + 0.062 * amt)
    h = np.radians(ck.ch['heading'])
    tw = -0.085 * g * (1 + 0.28 * np.sin(k.t * 11.0)); tz = -0.02 * g * np.sin(k.t * 8.2)
    ck.add(tx=tw * np.cos(h), ty=-tw * np.sin(h), tz=tz)


def breathing(c, hz=0.8, amp=0.35):
    c.ck.add(inhale=amp * np.sin(c.clip.t * 2 * math.pi * hz))


# ============================================================================ SHOT 1 : alone
def shot1():
    W.MOUNDS[:] = [(4.5, 1.5, 2.3, 1.0, 0.62), (7.6, 0.4, 1.8, 0.9, 0.30), (-7.5, 3.6, 2.8, 1.2, 0.40), (-3.2, -6.9, 3.4, 0.9, 0.16)]
    H1 = 70.0
    h = math.radians(H1)
    fwd = np.array([math.sin(h), -math.cos(h)]); side = np.array([math.cos(h), math.sin(h)])
    start = np.array([-2.55, 0.25])
    prints = []
    for i in range(13):
        p = start - fwd * (0.16 + i * 0.36) + side * (0.205 if i % 2 else -0.205) + np.array([0, 0.02 * i * math.sin(i * 0.9)])
        prints.append((p[0], p[1], math.atan2(fwd[1], fwd[0])))
    c = base(1, hollow=0.0, prints=prints, view=(0.6, -13.4, 180, 34, 2.0, 800, 520), crumbs=False, ice=False, snow_sss=False, sparkle=0.5)
    im = W.ice_mat()
    W.build_ice(c.env, [(-9.2, 8.5, 2.8, 2.2, 1.9, .35, .25, .4, 1), (-13.5, 12.0, 3.4, 2.8, 3.8, -.30, -.45, 1.1, 2), (9.6, 7.5, 2.7, 2.2, 2.3, .42, -.35, 2.2, 9),
                        (14.0, 12.0, 4.2, 3.4, 4.6, -.2, .42, .9, 4), (6.3, 13.0, 2.2, 1.8, 1.3, .5, -.3, .2, 3), (-4.2, 16.0, 2.4, 2.0, 1.4, .2, .5, 2.6, 7), (-6.4, 11.0, 1.5, 1.2, 0.8, .6, -.2, 1.6, 5)], im)
    k, ck = c.clip, c.ck; K = k.c
    # ---- trudge into the wind : three heavy steps
    g0 = lambda x, y: W.height(np.asarray(x, float), np.asarray(y, float), (), False, 0.0)
    wk = walk(k, start, H1, 0.66, -9, 4, 11, lift=0.080, ground=g0, roll=5.5, sink=0.018)
    ck.set(heading=H1, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=g0(wk['root'][:, 0], wk['root'][:, 1]))
    ck.feet = wk['feet']
    ck.set(roll=wk['roll'], twist=wk['twist'] * 0.7)
    shiver = np.sin(2 * math.pi * 6.0 * k.t) * K((6, 0), (12, 1), (20, 1), (27, 0), (78, 0)) * 0.9
    ck.set(bob=wk['bob'] - 0.030 * K((1, 1), (46, 1), (54, 0), (56.5, 0.15), (59.5, 1.5), (65, -0.5), (71, 0.0), (78, 0)),
           squash=wk['squash'] * K((1, 0.975), (44, 0.97), (53, 1.02), (56.5, 1.01), (59.5, 0.925), (65, 1.045), (71, 0.995), (78, 1.0)),
           sit=K((1, 0.22), (40, 0.30), (52, 0.05), (59.5, 0.35), (65, 0.0), (78, 0.04)),
           lean=K((1, 14), (14, 16), (26, 13), (36, 17), (43, 15), (53, 1), (56, 2), (60, -9), (67, -3), (78, 1)) + 1.4 * np.sin(k.t * 3.1),
           clean=K((1, 6), (40, 8), (53, -1), (60, -5), (70, 1), (78, 2)),
           hpitch=K((1, 15), (36, 19), (41, 18), (49, -17), (53, -15), (57, 2), (61, -6), (69, 4), (78, 3)),
           hyaw=K((1, -6), (40, -8), (47, -20), (50, -16), (57, 2), (62, 6), (78, 3)),
           hroll=K((1, 3), (40, 3), (50, -6), (58, 4), (70, 2), (78, 5)) + shiver,
           ctwist=K((1, 0), (48, -6), (59, 9), (78, 8)),
           croll=shiver * 0.5)
    sq = K((1, 1), (40, 1), (46.5, 0), (78, 0))
    ck.set(lidU=K((1, 2), (40, 2), (47, 54), (56, 56), (59, 30), (63, 60), (78, 56)), lidD=K((1, -2), (40, -2), (47, -48), (59, -26), (63, -52), (78, -48)),
           arcU=K((1, 0.25), (40, 0.25), (47, 0.55)), arcD=K((1, 0.25), (40, 0.25), (47, -0.55)),
           lroll=K((1, 4), (40, 4), (47, -7)), dn=0.9 * sq, cheek=0.5 * sq, sad=K((1, 0.3), (46, 0.2), (78, 0.35)),
           up=K((40, 0), (48, 1.0), (59, 0.2), (64, 1.1), (78, 0.9)), jaw=K((44, 0), (51, 7), (58, 2), (64, 10), (78, 5)),
           epitch=K((44, 0), (49, 12), (56, 0), (78, -2)), eyaw=K((44, 0), (47, -16), (56, 14), (78, 8)),
           furpuff=K((1, 0.012), (59, 0.012), (64, 0.034), (78, 0.02)))
    ab = K((1, -5), (44, -5), (53, 6), (58, 2), (62.5, 34), (70, 12), (78, 10))
    ck.set(abdL=ab, abdR=k.delay(ab, 1.2), fwdL=K((1, 10), (50, 12), (62, -6), (78, 4)), fwdR=K((1, 10), (50, 12), (62, -6), (78, 4)), curlL=K((1, -9), (50, -9), (63, 8), (78, 0)), curlR=K((1, -9), (50, -9), (63, 8), (78, 0)))
    gust = K((1, 0.9), (20, 1.05), (36, 1.55), (44, 1.3), (60, 0.9), (78, 1.05)) + 0.15 * np.sin(k.t * 7)
    storm_fur(c, 1.0, gust)
    breathing(c, 1.1, 0.25)
    follow_through(c)
    ck.bake_all()
    # ---- falling star
    A = np.array([-13.5, 13.0, 9.6]); B = np.array([4.75, 3.3, 0.05])
    u = np.clip((k.f - 37.0) / (56.6 - 37.0), 0, 1) ** 1.10
    pos = A[None] + (B - A)[None] * u[:, None]
    pos[:, 2] += 1.2 * np.sin(np.pi * u)
    vel = np.gradient(pos, axis=0)
    fly = (k.f >= 37) & (k.f <= 56.8)
    on = K((37, 0), (40, 1), (56.4, 1), (57.2, 1.0), (61, 0.55), (67, 0.32), (78, 0.24))
    glow = np.where(k.f < 37.1, 0, on) + k.pulse([(70, 0.16)])
    flash = K((55.8, 0), (57.4, 1), (61, 0.42), (70, 0))
    ang = np.stack([k.f * 17, k.f * 23, k.f * 11], -1)
    scl = np.repeat((1.35 * np.ones(k.n))[:, None], 3, 1)
    star_anim(c, pos, ang, np.clip(glow, 0, 1.2), scl, e_out=0.0)
    bake(c.sl.data, 'energy', k.bf, np.where(k.f < 37.1, 0, 620 * on * fly + (1500 * flash + 150 * glow) * (k.f > 56.0)))
    tr = W.build_trail(c.env, 6.5, 0.20)
    tr.rotation_mode = 'QUATERNION'
    d = Vector((A - B)).normalized()
    qs = np.zeros((k.n, 4))
    for i in range(k.n):
        v = Vector(-vel[i]) if np.linalg.norm(vel[i]) > 1e-4 else d
        qs[i] = v.to_track_quat('Y', 'Z')
    bake(tr, 'location', k.bf, pos); bake(tr, 'rotation_quaternion', k.bf, qs)
    grow = np.clip((k.f - 37) / 5, 0, 1) * np.clip((57.2 - k.f) / 1.6, 0, 1)
    bake(tr, 'scale', k.bf, np.stack([np.maximum(grow, 0.001)] * 3, -1)); bake(tr, '["amp"]', k.bf, grow)
    W.build_burst(c.env, k, (4.75, 2.6, 0.45), 56.4, n=2800, speed=4.0, wind=(-2.0, -0.3, 0))
    W.build_puff(c.env, k, (4.75, 2.5, 0.62), 56.3, amp=0.30)
    # ---- camera : slow push
    cp = k.v((1, (0.55, -14.2, 0.86)), (78, (0.35, -12.5, 0.90)))
    e = sstep(-8, 92, k.f)[:, None]
    cp = np.array([0.60, -14.3, 0.86]) * (1 - e) + np.array([0.35, -12.3, 0.92]) * e
    tg = np.array([0.95, 0, 2.02]) * (1 - e) + np.array([0.95, 0, 1.86]) * e
    foc = np.stack([ck.rootx, ck.rooty - 0.4, np.full(k.n, 1.2)], -1)
    camera(c, cp, tg, k.const(36), foc, k.const(0.55))
    # ---- light
    W.set_world(c.sc, (0.078, 0.122, 0.185), (0.030, 0.050, 0.095), 1.0)
    sd = np.array([4.5, 9.0, 5.2])
    W.add_light(c.env, 'SUN', 'Moon', tuple(sd), (0, 0, 0), 1.05, (0.55, 0.75, 1.0), angle=0.20)
    W.add_light(c.env, 'AREA', 'Rim', (-0.2, 5.0, 4.6), (-2.1, 0, 1.2), 420, (0.50, 0.74, 1.0), size=2.0)
    W.add_light(c.env, 'AREA', 'Fill', (-5.5, -7.0, 4.0), (-2, 0, 1.0), 120, (0.50, 0.68, 1.0), size=4.0)
    eye_light(c, (2.5, -9, 5.5), (-2, -0.3, 1.45), 320, 1.8)
    atmosphere(c, 0.046, (0.054, 0.092, 0.150), (0.018, 0.033, 0.070), sun=(0.060, 0.095, 0.140), sundir=tuple(sd * np.array([1, 1, 0.75])),
               glowpos=pos + np.array([0, 0, 1.0]) * (0.75 * (k.f > 56.5))[:, None], glow=np.where(k.f < 37.1, 0, 2.6 * on * fly + (6.0 * flash + 3.2 * glow) * (k.f > 56.0)), clouds=0.62, campos=cp, start=np.full(k.n, 11.0))
    sh = W.build_shafts(c.env, [(1.0, 17, 3.2, 15, 15, 0.040, 1), (5.0, 18, 2.2, 16, 16, 0.050, 2), (-3.4, 19, 2.6, 16, 13, 0.034, 3), (8.2, 16, 3.6, 15, 18, 0.042, 4), (-8.5, 20, 3.4, 17, 11, 0.028, 5)])
    for o in sh:
        bake(o, '["stime"]', k.bf, k.t); bake(o, '["amp"]', k.bf, k.const(1.0))
    vel = np.stack([-6.4 * gust, -1.3 * gust, -1.15 + 0 * gust], -1)
    flakes(c, 'FlakesA', 9000, (-9, -12.8, -0.1), (9.5, 7, 6.0), 0.0085, 0.021, vel, 0.07, 1)
    flakes(c, 'Drift', 9000, (-9, -9, -0.1), (9.5, 4, 0.55), 0.0055, 0.0115, vel * np.array([1.35, 1.35, 0.25]), 0.04, 2)
    return c


# ============================================================================ SHOT 2 : found
def shot2():
    u0, u1 = -2.45, -1.02
    prints = []
    for i in range(12):
        p = P3(u0 - 0.20 - i * 0.24, 0.205 if i % 2 else -0.205, 0)
        prints.append((p[0], p[1], math.atan2(FWD[1], FWD[0])))
    vp = P3(3.0, -0.4, 0)
    c = base(2, prints=prints, view=(vp[0], vp[1], HEAD, 38, 0.55, 860, 620), sparkle=0.9, sss_r=1.35)
    k, ck = c.clip, c.ck; K = k.c
    beats = [(5, 0.42), (24, 0.36), (43, 0.30), (62, 0.24)]
    glow = K((1, 0.15), (40, 0.12), (74, 0.075)) + k.pulse(beats, 1.5)
    th = k.spring(k.pulse(beats, 1.0), 5, 0.45)
    st = 1 + 0.10 * th
    pos = np.tile(STAR_REST, (k.n, 1)); pos[:, 2] += 0.010 * th
    rot = np.tile(np.array(STAR_ROT), (k.n, 1)); rot[:, 1] += k.drift(1.2, 0.5, 3)
    star_anim(c, pos, rot, glow, np.stack([st, st, st], -1), curl=0.35 + 0.35 * K((1, 0), (74, 1)) - 0.5 * th, droop=0.5 - 0.4 * th, e_out=20.0)
    ground = lambda x, y: gz(x, y)
    wk = walk(k, P3(u0, 0, 0)[:2], HEAD, u1 - u0, 6, 7, 5.4, ground=ground, roll=8.5)
    ck.set(heading=HEAD, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=ground(wk['root'][:, 0], wk['root'][:, 1]) * 0.5)
    ck.feet = wk['feet']
    ck.set(roll=wk['roll'] + K((44, 0), (56, 0), (64, 3.5), (74, 3.5)), twist=wk['twist'], squash=wk['squash'] * K((42, 1.0), (46.5, 1.025), (53, 0.965), (58, 1.005), (74, 1.0)),
           bob=wk['bob'] + K((42, 0), (46.5, 0.015), (54, -0.050), (74, -0.046)),
           sit=K((43, 0), (54, 0.42), (74, 0.40)),
           lean=K((1, 2), (40, 2), (46, -3), (54, 15), (58, 13.5), (74, 15)), clean=K((42, 0), (46, -2), (55, 9), (74, 9)),
           hpitch=K((1, 2), (36, 4), (46, -2), (54, 2), (74, 3)) - 0.35 * wk['bob'] * 60,
           hroll=-wk['roll'] * 0.65 + K((54, 0), (57, 1), (64, -13), (68, -11.5), (74, -12)),
           hyaw=-wk['twist'] * 0.6 + K((10, 0), (20, 10), (30, -7), (40, 0), (74, 2)),
           lidU=K((1, 46), (42, 48), (50, 60), (74, 58)), lidD=K((1, -42), (50, -48), (74, -46)), lroll=K((1, -7), (48, -8), (60, -16), (74, -17)),
           up=K((40, 0.0), (52, 0.85), (74, 0.6)), sad=K((46, 0), (60, 0.65), (74, 0.85)), cheek=K((1, 0.1), (74, 0.25)), jaw=K((46, 0), (54, 5), (62, 2), (74, 3)),
           blink=K((14, 0), (16, 1), (19, 0)) + K((55.5, 0), (58, 1), (61.5, 0)))
    ab = 16 * np.abs(np.sin((k.f - 6) / 5.4 * math.pi / 2)) * K((4, 0), (8, 1), (42, 1), (48, 0)) + K((1, 8), (44, 8), (54, 16), (74, 10))
    ck.set(abdL=ab, abdR=k.delay(ab, 2), fwdL=wk['twist'] * 1.4 + K((46, 4), (55, -14), (74, -10)), fwdR=-wk['twist'] * 1.4 + K((46, 4), (55, -14), (74, -10)))
    for s_ in 'LR':
        a = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a, 3.2, 0.35) - a) * 0.9
    storm_fur(c, 0.85)
    breathing(c, 1.0, 0.25)
    follow_through(c)
    ck.bake_all()
    ck.aim_eyes(pos + np.array([0, 0, 0.05]), weight=K((28, 0.2), (36, 1.0), (74, 1.0)), conv=0.35, maxpitch=17)
    # ---- camera : macro on the star -> pull back & tilt up as Pip arrives
    e = smooth(sstep(3, 41, k.f), 6)[:, None]
    e2 = smooth(sstep(-4, 36, k.f), 6)[:, None]                  # dolly leads the tilt so the star never leaves frame
    drift_ = sstep(44, 100, k.f)[:, None]
    cp = P3(1.45, -0.30, 0.92) * (1 - e2) + P3(3.30, -0.46, 1.06) * e2 - FWD * 0.14 * drift_
    tg = P3(0.0, -0.02, 0.02) * (1 - e) + P3(-0.50, -0.02, 0.715) * e
    lens = 50 * (1 - e2[:, 0]) + 24.5 * e2[:, 0]
    fw = K((1, 0), (28, 0), (45, 1), (74, 1))[:, None]
    foc = P3(0.02, 0, 0.0) * (1 - fw) + P3(-0.42, 0, 1.25) * fw
    camera(c, cp, tg, lens, foc, K((1, 0.30), (30, 0.30), (48, 0.55), (74, 0.55)))
    # ---- light
    W.set_world(c.sc, (0.070, 0.112, 0.175), (0.018, 0.031, 0.066), 0.72)
    sd = np.array([-7.0, 4.2, 4.0])
    W.add_light(c.env, 'SUN', 'Moon', tuple(sd), (0, 0, 0), 0.95, (0.54, 0.75, 1.0), angle=0.18)
    W.add_light(c.env, 'AREA', 'Rim', tuple(P3(-4.8, -2.8, 4.2)), tuple(P3(-1, 0, 1.2)), 230, (0.50, 0.74, 1.0), size=2.2)
    W.add_light(c.env, 'AREA', 'Fill', tuple(P3(3.2, -3.6, 3.4)), tuple(P3(-1, 0, 1.0)), 46, (0.52, 0.70, 1.0), size=3.0)
    eye_light(c, tuple(P3(4.2, 1.0, 4.4)), tuple(P3(-0.6, 0, 1.45)), 95, 1.4)
    atmosphere(c, 0.058, (0.052, 0.089, 0.146), (0.019, 0.034, 0.071), sun=(0.05, 0.08, 0.12), sundir=tuple(sd), glowpos=pos + np.array([0, 0, 0.03]), glow=0.85 * glow, clouds=0.5, campos=cp,
               start=np.linalg.norm(cp, axis=1) + 0.9)
    vel = np.stack([k.const(-4.6), k.const(-1.0), k.const(-0.95)], -1)
    flakes(c, 'FlakesA', 6500, (-6.5, -5.5, -0.1), (5.0, 5.0, 4.2), 0.0050, 0.0120, vel, 0.05, 1)
    flakes(c, 'Drift', 6000, (-6, -5, -0.14), (4.5, 5, 0.40), 0.0026, 0.0058, vel * np.array([1.3, 1.3, 0.25]), 0.03, 2)
    return c


# ============================================================================ SHOT 3 : what do I do?
def shot3():
    u1 = -1.02
    prints = []
    root = P3(u1, 0, 0)
    az = math.radians(HEAD - 33)
    cd = np.array([math.sin(az), -math.cos(az), 0]); cr = np.array([math.cos(az), math.sin(az), 0])
    cpos0 = root + FWD * 0.28 + cd * 4.0
    c = base(3, prints=prints, view=(cpos0[0], cpos0[1], HEAD - 33 + 180, 30, 1.5, 420, 260), crumbs=False, snow_sss=False)
    k, ck = c.clip, c.ck; K = k.c
    beats = [(3, 0.40), (17, 0.18), (46, 0.15)]
    glow = K((1, 0.22), (12, 0.20), (22, 0.075), (56, 0.06)) + k.pulse(beats, 1.6)
    pos = np.tile(STAR_REST, (k.n, 1))
    star_anim(c, pos, np.tile(STAR_ROT, (k.n, 1)), glow, None, curl=k.const(0.7), e_out=62.0)
    bake(c.sl, 'location', k.bf, np.tile(P3(0.10, -0.10, 0.66), (k.n, 1)))
    c.sl.parent = None
    ck.set(heading=HEAD, rootx=root[0], rooty=root[1], rootz=float(gz([root[0]], [root[1]])[0]) * 0.5)
    yaw = K((1, 2), (22.5, 2), (25, 5), (31, -30), (35.5, -28), (42.5, -10), (46, -11), (52, 0), (56, 0))
    ck.set(lean=K((1, 13), (22, 13), (30, 3), (45, 3), (52, 12), (56, 13)), clean=K((1, 8), (22, 8), (30, 1), (45, 1), (52, 8), (56, 8)),
           bob=K((1, -0.04), (22, -0.045), (30, 0.005), (45, 0.0), (53, -0.04)), sit=K((1, 0.35), (22, 0.38), (30, 0.1), (45, 0.1), (53, 0.35)),
           ctwist=k.delay(yaw, 2.2) * 0.28, twist=k.delay(yaw, 3.5) * 0.16, hyaw=yaw,
           hpitch=K((1, 12), (9, 11), (20, 15), (23.5, 17), (28, 9), (31, -7), (35, -7), (38.5, -2), (43, -19), (46, -18), (52, 14), (56, 13)),
           hroll=K((1, -11), (11, -10), (19, 7), (24, 6), (31, -4), (37, 0), (43, 5), (51, -5), (56, -6)),
           squash=K((1, 1.0), (18, 0.985), (24, 0.975), (30, 1.025), (36, 1.0), (46, 1.0), (52, 0.985), (56, 0.99)),
           lidU=K((1, 45), (14, 46), (20, 50), (30, 59), (45, 58), (52, 47), (56, 46)), lidD=K((1, -42), (20, -38), (30, -52), (45, -50), (53, -32), (56, -32)),
           lroll=K((1, -7), (12, -7), (20, -17), (45, -16), (54, -11)),
           sad=K((1, 0.15), (12, 0.15), (20, 1.1), (45, 1.05), (54, 0.55)), up=K((1, 0.55), (12, 0.5), (20, 0.25), (30, 0.8), (45, 0.7), (54, 0.3)),
           cheek=K((1, 0.3), (20, 0.0), (45, 0.0), (55, 0.45)), jaw=K((1, 0), (15, 0.5), (21, 7), (27, 5), (32, 10), (39, 6), (45, 8), (51, 1), (56, 0.5)),
           blink=K((6, 0), (8.2, 1), (11.5, 0)) + K((24.2, 0), (26, 0.9), (28.5, 0)) + K((36.5, 0), (38.5, 1), (41, 0)) + K((46.5, 0), (49, 1), (52.5, 0)),
           eyaw=K((1, 0), (22, 0), (24.5, -20), (29, -14), (33, -8), (35.5, -10), (38.5, 8), (43, 4), (45.5, 3), (48.5, 0)),
           epitch=K((1, -16), (22, -18), (25, 0), (31, 6), (36, 4), (38.5, 13), (45, 10), (49, -14), (56, -16)))
    ab = K((1, 9), (22, 9), (30, 18), (45, 16), (54, 8))
    ck.set(abdL=ab, abdR=k.delay(ab, 1.5), fwdL=K((1, -10), (22, -10), (30, 10), (45, 10), (54, -8)), fwdR=K((1, -10), (22, -10), (30, 10), (45, 10), (54, -8)))
    plant_feet(c, root, HEAD, 0.205, gz)
    storm_fur(c, 0.9)
    breathing(c, 1.3, 0.3)
    follow_through(c)
    ck.bake_all()
    ck.aim_eyes(pos, weight=K((1, 1), (21, 1), (24, 0), (45.5, 0), (49, 1), (56, 1)), conv=0.4, maxpitch=15, bias=-4)
    E = eye_mid(c)
    Es = smooth(E, 60); Em = E.mean(0)[None]
    e = sstep(-10, 66, k.f)[:, None]
    tgc = 0.62 * Es + 0.38 * Em
    tg = tgc + cr * (0.30 - 0.03 * e) - UP * 0.045
    cp = Em + cd * (3.75 - 0.42 * e) + cr * 0.05 - UP * (0.30 - 0.02 * e) + (tgc - Em) * 0.25
    foc = E * 0.5 + Es * 0.5 + cd * 0.10
    camera(c, cp, tg, k.const(56), foc, k.const(0.50))
    W.set_world(c.sc, (0.070, 0.112, 0.175), (0.020, 0.034, 0.070), 0.72)
    sd = -cd * 5 - cr * 5.5 + UP * 4.6
    W.add_light(c.env, 'SUN', 'Moon', tuple(sd), (0, 0, 0), 0.95, (0.54, 0.75, 1.0), angle=0.18)
    W.add_light(c.env, 'AREA', 'Rim', tuple(root - cd * 4.2 - cr * 3.6 + UP * 4.0), tuple(root + UP * 1.3), 210, (0.50, 0.74, 1.0), size=2.0)
    W.add_light(c.env, 'AREA', 'RimR', tuple(root - cd * 3.8 + cr * 3.8 + UP * 2.8), tuple(root + UP * 1.2), 90, (0.45, 0.74, 1.0), size=1.8)
    W.add_light(c.env, 'AREA', 'Fill', tuple(root + cd * 4.4 - cr * 3.6 + UP * 3.4), tuple(root + UP * 1.2), 44, (0.54, 0.72, 1.0), size=3.0)
    ea = az + math.radians(24)
    eye_light(c, tuple(root + np.array([math.sin(ea), -math.cos(ea), 0]) * 5 + UP * 3.9), tuple(root + FWD * 0.3 + UP * 1.45), 72, 1.3)
    atmosphere(c, 0.056, (0.052, 0.089, 0.146), (0.021, 0.038, 0.077), sun=(0.05, 0.08, 0.12), sundir=tuple(sd * np.array([1, 1, 0.7])), glowpos=pos, glow=0.5 * glow, clouds=0.55, campos=cp, start=k.const(5.0))
    vel = np.stack([k.const(-4.8), k.const(-1.0), k.const(-0.9)], -1)
    lo = root + np.array([-5.0, -4.6, 0]); hi = root + np.array([5.0, 5.0, 3.6])
    flakes(c, 'FlakesA', 5200, (lo[0], lo[1], -0.1), (hi[0], hi[1], 3.6), 0.0045, 0.0110, vel, 0.05, 1)
    return c


# ============================================================================ SHOT 4 : keep warm
def shot4():
    u0 = -1.02
    az = math.radians(HEAD - 52)
    cd = np.array([math.sin(az), -math.cos(az), 0]); cr = np.array([math.cos(az), math.sin(az), 0])
    cpos0 = cd * 8.4
    c = base(4, view=(cpos0[0], cpos0[1], HEAD - 52 + 180, 34, 1.2, 760, 470), crumbs=False, sparkle=0.6, sss_r=1.1)
    k, ck = c.clip, c.ck; K = k.c
    beats = [(7, 0.30), (26, 0.24), (46, 0.13), (64, 0.055)]
    glow = K((1, 0.22), (30, 0.18), (44, 0.09), (56, 0.035), (70, 0.004), (76, 0.0), (84, 0.0)) + k.pulse(beats, 1.6)
    glow = np.maximum(glow, 0)
    flat = K((1, 0), (30, 0), (42, 1), (84, 1))[:, None]
    pos = STAR_REST * (1 - flat) + STAR_FLAT * flat
    w_in = K((1, 0), (26, 0), (46, 1), (84, 1))
    star_anim(c, pos, np.array(STAR_ROT) * (1 - flat) + np.array(STAR_ROT_FLAT) * flat, glow, None, curl=K((1, 0.6), (30, 0.6), (42, 0.1), (84, 0.1)), e_out=44.0, w_in=w_in)
    ground = lambda x, y: gz(x, y) * 1.0
    wk = walk(k, P3(u0, 0, 0)[:2], HEAD, 1.02, 3, 6, 5.6, lat=(0.205, 0.37), ground=ground, roll=8.5, lift=0.09)
    ck.set(heading=HEAD, rootx=wk['root'][:, 0], rooty=wk['root'][:, 1], rootz=0.0)
    # feet splay slightly outward as they straddle the hollow
    for sn, sg in (('L', 1), ('R', -1)):
        P_, y_, p_ = wk['feet'][sn]
        wk['feet'][sn] = (P_, y_ + sg * K((16, 0), (36, 14)), p_)
    ck.feet = wk['feet']
    # wiggle : side to side bum shuffle, like a hen on an egg
    wenv = K((50, 0), (56, 1), (64, 0.75), (72, 0), (84, 0))
    wig = np.sin((k.f - 51.5) / 24 * 2 * math.pi * 2.35) * wenv
    wig = smooth(np.where(k.f < 51.5, 0, wig), 2)
    sitv = K((1, 0.05), (37, 0.05), (41, -0.10), (49.5, 1.12), (54, 0.94), (58, 1.0), (84, 1.0))
    ck.set(roll=wk['roll'] + 6.5 * wig, twist=wk['twist'] + 5.0 * k.delay(wig, 1.5), swayx=0.034 * wig,
           squash=wk['squash'] * K((36, 1.0), (41, 1.045), (46, 1.01), (50, 0.935), (55, 1.012), (59, 1.0)) * (1 - 0.012 * np.abs(wig)),
           bob=wk['bob'] + K((36, 0), (41, 0.050), (50, -0.072), (55, -0.060), (58, -0.066), (84, -0.066)) + 0.010 * np.abs(wig),
           sit=sitv, puff=K((40, 0), (50, 0.2), (58, 0.85), (64, 1.08), (70, 1.0), (84, 1.0)), furpuff=K((40, 0.004), (50, 0.006), (58, 0.028), (64, 0.036), (72, 0.030), (84, 0.030)),
           lean=K((1, 9), (6, 11), (12, 5), (34, 5), (41, -3), (49, 8), (58, 5), (70, 7), (84, 7)),
           clean=K((1, 5), (34, 3), (41, -2), (50, 4), (84, 4)),
           hpitch=K((1, 15), (12, 14), (34, 20), (41, 24), (49, 14), (56, 5), (62, 7), (72, 20), (84, 21)) - 0.3 * wk['bob'] * 60,
           hroll=-wk['roll'] * 0.65 - 5.0 * k.delay(wig, 2.2) + K((62, 0), (74, -4), (84, -4)), croll=-2.5 * k.delay(wig, 1.0),
           hyaw=-wk['twist'] * 0.6 + K((1, -5), (36, -8), (42, -6), (54, -15), (64, -12), (74, -7)),
           lidU=K((1, 46), (40, 44), (50, 40), (58, 43), (66, 34), (84, 34)), lidD=K((1, -40), (50, -34), (60, -30), (84, -30)),
           blink=K((18, 0), (20.2, 1), (23.5, 0)) + K((47, 0), (49.5, 1), (54, 0)) + K((65, 0), (73.5, 1), (84, 1)),
           lroll=K((1, -11), (50, -8), (60, -6), (84, -8)),
           sad=K((1, 0.55), (36, 0.45), (52, 0.1), (60, 0.0), (74, 0.40), (84, 0.45)), up=K((1, 0.2), (41, 0.6), (50, 0.1), (84, 0.1)),
           cheek=K((1, 0.2), (46, 0.2), (56, 0.65), (66, 0.5), (84, 0.2)), jaw=K((36, 0), (41, 4), (48, 0), (84, 0)))
    ab = 18 * np.abs(np.sin((k.f - 3) / 5.6 * math.pi / 2)) * K((1, 0), (6, 1), (34, 1), (38, 0)) + K((1, 9), (36, 10), (41, 30), (50, 12), (60, 10), (70, -2), (78, -4)) + 7 * np.abs(wig)
    ck.set(abdL=ab, abdR=k.delay(ab, 1.6), fwdL=wk['twist'] * 1.4 + K((40, 2), (50, -4), (62, 6), (76, 12)), fwdR=-wk['twist'] * 1.4 + K((40, 2), (50, -4), (62, 6), (76, 12)))
    for s_ in 'LR':
        a = ck.ch['abd' + s_]; ck.ch['curl' + s_] = (k.spring(a, 3.2, 0.35) - a) * 0.9 + K((60, 0), (78, -10))
    storm_fur(c, 0.95)
    breathing(c, 0.75, 0.3)
    follow_through(c)
    ck.bake_all()
    ck.aim_eyes(pos, weight=K((1, 1), (44, 1), (52, 0.2), (84, 0.2)), conv=0.15, maxyaw=5, maxpitch=12, bias=-7)
    e = sstep(-6, 96, k.f)[:, None]
    cp = (cd * 8.6 + cr * 0.15 + UP * 0.98) * (1 - e) + (cd * 7.3 + cr * 0.25 + UP * 0.78) * e
    tg = (cr * 0.02 + UP * 0.94) * (1 - e) + (cr * 0.30 + UP * 0.92) * e
    foc = np.stack([ck.rootx, ck.rooty, np.full(k.n, 1.1)], -1) + FWD * 0.35
    camera(c, cp, tg, k.const(50), foc, k.const(0.45))
    W.set_world(c.sc, (0.070, 0.112, 0.175), (0.020, 0.034, 0.070), 1.0)
    bake(c.sc.world.node_tree, 'nodes["BG"].inputs[1].default_value', k.bf, K((1, 0.76), (60, 0.74), (84, 0.70)))
    sd = -cd * 5 - cr * 5.5 + UP * 5.2
    W.add_light(c.env, 'SUN', 'Moon', tuple(sd), (0, 0, 0), 1.05, (0.52, 0.73, 1.0), angle=0.18)
    W.add_light(c.env, 'AREA', 'Rim', tuple(-cd * 5 - cr * 4 + UP * 4.6), (0, 0, 1.2), 220, (0.50, 0.74, 1.0), size=2.2)
    W.add_light(c.env, 'AREA', 'RimR', tuple(-cd * 4.5 + cr * 4.4 + UP * 3.0), (0, 0, 1.1), 90, (0.42, 0.74, 1.0), size=2.0)
    W.add_light(c.env, 'AREA', 'Fill', tuple(cd * 5 - cr * 4 + UP * 3.6), (0, 0, 1.0), 30, (0.54, 0.72, 1.0), size=3.5)
    ea = az + math.radians(40)
    eye_light(c, tuple(np.array([math.sin(ea), -math.cos(ea), 0]) * 5 + UP * 4.0), (0, 0, 1.4), 75, 1.3)
    atmosphere(c, 0.050, (0.052, 0.090, 0.148), (0.021, 0.037, 0.076), sun=(0.05, 0.08, 0.115), sundir=tuple(-cd * 5 - cr * 5.5 + UP * 2.6),
               glowpos=pos + np.array([0, 0, 0.05]), glow=0.9 * glow * (1 - 0.8 * w_in), clouds=0.45, campos=cp, start=np.linalg.norm(cp, axis=1) + 0.3)
    vel = np.stack([k.const(-5.2), k.const(-1.1), k.const(-1.1)], -1)
    flakes(c, 'FlakesA', 6500, (-6.5, -8.2, -0.1), (6.5, 6.0, 4.6), 0.0055, 0.0135, vel, 0.05, 1)
    flakes(c, 'Drift', 6000, (-6, -6, -0.12), (6, 5, 0.42), 0.0030, 0.0062, vel * np.array([1.3, 1.3, 0.3]), 0.03, 2)
    return c


# ============================================================================ SHOT 6 : together
def shot6():
    W.MOUNDS[:] = [(-5.5, 5.0, 3.0, 1.4, 0.35), (6.2, 6.5, 3.4, 1.5, 0.42), (1.5, 11.0, 6.0, 1.8, 0.30)]
    X0 = np.array([-0.36, 0.0])
    prints = []
    for i in range(15):
        yy = -0.45 - i * 0.40
        xx = X0[0] + 0.30 * (1 - math.cos(i * 0.22)) * 2.0
        prints.append((xx + (0.205 if i % 2 else -0.205), yy, math.pi / 2 + 0.16))
    c = base(6, hollow=0.0, prints=prints, view=(0.4, -10.2, 180, 40, 0.8, 860, 560), crumbs=False, ice=False, snow_sss=False, sparkle=1.5)
    im = W.ice_mat()
    W.build_ice(c.env, [(-8.5, 15, 3.2, 2.6, 1.6, .35, .25, .4, 1), (-13.0, 20, 3.6, 2.9, 3.0, -.4, -.5, 1.1, 2), (-5.4, 20, 2.0, 1.6, 1.0, .2, -.5, .6, 7),
                        (9.0, 17, 3.0, 2.3, 1.8, .5, -.3, .2, 3), (14, 23, 4, 3.2, 3.4, -.2, .48, .9, 4), (6.0, 21, 2, 1.8, 1.1, .4, .3, 2.2, 17)], im)
    W.build_mountains(c.env, W.mountain_mat())
    k, ck = c.clip, c.ck; K = k.c
    sky = W.build_sky(c.env)
    bake(sky, '["stime"]', k.bf, k.t)
    au = W.build_aurora(c.env, [([(-330, 300), (-150, 240), (-20, 290), (120, 230), (330, 320)], 56, 84, 1.0),
                                ([(-260, 420), (-60, 380), (90, 430), (330, 380)], 104, 118, 2.4)])
    for i, o in enumerate(au):
        bake(o, '["stime"]', k.bf, k.t * 1.6 + 2.0)
        bake(o, '["amp"]', k.bf, K((1, 0.48), (40, 0.80), (84, 0.94)) * (1.0 if i == 0 else 0.75))
    # ---- Pip, seen from behind, looking up; star snuggles in
    ck.set(heading=180.0, rootx=X0[0], rooty=X0[1], rootz=float(W.height(np.array([X0[0]]), np.array([X0[1]]), (), False, 0.0)[0]))
    ck.set(hpitch=K((1, -6), (20, -13), (34, -15), (50, -12), (84, -16)) + k.drift(0.4, 0.3, 4),
           hroll=K((1, 2), (12, 2), (22, 5), (36, -13), (41, -11.5), (84, -13)),
           hyaw=K((1, -10), (14, -12), (34, -4), (84, -3)),
           roll=K((18, 0), (24, 1.5), (37, -3.4), (84, -3.2)), croll=K((24, 0), (38, -2.4), (84, -2.2)),
           lean=K((1, 1), (30, -2), (84, -2.5)) + k.drift(0.25, 0.25, 9),
           sit=k.const(0.10), squash=1 + K((28, 0), (32, 0.012), (37, -0.018), (43, 0.004), (50, 0)),
           bob=K((28, 0), (32, 0.008), (37, -0.008), (44, 0)),
           abdL=K((1, 7), (34, 9), (84, 7)), abdR=K((1, 7), (24, 8), (34, 17), (44, 13), (84, 13)), fwdL=k.const(4), fwdR=K((1, 4), (36, 10), (84, 9)))
    plant_feet(c, X0, 180.0, 0.205, lambda x, y: W.height(np.asarray(x, float), np.asarray(y, float), (), False, 0.0))
    ck.set(windx=-0.010 + k.drift(0.008, 0.35, 2), flutter=0.020)
    ck.add(tx=k.drift(0.030, 0.5, 5), ty=k.drift(0.018, 0.42, 6))
    breathing(c, 0.42, 0.45)
    follow_through(c)
    ck.bake_all()
    # place the star against the real head surface
    snug = np.zeros((k.n, 3))
    for i, fr in enumerate(k.bf):
        c.sc.frame_set(int(fr))
        Mh = c.rig.matrix_world @ c.rig.pose.bones['head'].matrix @ c.rig.data.bones['head'].matrix_local.inverted()
        snug[i] = Mh @ Vector((-0.735, -0.02, 1.395))
    away = k.v((1, (0.98, -0.10, 1.10)), (10, (0.96, -0.06, 1.30)), (22, (0.90, -0.05, 1.52)), (84, (0.90, -0.05, 1.52)))
    w = K((20, 0), (36, 1), (84, 1))[:, None]
    pos = away * (1 - w) + smooth(snug, 2) * w
    pos[:, 2] += 0.014 * np.sin(k.t * 2 * math.pi * 0.8) * (1 - w[:, 0])
    beats = [(6, 0.10), (34, 0.16), (54, 0.14), (74, 0.14)]
    glow = 1.0 + k.pulse(beats, 1.8)
    th = k.spring(k.pulse(beats, 1.2), 3.5, 0.5)
    st = 1 + 0.25 * th + K((30, 0), (34, 0.03), (38, -0.05), (44, 0.01), (50, 0))
    rot = np.stack([K((1, 0), (84, 0)), K((1, 18), (12, -14), (24, 10), (36, 20), (42, 17), (84, 18)) + k.drift(1.5, 0.4, 7), K((1, 10), (36, -8), (84, -6))], -1)
    star_anim(c, pos, rot, glow, np.stack([st, st, st], -1), curl=K((1, 0), (34, 0.0), (44, -0.15), (84, -0.15)), swirl=K((1, 0.3), (12, -0.3), (24, 0.15), (36, 0), (84, 0)), e_out=44.0)
    rays = W.build_rays(c.env, 2.6)
    # ---- camera : crane up & back to open the sky
    e = smooth(sstep(0, 90, k.f), 10)[:, None]
    cp = np.array([0.46, -6.9, 1.10]) * (1 - e) + np.array([0.30, -11.2, 1.45]) * e
    tg = np.array([0.24, 0, 1.22]) * (1 - e) + np.array([0.18, 0, 2.72]) * e
    lens = 36 * (1 - e[:, 0]) + 27.5 * e[:, 0]
    foc = np.tile(np.array([X0[0], -0.3, 1.2]), (k.n, 1))
    camera(c, cp, tg, lens, foc, K((1, 0.6), (84, 1.2)))
    rays.rotation_mode = 'QUATERNION'
    bake(rays, 'location', k.bf, pos + (pos - cp) / np.linalg.norm(pos - cp, axis=1, keepdims=True) * 0.02)
    bake(rays, 'rotation_quaternion', k.bf, np.array([tuple((Vector(cp[i]) - Vector(pos[i])).to_track_quat('Z', 'Y')) for i in range(k.n)]))
    bake(rays, '["amp"]', k.bf, 0.055 * glow); bake(rays, '["stime"]', k.bf, k.t)
    # ---- light
    W.set_world(c.sc, (0.032, 0.066, 0.100), (0.005, 0.011, 0.030), 1.15, 0.45, clear=1.0)
    W.add_light(c.env, 'SUN', 'AuroraKey', (-0.5, 0.85, 0.62), (0, 0, 0), 0.34, (0.30, 1.0, 0.72), angle=0.7)
    W.add_light(c.env, 'SUN', 'Moon', (-0.95, -0.15, 0.55), (0, 0, 0), 0.40, (0.55, 0.72, 1.0), angle=0.04)
    W.add_light(c.env, 'AREA', 'RimG', (-2.6, 3.6, 4.4), (X0[0], 0, 1.3), 430, (0.34, 1.0, 0.78), size=2.4)
    W.add_light(c.env, 'AREA', 'FillB', (-5.0, -6.5, 4.6), (X0[0], 0, 1.1), 210, (0.46, 0.72, 1.0), size=3.0)
    atmosphere(c, 0.0034, (0.034, 0.078, 0.108), (0.012, 0.030, 0.055), sun=(0.0, 0.0, 0.0), sundir=(0, 1, 0.3), glowpos=pos, glow=0.62 * glow, clouds=0.0, campos=cp, start=k.const(8.0), clear=k.const(1.0))
    vel = np.stack([k.const(-0.14), k.const(-0.05), k.const(-0.24)], -1)
    flakes(c, 'FlakesA', 1700, (-6.0, -8.4, 0.0), (6.0, 6.0, 6.0), 0.0045, 0.0095, vel, 0.07, 1)
    return c


SHOTS = {}


def finish(c):
    if c.shot in (1, 4, 5):
        resolve_flippers(c)
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and o.name.startswith(('Rim', 'Fill')):
            o.light_linking.receiver_collection = c.cc
    for o in bpy.data.objects:
        if o.name.startswith(('Ground', 'Ice', 'Crumb', 'Mountains', 'Stars')):
            o.cycles.use_motion_blur = False
    bpy.ops.wm.save_as_mainfile(filepath=f'{BUILD}/shot{c.shot}.blend', compress=True)
    print('SAVED shot', c.shot, 'frames', c.N)


if __name__ == '__main__':
    which = [int(a) for a in sys.argv[sys.argv.index('--') + 1:]]
    for s in which:
        t0 = time.time()
        c = globals()[f'shot{s}']()
        finish(c)
        print('built in %.1fs' % (time.time() - t0))
