"""rend.py -- shot out_prefix spp pct frames(comma|a-b) [png|exr] [nomb]"""
import bpy, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
argv = sys.argv[sys.argv.index('--') + 1:]
shot, out, spp, pct, fr = argv[0], argv[1], int(argv[2]), int(argv[3]), argv[4]
fmt = argv[5] if len(argv) > 5 else 'png'
bpy.ops.wm.open_mainfile(filepath=f'{ROOT}/build/shot{shot}.blend')
gpu()
sc = bpy.context.scene
if use_cpu(): sc.cycles.device = 'CPU'; sc.cycles.denoising_use_gpu = False
sc.cycles.samples = spp
sc.render.resolution_percentage = pct
if 'adapt' in argv:
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.05; sc.cycles.adaptive_min_samples = 8
if 'nomb' in argv: sc.render.use_motion_blur = False
frames = []
for part in fr.split(','):
    if '-' in part:
        a, b = part.split('-'); frames += list(range(int(a), int(b) + 1))
    else: frames.append(int(part))
ims = sc.render.image_settings
if fmt == 'exr':
    ims.media_type = 'IMAGE'; ims.file_format = 'OPEN_EXR'; ims.color_depth = '16'; ims.exr_codec = 'ZIP'; ims.color_mode = 'RGB'
else:
    ims.file_format = 'PNG'
ext = 'exr' if fmt == 'exr' else 'png'
for f in frames:
    path = f'{out}_{f:04d}.{ext}'
    if fmt == 'exr' and os.path.exists(path) and os.path.getsize(path) > 1000 and 'force' not in argv:
        continue
    t0 = time.time(); sc.frame_set(f); sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print('FRAME', shot, f, '%.1fs' % (time.time() - t0), flush=True)
