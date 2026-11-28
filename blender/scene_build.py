"""Runs INSIDE Blender: blender -b -P scene_build.py -- spec.json
Builds parametric stylized characters (primitives + bone-parented armature), an environment, lighting, camera moves,
keyframed actions, validates meshes, renders image sequences (resumable) and saves an editable .blend.
These are procedural primitives, NOT AI-generated art. Writes <out_dir>/result.json."""
import bpy, bmesh, json, math, os, sys, time, traceback
from mathutils import Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = spec["out_dir"]; os.makedirs(OUT, exist_ok=True)
FPS = spec.get("fps", 12)
result = {"blender": bpy.app.version_string, "errors": [], "assets": {}, "shots": {}, "engine": None, "device": "cpu"}

def hexcol(h, a=1.0):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)

def mat(name, color, rough=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = hexcol(color); b.inputs["Roughness"].default_value = rough
    return m

def non_manifold(obj):
    bm = bmesh.new(); bm.from_mesh(obj.data)
    n = sum(1 for e in bm.edges if not e.is_manifold); bm.free(); return n

def sphere(name, r, loc, scale, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=24, ring_count=12)
    o = bpy.context.object; o.name = name; o.scale = scale; o.data.materials.append(m); bpy.ops.object.shade_smooth(); return o

def cyl(name, r, h, loc, m, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=loc, rotation=rot, vertices=16)
    o = bpy.context.object; o.name = name; o.data.materials.append(m); bpy.ops.object.shade_smooth(); return o

def cone(name, r, h, loc, m, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cone_add(radius1=r, depth=h, location=loc, rotation=rot, vertices=16)
    o = bpy.context.object; o.name = name; o.data.materials.append(m); bpy.ops.object.shade_smooth(); return o

def build_character(c):
    n = c["name"]; kind = c.get("kind", "generic"); s = c.get("scale", 1.0); x0, y0, _ = c.get("start", [0, 0, 0])
    body_m = mat(n + "_body", c["colors"]["body"]); acc_m = mat(n + "_accent", c["colors"].get("accent", "#ffffff"))
    white = mat(n + "_white", "#ffffff", 0.3); black = mat(n + "_black", "#111111", 0.3)
    parts = {}  # bone -> [objects]
    X, Y = x0, y0
    # armature
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0)); arm = bpy.context.object; arm.name = n + "_rig"
    eb = arm.data.edit_bones; r = eb[0]; r.name = "root"; r.head = (X, Y, 0); r.tail = (X, Y, 0.3 * s)
    def bone(name, head, tail, parent):
        b = eb.new(name); b.head = Vector(head); b.tail = Vector(tail); b.parent = eb[parent]
    bone("spine", (X, Y, 0.6 * s), (X, Y, 1.0 * s), "root"); bone("head", (X, Y, 1.0 * s), (X, Y, 1.5 * s), "spine")
    bone("arm_L", (X - 0.35 * s, Y, 0.95 * s), (X - 0.35 * s, Y, 0.55 * s), "spine"); bone("arm_R", (X + 0.35 * s, Y, 0.95 * s), (X + 0.35 * s, Y, 0.55 * s), "spine")
    bone("leg_L", (X - 0.15 * s, Y, 0.6 * s), (X - 0.15 * s, Y, 0.1 * s), "root"); bone("leg_R", (X + 0.15 * s, Y, 0.6 * s), (X + 0.15 * s, Y, 0.1 * s), "root")
    bpy.ops.object.mode_set(mode="OBJECT")
    P = lambda b, o: parts.setdefault(b, []).append(o)
    P("spine", sphere(n + "_torso", 0.4 * s, (X, Y, 0.85 * s), (1, 0.85, 1.15), body_m))
    P("head", sphere(n + "_head", 0.42 * s, (X, Y, 1.5 * s), (1, 1, 0.95), body_m))
    for sgn in (-1, 1):
        P("head", sphere(n + f"_eye{sgn}", 0.11 * s, (X + sgn * 0.17 * s, Y - 0.36 * s, 1.58 * s), (1, 0.6, 1), white))
        P("head", sphere(n + f"_pupil{sgn}", 0.05 * s, (X + sgn * 0.17 * s, Y - 0.41 * s, 1.58 * s), (1, 0.6, 1), black))
        P("arm_L" if sgn < 0 else "arm_R", cyl(n + f"_arm{sgn}", 0.07 * s, 0.45 * s, (X + sgn * 0.38 * s, Y, 0.75 * s), body_m))
        P("leg_L" if sgn < 0 else "leg_R", cyl(n + f"_leg{sgn}", 0.09 * s, 0.5 * s, (X + sgn * 0.15 * s, Y, 0.35 * s), acc_m))
        if kind == "elephant":
            P("head", sphere(n + f"_ear{sgn}", 0.3 * s, (X + sgn * 0.5 * s, Y, 1.55 * s), (0.25, 1, 1), body_m))
        elif kind == "fox":
            P("head", cone(n + f"_ear{sgn}", 0.13 * s, 0.35 * s, (X + sgn * 0.25 * s, Y, 1.95 * s), body_m))
    if kind == "elephant":
        P("head", cyl(n + "_trunk", 0.09 * s, 0.5 * s, (X, Y - 0.45 * s, 1.35 * s), body_m, rot=(math.radians(60), 0, 0)))
    elif kind == "fox":
        P("spine", sphere(n + "_tail", 0.22 * s, (X, Y + 0.5 * s, 0.7 * s), (0.7, 1.6, 0.7), body_m))
        P("spine", sphere(n + "_tailtip", 0.12 * s, (X, Y + 0.85 * s, 0.75 * s), (0.8, 1, 0.8), white))
    bpy.context.view_layer.update()
    for b, objs in parts.items():
        for o in objs:
            bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); arm.select_set(True)
            bpy.context.view_layer.objects.active = arm; arm.data.bones.active = arm.data.bones[b]
            bpy.ops.object.parent_set(type="BONE")  # keeps the part where it was placed
            result["assets"][o.name] = {"non_manifold_edges": non_manifold(o), "bone": b}
    return arm, [o for l in parts.values() for o in l]

def box(name, size, loc, m):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); o = bpy.context.object; o.name = name; o.scale = size; o.data.materials.append(m); return o

def build_shubra(env):
    """Stylized Shubra street (procedural boxes, not a real map): tall apartment blocks with balconies, shop awnings, lamp posts."""
    road = mat("asphalt", "#4a4a50", 0.9); walk = mat("sidewalk", "#b9b2a4", 0.9)
    box("road", (24, 12, 0.02), (0, -2.2, 0.01), road)
    for dx in range(-10, 11, 3): box(f"dash{dx}", (1.4, 0.15, 0.02), (dx, -2.5, 0.03), mat(f"dash{dx}", "#e8e8e8", 0.8)); box("sidewalk_back", (24, 1.6, 0.12), (0, 4.6, 0.06), walk)
    cols = ["#e8c27a", "#d98b6a", "#9fc5d8", "#e6d9b8", "#c9a0a0", "#a8c9a0"]
    for i, x in enumerate(range(-10, 11, 4)):
        h = 5 + (i * 7 % 4); c = mat(f"bld{i}", cols[i % len(cols)], 0.85)
        box(f"building{i}", (3.8, 2.5, h), (x, 6.4, h / 2), c)
        win = mat(f"win{i}", "#33485c", 0.3); bal = mat(f"bal{i}", "#6b6f75", 0.7)
        for fl in range(1, int(h // 1.6)):
            for dx in (-1.1, 0, 1.1):
                box(f"w{i}_{fl}_{dx}", (0.6, 0.05, 0.8), (x + dx, 5.13, 1.2 + fl * 1.5), win)
            box(f"bal{i}_{fl}", (3.0, 0.5, 0.08), (x, 4.95, 0.75 + fl * 1.5), bal)
        shop = mat(f"shop{i}", ["#c0392b", "#2e86c1", "#27ae60", "#f1c40f"][i % 4], 0.6)
        box(f"awning{i}", (3.0, 0.9, 0.12), (x, 4.7, 2.2), shop); box(f"shopdoor{i}", (1.4, 0.05, 1.8), (x, 5.13, 0.95), mat(f"sd{i}", "#2c2c34", 0.4))
    pole = mat("lamp", "#3a3a40", 0.5); glow = mat("lampglow", "#fff2b0", 0.2)
    for x in (-5, 1, 7):
        cyl(f"lamp_post{x}", 0.07, 3.2, (x, 3.7, 1.6), pole); sphere(f"lamp_head{x}", 0.2, (x, 3.7, 3.3), (1, 1, 1), glow)

def build_metro(env):
    """Stylized metro station: platform, tiled wall, pillars, safety line, a train that rolls in (keyframed)."""
    floor = mat("platform", "#8d8a84", 0.5); wall = mat("tile", "#e9e6dc", 0.3); pil = mat("pillar", "#8a9099", 0.5)
    box("platform", (24, 14, 0.3), (0, -3, -0.15), floor); box("trackbed", (24, 4.5, 0.3), (0, 6.25, -0.8), mat("track", "#2a2a2e", 0.9))
    box("backwall", (24, 0.3, 6), (0, 8.6, 3), wall); box("stripe", (24, 0.31, 0.5), (0, 8.59, 2.6), mat("stripe", "#2a6fb0", 0.4))
    box("safety_line", (24, 0.25, 0.02), (0, 3.7, 0.01), mat("yellow", "#f2c230", 0.5))
    for x in (-8, -3, 3, 8): box(f"pillar{x}", (0.5, 0.5, 5), (x, 3.9, 2.5), pil)
    box("ceiling", (24, 14, 0.2), (0, 2, 5.1), mat("ceil", "#6b7078", 0.7))
    box("sign", (2.2, 0.1, 0.6), (-1, 8.4, 4.4), mat("signblue", "#1f5fa8", 0.4)); box("sign_bar", (1.6, 0.11, 0.12), (-1, 8.38, 4.4), mat("signwhite", "#ffffff", 0.4))
    tm = mat("train", "#d9dde2", 0.3); tdark = mat("traindark", "#2b3340", 0.3); trc = mat("trainred", "#c0392b", 0.4)
    train = []
    for k in range(3):
        cx = -4.2 * k
        train += [box(f"car{k}", (4.0, 2.4, 2.6), (cx, 5.4, 1.6), tm), box(f"carstripe{k}", (4.02, 2.42, 0.3), (cx, 5.4, 1.2), trc)]
        for d in (-1.0, 1.0): train.append(box(f"cardoor{k}_{d}", (0.9, 0.05, 1.7), (cx + d, 4.18, 1.25), tdark))
        train.append(box(f"carwin{k}", (3.2, 0.05, 0.6), (cx, 4.18, 2.2), tdark))
    sx, ex = env.get("train_from", -18), env.get("train_to", 6); n = env.get("train_frames", 48)
    for o in train:
        x0 = o.location.x; o.location.x = x0 + sx; o.keyframe_insert("location", frame=1, index=0)
        o.location.x = x0 + ex; o.keyframe_insert("location", frame=n, index=0)
        for fc in o.animation_data.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation = "BEZIER"
    for x in (-6, 0, 6): box(f"light{x}", (1.6, 0.4, 0.06), (x, 1, 5.0), mat(f"tube{x}", "#ffffff", 0.2)); 
    bpy.ops.object.light_add(type="AREA", location=(0, 2, 4.5)); l = bpy.context.object; l.name = "ceil_light"; l.data.energy = 250; l.data.size = 8

def build_environment(env):
    g = mat("ground", env.get("ground", "#d9c9a3"), 0.9)
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0)); o = bpy.context.object; o.name = "ground"; o.data.materials.append(g)
    if env.get("style"): o.location.z = -0.05
    if env.get("style") == "shubra": build_shubra(env)
    if env.get("style") == "metro": build_metro(env)
    if "fountain" in env.get("props", []):
        stone = mat("stone", "#b8b8c0"); water = mat("water", "#5ab0e0", 0.1)
        cyl("fountain_base", 0.9, 0.4, (0, 3.0, 0.2), stone); cyl("fountain_water", 0.75, 0.05, (0, 3.0, 0.42), water); cyl("fountain_post", 0.12, 1.0, (0, 3.0, 0.9), stone)
    if "tree" in env.get("props", []):
        cyl("tree_trunk", 0.18, 1.6, (4, 4, 0.8), mat("bark", "#6b4a2b")); sphere("tree_crown", 1.1, (4, 4, 2.3), (1, 1, 0.9), mat("leaf", "#3f9b45"))
    # lighting: key sun, fill area, rim point
    bpy.ops.object.light_add(type="SUN", location=(4, -4, 6)); k = bpy.context.object; k.name = "key"; k.data.energy = env.get("sun", 2.2); k.rotation_euler = (math.radians(50), 0, math.radians(35))
    bpy.ops.object.light_add(type="AREA", location=(-4, -3, 3)); f = bpy.context.object; f.name = "fill"; f.data.energy = env.get("fill", 200); f.data.size = 4
    bpy.ops.object.light_add(type="POINT", location=(0, 4, 3)); r = bpy.context.object; r.name = "rim"; r.data.energy = env.get("rim", 300)
    w = bpy.context.scene.world or bpy.data.worlds.new("w"); bpy.context.scene.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = hexcol(env.get("sky", "#bfe3ff")); w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0

def set_key(obj, path, frame, value=None, index=-1):
    obj.keyframe_insert(data_path=path, frame=frame, index=index)

def animate(arm, action, frames, cx):
    """Keyframe a named action on the rig's pose bones. All angles in radians."""
    pb = arm.pose.bones; arm.animation_data_clear()
    for b in pb: b.rotation_mode = "XYZ"; b.rotation_euler = (0, 0, 0); b.location = (0, 0, 0)
    for f in range(1, frames + 1):
        t = (f - 1) / FPS
        if action == "walk":
            ph = t * 2 * math.pi * 1.5
            pb["leg_L"].rotation_euler.x = math.sin(ph) * 0.6; pb["leg_R"].rotation_euler.x = -math.sin(ph) * 0.6
            pb["arm_L"].rotation_euler.x = -math.sin(ph) * 0.5; pb["arm_R"].rotation_euler.x = math.sin(ph) * 0.5
            pb["root"].location = (0.6 * t, 0, abs(math.sin(ph)) * 0.06)
        elif action == "wave":
            pb["arm_R"].rotation_euler.z = 2.5 + math.sin(t * 2 * math.pi * 2) * 0.35
            pb["head"].rotation_euler.z = math.sin(t * 2 * math.pi) * 0.15
        elif action == "jump":
            pb["root"].location = (0, 0, max(0, math.sin(t * math.pi * 2)) * 0.5); pb["arm_L"].rotation_euler.z = -2.2; pb["arm_R"].rotation_euler.z = 2.2
        else:  # idle
            pb["spine"].rotation_euler.x = math.sin(t * 2 * math.pi * 0.5) * 0.04; pb["head"].rotation_euler.z = math.sin(t * 2 * math.pi * 0.3) * 0.1
        for b in pb:
            b.keyframe_insert("rotation_euler", frame=f); b.keyframe_insert("location", frame=f)

PRESETS = {"wide": ((0, -9, 2.6), 28), "medium": ((0, -5.5, 1.8), 40), "close": ((0, -3.2, 1.6), 55)}

def setup_camera(cam, shot, frames, target):
    c = shot.get("camera", {}); loc, focal = PRESETS[c.get("preset", "medium")]; focal = c.get("focal_mm", focal)
    cam.animation_data_clear(); cam.location = loc; cam.data.lens = focal
    cam.data.dof.use_dof = c.get("fstop") is not None
    if cam.data.dof.use_dof: cam.data.dof.aperture_fstop = c["fstop"]; cam.data.dof.focus_object = target
    cam.keyframe_insert("location", frame=1)
    move = c.get("move", "static")
    if move == "dolly_in": cam.location = (loc[0], loc[1] + 1.5, loc[2]); cam.keyframe_insert("location", frame=frames)
    elif move == "pan": cam.location = (loc[0] + 1.5, loc[1], loc[2]); cam.keyframe_insert("location", frame=frames)

def main():
    t0 = time.time(); sc = bpy.context.scene
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    sc.render.fps = FPS; sc.render.resolution_x, sc.render.resolution_y = spec.get("resolution", [320, 180]); sc.render.resolution_percentage = 100
    engine = spec.get("engine", "CYCLES"); sc.render.engine = engine; result["engine"] = engine
    if engine == "CYCLES":
        sc.cycles.samples = spec.get("samples", 8); sc.cycles.use_denoising = spec.get("denoise", False)
        dev = spec.get("device", "cpu"); sc.cycles.device = "CPU"
        if dev == "auto":
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for t in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = t; prefs.get_devices()
                    if any(d.type == t for d in prefs.devices):
                        for d in prefs.devices: d.use = d.type == t
                        sc.cycles.device = "GPU"; result["device"] = t; break
                except Exception: pass
    build_environment(spec["environment"])
    rigs = {}
    for c in spec["characters"]: rigs[c["name"]] = build_character(c)[0]
    bpy.ops.object.empty_add(location=(0, 0, 1.0)); target = bpy.context.object; target.name = "cam_target"
    bpy.ops.object.camera_add(); cam = bpy.context.object; cam.name = "camera"; sc.camera = cam
    tc = cam.constraints.new("TRACK_TO"); tc.target = target; tc.track_axis = "TRACK_NEGATIVE_Z"; tc.up_axis = "UP_Y"
    sc.render.image_settings.file_format = "PNG"; sc.view_settings.view_transform = "Standard"
    for shot in spec["shots"]:
        frames = shot["frames"]; sc.frame_start, sc.frame_end = 1, frames
        for name, rig in rigs.items(): animate(rig, shot.get("actions", {}).get(name, "idle"), frames, 0)
        setup_camera(cam, shot, frames, target)
        d = os.path.join(OUT, shot["id"]); os.makedirs(d, exist_ok=True); times = []; skipped = 0
        limit = spec.get("frame_limit") or frames
        for f in range(1, min(frames, limit) + 1):
            p = os.path.join(d, f"frame_{f:04d}.png")
            if os.path.exists(p) and os.path.getsize(p) > 0: skipped += 1; continue  # resumable
            sc.frame_set(f); sc.render.filepath = p; t1 = time.time()
            if spec.get("render", True): bpy.ops.render.render(write_still=True)
            times.append(time.time() - t1)
        mind = min((cam.location - Vector(o.location)).length for o in bpy.data.objects if o.type == "MESH")
        result["shots"][shot["id"]] = {"frames": frames, "rendered": len(times), "skipped_existing": skipped, "seconds_per_frame": round(sum(times) / len(times), 2) if times else None, "min_camera_distance_to_mesh_origin": round(mind, 2)}
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "scene.blend"))
    result["blend"] = os.path.join(OUT, "scene.blend"); result["total_seconds"] = round(time.time() - t0, 1)
    result["non_manifold_total"] = sum(a["non_manifold_edges"] for a in result["assets"].values())

try: main()
except Exception as e: result["errors"].append(traceback.format_exc())
json.dump(result, open(os.path.join(OUT, "result.json"), "w"), indent=2)
