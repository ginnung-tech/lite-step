# The factor test harness's Godot side (README "Rendering"): builds a test scene from a job JSON, renders every
# camera into a PNG, and writes back what Godot used, so the harness never trusts its own conversion:
#   cameras.godot.json: per camera its global basis (columns x, y, z) and origin in Godot's world (Y up), the
#   vertical field of view, the image size, and unproject_position of every check point (Godot pixels: the
#   top-left corner of the image is (0, 0), so a pixel's centre is at +0.5).
#   scene.glb: the scene's meshes (glTF, Y up: the Godot world as it is; T_project_godot is in scene.json).
# Post-processing that would change pixels is off (TAA, FXAA, MSAA, glow, auto exposure, motion blur); the
# harness adds noise afterwards, in Python.
extends SceneTree

var job: Dictionary
var out_dir: String


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 1:
		_fail("usage: godot --path tools/factortest/godot -s render.gd -- <job.json>")
		return
	var text := FileAccess.get_file_as_string(args[0])
	var parsed = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		_fail("job %s is not a JSON object" % args[0])
		return
	job = parsed
	out_dir = job["out"]
	DirAccess.make_dir_recursive_absolute(out_dir)
	_run.call_deferred()


func _fail(msg: String) -> void:
	printerr("factortest render: ", msg)
	quit(1)


func _v3(a) -> Vector3:
	return Vector3(float(a[0]), float(a[1]), float(a[2]))


func _run() -> void:
	var w := int(job["image"]["width"])
	var h := int(job["image"]["height"])
	var vp := SubViewport.new()
	vp.size = Vector2i(w, h)
	vp.own_world_3d = true
	vp.msaa_3d = Viewport.MSAA_DISABLED
	vp.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
	vp.use_taa = false
	vp.use_debanding = false
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	root.add_child(vp)

	var world := Node3D.new()
	world.name = "scene"
	vp.add_child(world)
	await _build(world)

	var cam := Camera3D.new()
	cam.keep_aspect = Camera3D.KEEP_HEIGHT
	cam.fov = float(job["image"]["fovY"])
	cam.near = 0.05
	cam.far = float(job["image"].get("far", 500.0))  # L4 looks at a 157 m dome from 300 m
	vp.add_child(cam)
	cam.current = true

	var checks: Array = job.get("checkPoints", [])
	var rows: Array = []
	for c in job["cameras"]:
		var b: Array = c["basis"]  # columns x, y, z
		cam.global_transform = Transform3D(Basis(_v3(b[0]), _v3(b[1]), _v3(b[2])), _v3(c["origin"]))
		# two frames: the first may still carry the previous camera's pose in flight
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var img := vp.get_texture().get_image()
		var path: String = out_dir.path_join("%s.png" % c["id"])
		var err := img.save_png(path)
		if err != OK:
			_fail("could not write %s (error %d)" % [path, err])
			return
		var t := cam.global_transform
		var pix: Array = []
		var behind: Array = []
		for p in checks:
			var q := _v3(p)
			var uv := cam.unproject_position(q)
			pix.append([uv.x, uv.y])
			behind.append(cam.is_position_behind(q))
		rows.append({
			"id": c["id"],
			"basis": [[t.basis.x.x, t.basis.x.y, t.basis.x.z], [t.basis.y.x, t.basis.y.y, t.basis.y.z],
				[t.basis.z.x, t.basis.z.y, t.basis.z.z]],
			"origin": [t.origin.x, t.origin.y, t.origin.z],
			"image": [img.get_width(), img.get_height()],
			"fovY": cam.fov,
			"keepAspect": "KEEP_HEIGHT",
			"checkPixels": pix,
			"checkBehind": behind,
		})
		print("factortest render: ", c["id"])

	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err2 := doc.append_from_scene(world, state)
	if err2 == OK:
		err2 = doc.write_to_filesystem(state, out_dir.path_join("scene.glb"))
	if err2 != OK:
		_fail("glb export failed (error %d)" % err2)
		return

	var f := FileAccess.open(out_dir.path_join("cameras.godot.json"), FileAccess.WRITE)
	f.store_string(JSON.stringify({"godot": Engine.get_version_info()["string"], "cameras": rows}, "  "))
	f.close()
	quit(0)


func _build(world: Node3D) -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	# A drone sees past the ground's edge: the sky's lower half takes the ground's colour there (ground.skyBelow,
	# sRGB 0..1), so the edge melts into the horizon. It lights the scene from below too, so it is opt-in.
	var below: Variant = job["ground"].get("skyBelow")
	if below != null:
		var c := Color(float(below[0]), float(below[1]), float(below[2]))
		sm.ground_bottom_color = c
		sm.ground_horizon_color = c
	sky.sky_material = sm
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	env.glow_enabled = false
	env.ssao_enabled = false
	env.ssr_enabled = false
	env.sdfgi_enabled = false
	var we := WorldEnvironment.new()
	we.environment = env
	var attrs := CameraAttributesPractical.new()
	attrs.auto_exposure_enabled = false
	attrs.dof_blur_far_enabled = false
	attrs.dof_blur_near_enabled = false
	we.camera_attributes = attrs
	world.add_child(we)

	var sun := DirectionalLight3D.new()
	var s: Dictionary = job["sun"]
	sun.rotation_degrees = Vector3(float(s["pitch"]), float(s["yaw"]), 0.0)
	sun.light_energy = float(s.get("energy", 1.0))
	sun.shadow_enabled = bool(s.get("shadow", true))  # false: the shadow check's unshadowed twin
	# The shadow edge must lie where the sun puts it (shadow_check.py): Godot's defaults (bias 0.1, normal bias 1.0,
	# four PSSM splits over 100 m, a 4096 map, soft PCF) pull the edge about 2 cm in, which an agent reads as the
	# sun 89 s later. One orthogonal map over the scene, a hard edge and no normal bias (it moves the receiver's lookup
	# along its normal, which is what pulled the edge in). Nothing needs a bias against acne: the ground casts no
	# shadow and everything else casts from its back faces only (_cast_from_back).
	sun.shadow_bias = float(s.get("shadowBias", 0.02))
	sun.shadow_normal_bias = float(s.get("shadowNormalBias", 0.0))
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.directional_shadow_max_distance = float(s.get("shadowMaxDistance", 60.0))
	sun.shadow_blur = 0.0
	world.add_child(sun)

	# The ground: always present, textured with FastNoiseLite so it has features at capture distance.
	var g: Dictionary = job["ground"]
	var noise := FastNoiseLite.new()
	noise.seed = int(g["seed"])
	noise.frequency = float(g["frequency"])
	noise.fractal_octaves = 5
	var tex := NoiseTexture2D.new()
	tex.width = int(g["texturePx"])
	tex.height = int(g["texturePx"])
	tex.seamless = true
	tex.generate_mipmaps = true
	tex.noise = noise
	await tex.changed
	var gm := StandardMaterial3D.new()
	gm.albedo_texture = tex
	gm.uv1_scale = Vector3(float(g["tiles"]), float(g["tiles"]), 1.0)
	gm.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	var gp := PlaneMesh.new()
	gp.size = Vector2(float(g["size"]), float(g["size"]))
	# A ground seen from a drone: the fine tiles average to grey a few hundred metres off, so a second noise,
	# tiled coarsely, is multiplied in (its own seed and UV2), and it still has features from 300 m up.
	if g.has("coarseTiles"):
		var coarse_noise := FastNoiseLite.new()
		coarse_noise.seed = int(g["seed"]) + 7919
		coarse_noise.frequency = float(g["frequency"])
		coarse_noise.fractal_octaves = 5
		var coarse := NoiseTexture2D.new()
		coarse.width = int(g["texturePx"])
		coarse.height = int(g["texturePx"])
		coarse.seamless = true
		coarse.generate_mipmaps = true
		coarse.noise = coarse_noise
		# Faint: it darkens by at most a quarter, so no patch of it reads as a shadow.
		var ramp := Gradient.new()
		ramp.set_color(0, Color(0.75, 0.75, 0.75))
		ramp.set_color(1, Color(1.0, 1.0, 1.0))
		coarse.color_ramp = ramp
		await coarse.changed
		gm.detail_enabled = true
		gm.detail_albedo = coarse
		gm.detail_blend_mode = BaseMaterial3D.BLEND_MODE_MUL
		gm.detail_uv_layer = BaseMaterial3D.DETAIL_UV_2
		gm.uv2_scale = Vector3(float(g["coarseTiles"]), float(g["coarseTiles"]), 1.0)
		gp.add_uv2 = true
	gp.material = gm
	var ground := MeshInstance3D.new()
	ground.name = "ground"
	ground.mesh = gp
	# The ground casts no shadow (nothing lies under it): a plane at a low sun shadowing itself is where the acne was.
	ground.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	world.add_child(ground)

	# Textured quads (L0: the marker board; L1: the building's walls and roofs, each with its basis). PlaneMesh lies in XZ facing +Y; its UV (0, 0) is the -X, -Z
	# corner, so the picture's top row is at Godot -Z, the project's +Y.
	for q in job.get("quads", []):
		# The mip chain comes ready-made, averaged in linear light (scene.py mip_chain): Image.generate_mipmaps
		# averages the stored sRGB values, which moves black-to-white edges at the coarse levels.
		var mips: Dictionary = q["mips"]
		var data := FileAccess.get_file_as_bytes(mips["file"])
		if data.is_empty():
			_fail("could not read %s" % mips["file"])
			return
		var img := Image.create_from_data(int(mips["width"]), int(mips["height"]), true, Image.FORMAT_RGB8, data)
		if img == null or img.get_mipmap_count() + 1 != int(mips["levels"]):
			_fail("the mip chain of %s does not fit Godot's layout" % q["image"])
			return
		var qm := StandardMaterial3D.new()
		qm.albedo_texture = ImageTexture.create_from_image(img)
		qm.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
		var pm := PlaneMesh.new()
		pm.size = Vector2(float(q["size"][0]), float(q["size"][1]))
		pm.material = qm
		var mi := MeshInstance3D.new()
		mi.name = q["id"]
		mi.mesh = pm
		if q.has("basis"):
			# Turned (L1's faces): columns X (the picture's right), Y (the side it faces), Z (down the picture).
			var b: Array = q["basis"]
			mi.basis = Basis(_v3(b[0]), _v3(b[1]), _v3(b[2]))
		mi.position = _v3(q["centre"])
		world.add_child(mi)
		_cast_from_back(world, mi)

	# Spheres (L3): a SphereMesh fine enough that its outline is within about a millimetre of the true sphere
	# (256 segments: the chord sags r(1 - cos(pi/256)), 0.2 mm at r = 3 m), its picture wrapped equirectangular.
	for sp in job.get("spheres", []):
		var sm_mips: Dictionary = sp["mips"]
		var sdata := FileAccess.get_file_as_bytes(sm_mips["file"])
		if sdata.is_empty():
			_fail("could not read %s" % sm_mips["file"])
			return
		var simg := Image.create_from_data(int(sm_mips["width"]), int(sm_mips["height"]), true, Image.FORMAT_RGB8, sdata)
		if simg == null or simg.get_mipmap_count() + 1 != int(sm_mips["levels"]):
			_fail("the mip chain of %s does not fit Godot's layout" % sp["image"])
			return
		var smat := StandardMaterial3D.new()
		smat.albedo_texture = ImageTexture.create_from_image(simg)
		smat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
		var smesh := SphereMesh.new()
		smesh.radius = float(sp["radius"])
		smesh.height = 2.0 * float(sp["radius"])
		smesh.radial_segments = 256
		smesh.rings = 128
		smesh.material = smat
		var smi := MeshInstance3D.new()
		smi.name = sp["id"]
		smi.mesh = smesh
		smi.position = _v3(sp["centre"])
		world.add_child(smi)
		_cast_from_back(world, smi)


# A mesh casts its shadow from its back faces only: a twin drawn into the shadow map alone, front faces culled. A
# face the sun lights then never shadows itself (no acne, so no bias that moves the edge), and a closed solid's
# shadow is still bounded by its full silhouette, where its lit and unlit faces meet.
func _cast_from_back(world: Node3D, mi: MeshInstance3D) -> void:
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var twin := MeshInstance3D.new()
	twin.name = mi.name + "-shadow"
	twin.mesh = mi.mesh
	twin.transform = mi.transform
	var m := StandardMaterial3D.new()
	m.cull_mode = BaseMaterial3D.CULL_FRONT
	twin.material_override = m
	twin.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
	world.add_child(twin)
