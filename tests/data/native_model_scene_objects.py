# Records the order of scene.objects and a collection's all_objects for tests/data/native_model_scene_objects.json.
#   bl -b --factory-startup --python tests/data/native_model_scene_objects.py -- OUT.json
import bpy, json, sys
D = bpy.data; sc = bpy.context.scene
for o in list(D.objects): D.objects.remove(o)
mk = lambda n: D.objects.new(n, None)
a, b, c, d, e = (mk(n) for n in ("zeta", "alpha", "Mid", "beta", "_x"))
A = D.collections.new("A"); B = D.collections.new("B"); C = D.collections.new("C")
sc.collection.children.link(B); sc.collection.children.link(A); A.children.link(C)
sc.collection.objects.link(a)
B.objects.link(d); B.objects.link(c)
A.objects.link(b); A.objects.link(d)
C.objects.link(e)
sc.collection.objects.link(e)
json.dump({"scene_objects": [o.name for o in sc.objects], "A_all": [o.name for o in A.all_objects]}, open(sys.argv[-1], "w"))
