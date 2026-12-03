bl_info = {
    "name": "Cursor to Cursor: Raycast",
    "author": "Person",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "3D View",
    "description": "Raycast from mouse cursor and place 3D cursor on the collision point",
    "category": "3D View",
}

import bpy
from bpy_extras import view3d_utils

# ------------------------------------------------------------------------
# Core raycast utility
# ------------------------------------------------------------------------

def raycast_scene(context, event):
    """Raycast from the mouse into the scene and return hit location."""
    region = context.region
    rv3d = context.region_data
    coord = (event.mouse_region_x, event.mouse_region_y)

    # Get view vector and ray origin from 2D mouse coords. [web:5][web:9]
    view_vector = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)

    # Use the depsgraph-based scene.ray_cast API (Blender 2.8+ and 5.x). [web:9]
    depsgraph = context.evaluated_depsgraph_get()
    hit, loc, normal, face_index, hit_obj, matrix = context.scene.ray_cast(
        depsgraph, ray_origin, view_vector
    )

    if hit:
        return loc
    return None

# ------------------------------------------------------------------------
# Operator: Cursor to Cursor Raycast
# ------------------------------------------------------------------------

class VIEW3D_OT_cursor_to_cursor_raycast(bpy.types.Operator):
    """Raycast from mouse and place 3D cursor at collision point."""
    bl_idname = "view3d.cursor_to_cursor_raycast"
    bl_label = "Cursor to Cursor: Raycast"
    bl_options = {"REGISTER", "UNDO"}

    # Make this a simple modal operator so it can be bound to a key directly. [web:5]
    def modal(self, context, event):
        # Allow navigation to pass through. [web:5]
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}

        # On left mouse click, perform raycast and set cursor.
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            hit_loc = raycast_scene(context, event)
            if hit_loc is not None:
                context.scene.cursor.location = hit_loc  # Set 3D cursor position. [web:5][web:10]
            return {"FINISHED"}

        # Cancel on ESC / right mouse.
        if event.type in {"RIGHTMOUSE", "ESC"}:
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}

    def invoke(self, context, event):
        # Only work in a 3D View. [web:5]
        if context.space_data.type == "VIEW_3D":
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        else:
            self.report({"WARNING"}, "Active space must be a View3D")
            return {"CANCELLED"}

# ------------------------------------------------------------------------
# Keymap registration
# ------------------------------------------------------------------------

addon_keymaps = []

def register_keymap():
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if not kc:
        return

    # Add binding in the 3D View global keymap. [web:3]
    km = kc.keymaps.new(name="3D View", space_type="VIEW_3D", region_type="WINDOW")

    # Example: Shift+S, C (sequence) to mimic "Cursor to Cursor:" style.
    # You can change type/value/modifiers as desired.
    kmi = km.keymap_items.new(
        VIEW3D_OT_cursor_to_cursor_raycast.bl_idname,
        type="C",
        value="PRESS",
        ctrl=False,
        alt=False,
        shift=True,
    )

    addon_keymaps.append((km, kmi))

def unregister_keymap():
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if not kc:
        return

    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

# ------------------------------------------------------------------------
# Registration
# ------------------------------------------------------------------------

classes = (
    VIEW3D_OT_cursor_to_cursor_raycast,
)

def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    register_keymap()

def unregister():
    unregister_keymap()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

if __name__ == "__main__":
    register()