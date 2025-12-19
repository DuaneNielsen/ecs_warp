"""Verify: Is the strided view just a pointer, not a copy?"""

import warp as wp
import numpy as np

wp.init()

# Create 3D array
data_3d = wp.zeros((4, 8, 2), dtype=wp.int32)

# Create strided views
x_view = data_3d[:, :, 0]
y_view = data_3d[:, :, 1]

print("Memory analysis:")
print(f"  data_3d ptr: {data_3d.ptr}")
print(f"  x_view ptr:  {x_view.ptr}")
print(f"  y_view ptr:  {y_view.ptr}")
print()
print(f"  data_3d strides: {data_3d.strides}")
print(f"  x_view strides:  {x_view.strides}")
print(f"  y_view strides:  {y_view.strides}")
print()

# Check if pointers are related
print(f"  x_view ptr == data_3d ptr: {x_view.ptr == data_3d.ptr}")
print(f"  y_view ptr - data_3d ptr: {y_view.ptr - data_3d.ptr} bytes")
print(f"  (expected 4 bytes = 1 int32 offset for y)")
print()

# Verify by mutation: modify via view, check original
@wp.kernel
def set_via_view(view: wp.array2d(dtype=wp.int32), val: int):
    i, j = wp.tid()
    view[i, j] = val

print("Mutation test:")
print(f"  Before: data_3d[0,0,:] = {data_3d.numpy()[0,0,:]}")

wp.launch(set_via_view, dim=(4, 8), inputs=[x_view, 42])
wp.synchronize()

print(f"  After setting x_view to 42:")
print(f"  data_3d[0,0,:] = {data_3d.numpy()[0,0,:]}")
print(f"  x changed: {data_3d.numpy()[0,0,0] == 42}")
print(f"  y unchanged: {data_3d.numpy()[0,0,1] == 0}")

if data_3d.numpy()[0,0,0] == 42 and data_3d.numpy()[0,0,1] == 0:
    print("\nSUCCESS: View is a pointer, not a copy!")
else:
    print("\nFAILED: Something unexpected happened")
