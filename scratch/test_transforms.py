"""Test Warp transform component access."""
import warp as wp
wp.init()


@wp.kernel
def test_transform_access(transforms: wp.array(dtype=wp.transform)):
    tid = wp.tid()
    t = transforms[tid]

    # Read position and rotation
    pos = wp.transform_get_translation(t)
    rot = wp.transform_get_rotation(t)

    # Modify position (2D physics in X-Z plane)
    new_pos = wp.vec3(pos[0] + 1.0, pos[1], pos[2] + 1.0)
    transforms[tid] = wp.transform(new_pos, rot)


transforms = wp.zeros(10, dtype=wp.transform, device='cuda')
wp.launch(test_transform_access, dim=10, inputs=[transforms], device='cuda')
wp.synchronize()

print('Transform component access works!')
result = transforms.numpy()
print(f"Position after update: ({result[0][0]}, {result[0][1]}, {result[0][2]})")
