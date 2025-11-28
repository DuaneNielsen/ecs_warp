#version 450

// Instance data from storage buffer (48 bytes, std430 aligned)
struct InstanceData {
    vec2 position;   // 8 bytes (offset 0)
    vec2 scale;      // 8 bytes (offset 8)
    vec4 color;      // 16 bytes (offset 16)
    float world_id;  // 4 bytes (offset 32)
    float shape;     // 4 bytes (offset 36) - 0=triangle, 1=quad, 2=circle
    float _pad2;     // 4 bytes (offset 40)
    float _pad3;     // 4 bytes (offset 44) - total 48 bytes (multiple of 16)
};

layout(std430, set = 0, binding = 0) readonly buffer InstanceBuffer {
    InstanceData instances[];
};

// Triangle vertices (3 unique, repeated for 6 total)
vec2 tri_verts[6] = vec2[](
    vec2(0.0, -0.1),
    vec2(0.1, 0.1),
    vec2(-0.1, 0.1),
    vec2(0.0, -0.1),  // Repeat for vertices 3-5
    vec2(0.1, 0.1),
    vec2(-0.1, 0.1)
);

// Quad vertices (6 vertices = 2 triangles forming a square)
vec2 quad_verts[6] = vec2[](
    vec2(-0.1, -0.1),
    vec2(0.1, -0.1),
    vec2(0.1, 0.1),
    vec2(-0.1, -0.1),
    vec2(0.1, 0.1),
    vec2(-0.1, 0.1)
);

// Circle quad vertices (larger, with UV from -1 to 1 for circle calculation)
vec2 circle_verts[6] = vec2[](
    vec2(-1.0, -1.0),
    vec2(1.0, -1.0),
    vec2(1.0, 1.0),
    vec2(-1.0, -1.0),
    vec2(1.0, 1.0),
    vec2(-1.0, 1.0)
);

// Aspect ratio correction for circles (1920/1080 = 16/9)
const float ASPECT_RATIO = 1920.0 / 1080.0;

layout(location = 0) out vec4 fragColor;
layout(location = 1) flat out uint fragWorldId;
layout(location = 2) out vec2 fragUV;      // For circle calculation
layout(location = 3) flat out uint fragShape;  // Pass shape to fragment shader

void main() {
    InstanceData inst = instances[gl_InstanceIndex];
    uint shape = uint(inst.shape);

    vec2 vert;
    vec2 uv = vec2(0.0);  // Default UV (unused for tri/quad)

    if (shape == 0u) {
        // Triangle
        vert = tri_verts[gl_VertexIndex];
    } else if (shape == 1u) {
        // Quad (rectangle)
        vert = quad_verts[gl_VertexIndex];
    } else {
        // Circle (shape == 2)
        vert = circle_verts[gl_VertexIndex];
        uv = vert;  // UV for circle ranges -1 to 1
        vert *= 0.1;  // Scale down to match other shapes
    }

    // Apply instance scale and position
    vec2 pos;
    if (shape == 2u) {
        // Circle: correct for aspect ratio to keep circles round
        vec2 aspectScale = vec2(1.0 / ASPECT_RATIO, 1.0);
        pos = vert * inst.scale * aspectScale + inst.position;
    } else {
        // Triangle/Quad: direct scaling
        pos = vert * inst.scale + inst.position;
    }

    // Map to 4x4 grid based on world_id (0-15)
    uint wid = uint(inst.world_id);
    float col = float(wid & 3u);   // 0, 1, 2, or 3
    float row = float(wid >> 2u);  // 0, 1, 2, or 3

    // Scale to quarter size and offset to cell
    pos = pos * 0.25;
    pos.x += (col - 1.5) * 0.5;  // -0.75, -0.25, +0.25, +0.75
    pos.y += (row - 1.5) * 0.5;

    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
    fragWorldId = wid;
    fragUV = uv;
    fragShape = shape;
}
