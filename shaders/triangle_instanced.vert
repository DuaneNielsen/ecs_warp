#version 450

// Hardcoded triangle vertices (same as original)
vec2 positions[3] = vec2[](
    vec2(0.0, -0.5),
    vec2(0.5, 0.5),
    vec2(-0.5, 0.5)
);

// Different colors per instance
vec3 colors[4] = vec3[](
    vec3(1.0, 0.0, 0.0),  // Red
    vec3(0.0, 1.0, 0.0),  // Green
    vec3(0.0, 0.0, 1.0),  // Blue
    vec3(1.0, 1.0, 0.0)   // Yellow
);

layout(location = 0) out vec3 fragColor;

void main() {
    // Offset each instance horizontally and vertically
    vec2 offset = vec2(
        float(gl_InstanceIndex % 2) * 0.6 - 0.3,
        float(gl_InstanceIndex / 2) * 0.6 - 0.3
    );

    // Scale down and offset
    vec2 pos = positions[gl_VertexIndex] * 0.4 + offset;

    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = colors[gl_InstanceIndex % 4];
}
