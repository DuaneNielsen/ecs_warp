#version 450

layout(location = 0) in vec4 fragColor;
layout(location = 1) flat in uint fragWorldId;
layout(location = 2) in vec2 fragUV;      // For circle calculation (-1 to 1)
layout(location = 3) flat in uint fragShape;  // 0=tri, 1=quad, 2=circle

layout(location = 0) out vec4 outColor;

// Screen dimensions (must match config.py)
const float SCREEN_WIDTH = 1920.0;
const float SCREEN_HEIGHT = 1080.0;

void main() {
    // Calculate which cell in 4x4 grid this fragment should be in
    float cellWidth = SCREEN_WIDTH * 0.25;
    float cellHeight = SCREEN_HEIGHT * 0.25;

    uint col = fragWorldId & 3u;   // 0, 1, 2, or 3
    uint row = fragWorldId >> 2u;  // 0, 1, 2, or 3

    // Calculate expected bounds for this world_id
    float minX = col * cellWidth;
    float maxX = minX + cellWidth;
    float minY = row * cellHeight;
    float maxY = minY + cellHeight;

    // Discard fragments outside their cell
    if (gl_FragCoord.x < minX || gl_FragCoord.x >= maxX ||
        gl_FragCoord.y < minY || gl_FragCoord.y >= maxY) {
        discard;
    }

    // For circles, discard pixels outside radius
    if (fragShape == 2u) {
        float dist = length(fragUV);
        if (dist > 1.0) {
            discard;
        }
        // Smooth edge (anti-aliasing)
        float alpha = 1.0 - smoothstep(0.95, 1.0, dist);
        outColor = vec4(fragColor.rgb, fragColor.a * alpha);
    } else {
        // Triangle or quad - solid color
        outColor = fragColor;
    }
}
