"""GLSL 330 Core shaders for shadow mapping, 3D lighting, highlights, backdrop, and HUD."""

SHADOW_VERTEX = """
#version 330 core
in vec3 in_pos;
uniform mat4 u_light_vp;
uniform mat4 u_model;

void main() {
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAGMENT = """
#version 330 core
void main() {
}
"""

SCENE_VERTEX = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;

uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
uniform mat4 u_light_vp;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec2 v_uv;
out vec4 v_light_pos;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_world_norm = normalize(mat3(transpose(inverse(u_model))) * in_norm);
    v_uv = in_uv;
    v_light_pos = u_light_vp * world;
    gl_Position = u_proj * u_view * world;
}
"""

SCENE_FRAGMENT = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec2 v_uv;
in vec4 v_light_pos;

uniform sampler2D u_tex;
uniform sampler2D u_shadow_map;
uniform int u_use_tex;
uniform vec3 u_color;
uniform vec3 u_emissive;
uniform float u_spec_strength;
uniform float u_shininess;
uniform float u_rim_strength;
uniform float u_alpha;
uniform vec3 u_cam_pos;
uniform vec3 u_light_dir;

out vec4 frag_color;

float calc_shadow(vec4 light_pos, vec3 N, vec3 L) {
    vec3 proj = light_pos.xyz / light_pos.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 0.0;
    }
    float bias = max(0.0026 * (1.0 - max(dot(N, L), 0.0)), 0.00055);
    vec2 texel_size = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float shadow = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float pcf_depth = texture(u_shadow_map, proj.xy + vec2(x, y) * texel_size).r;
            shadow += (proj.z - bias > pcf_depth) ? 1.0 : 0.0;
        }
    }
    return shadow / 9.0;
}

void main() {
    vec3 base = u_color;
    if (u_use_tex == 1) {
        base *= texture(u_tex, v_uv).rgb;
    }

    vec3 N = normalize(v_world_norm);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_light_dir);
    vec3 H = normalize(L + V);

    // Key warm directional light with 3x3 PCF shadows.
    float diff_key = max(dot(N, L), 0.0);
    float spec_key = pow(max(dot(N, H), 0.0), u_shininess) * u_spec_strength * step(0.001, diff_key);
    float shadow = calc_shadow(v_light_pos, N, L);

    vec3 key_color = vec3(1.04, 0.99, 0.91);
    vec3 lit_key = (1.0 - shadow * 0.72) * key_color * (base * diff_key * 0.85 + vec3(spec_key) * 0.55);

    // Soft cool fill light from opposite side.
    vec3 L_fill = normalize(vec3(0.55, 0.45, -0.55));
    vec3 H_fill = normalize(L_fill + V);
    float diff_fill = max(dot(N, L_fill), 0.0);
    float spec_fill = pow(max(dot(N, H_fill), 0.0), u_shininess * 0.6) * u_spec_strength * 0.25;
    vec3 fill_color = vec3(0.58, 0.68, 0.84);
    vec3 lit_fill = fill_color * (base * diff_fill * 0.30 + vec3(spec_fill) * 0.25);

    // Hemisphere ambient.
    float hemi = N.y * 0.5 + 0.5;
    vec3 ambient_col = mix(vec3(0.18, 0.16, 0.15), vec3(0.32, 0.34, 0.38), hemi);
    vec3 ambient = base * ambient_col;

    // Subtle Fresnel rim light to separate dark silhouettes cleanly.
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 rim = vec3(0.75, 0.82, 0.95) * fresnel * u_rim_strength;

    vec3 color = ambient + lit_key + lit_fill + rim + u_emissive;
    // Gentle tone compression + sRGB-friendly gamma lift.
    color = color / (color + vec3(0.32)) * 1.24;
    frag_color = vec4(clamp(color, 0.0, 1.0), u_alpha);
}
"""

HIGHLIGHT_VERTEX = """
#version 330 core
in vec3 in_pos;
in vec2 in_uv;

uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;

out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = u_proj * u_view * u_model * vec4(in_pos, 1.0);
}
"""

HIGHLIGHT_FRAGMENT = """
#version 330 core
in vec2 v_uv;

uniform int u_kind;     // 0=fill+border, 1=move dot, 2=capture ring, 3=check glow, 4=hover frame
uniform vec4 u_color;
uniform float u_pulse;

out vec4 frag_color;

void main() {
    vec2 p = v_uv * 2.0 - 1.0;
    float d_box = max(abs(p.x), abs(p.y));
    float d_rad = length(p);
    float alpha = 0.0;

    if (u_kind == 0) {
        float border = smoothstep(0.78, 0.88, d_box) * (1.0 - smoothstep(0.95, 1.0, d_box));
        float fill = 0.34 * (1.0 - smoothstep(0.88, 0.98, d_box));
        alpha = max(fill, border * 0.92);
    } else if (u_kind == 1) {
        float r = 0.25 + 0.02 * u_pulse;
        float dot_core = 1.0 - smoothstep(r - 0.05, r + 0.04, d_rad);
        float halo = (1.0 - smoothstep(r, r + 0.20, d_rad)) * 0.35;
        alpha = max(dot_core * 0.88, halo);
    } else if (u_kind == 2) {
        float ring = smoothstep(0.56, 0.64, d_rad) * (1.0 - smoothstep(0.76, 0.84, d_rad));
        float corner_glow = smoothstep(0.74, 0.90, d_box) * (1.0 - smoothstep(0.95, 1.0, d_box)) * 0.45;
        alpha = max(ring * 0.92, corner_glow);
    } else if (u_kind == 3) {
        float glow = (1.0 - smoothstep(0.10, 0.96, d_rad)) * (0.65 + 0.35 * u_pulse);
        alpha = glow * 0.95;
    } else {
        float edge = smoothstep(0.84, 0.90, d_box) * (1.0 - smoothstep(0.96, 1.0, d_box));
        alpha = edge * 0.88;
    }

    if (alpha < 0.01) {
        discard;
    }
    frag_color = vec4(u_color.rgb, u_color.a * alpha);
}
"""

BACKDROP_VERTEX = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;

void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.999, 1.0);
}
"""

BACKDROP_FRAGMENT = """
#version 330 core
in vec2 v_uv;
uniform vec3 u_bg_top;
uniform vec3 u_bg_bottom;
out vec4 frag_color;

void main() {
    float dist = length((v_uv - vec2(0.42, 0.52)) * vec2(1.2, 1.0));
    float grad = clamp(v_uv.y * 0.72 + (1.0 - dist) * 0.38, 0.0, 1.0);
    vec3 col = mix(u_bg_bottom, u_bg_top, grad);
    frag_color = vec4(col, 1.0);
}
"""

HUD_VERTEX = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

HUD_FRAGMENT = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_hud_tex;
out vec4 frag_color;

void main() {
    vec4 tex = texture(u_hud_tex, v_uv);
    if (tex.a < 0.004) {
        discard;
    }
    frag_color = tex;
}
"""
