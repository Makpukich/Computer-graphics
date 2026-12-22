#define _CRT_SECURE_NO_WARNINGS

#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

namespace {

constexpr const char* kTexturePath = "textures/texture.png";
constexpr const char* kFloorTexturePath = "textures/floor.png";
constexpr uint32_t kObjectCount = 3;
constexpr uint32_t kIndexCount = 60;
constexpr uint32_t kFloorIndexCount = 6;
constexpr uint32_t kShadowSize = 2048;
constexpr VkFormat kShadowFormat = VK_FORMAT_D32_SFLOAT;
constexpr float kLightDistance = 20.0f;
constexpr float kDeg2Rad = 3.14159265358979f / 180.0f;

struct State {
    float cam_pos[3] = {0.0f, 3.0f, 10.0f};
    float cam_yaw = 0.0f;
    float cam_pitch = -15.0f;
    float fov = 45.0f;

    float rot[3] = {20.0f, 30.0f, 0.0f};
    bool auto_rotate = false;

    float light_dir[3] = {-0.4f, -0.7f, -0.6f};
    float light_color[3] = {1.0f, 1.0f, 1.0f};
    float light_intensity = 1.0f;
    float ambient[3] = {0.15f, 0.15f, 0.18f};

    float specular[3] = {0.5f, 0.5f, 0.5f};
    float shininess = 32.0f;

    float shadow_size = 12.0f;
    float shadow_bias = 0.001f;
};

struct Vertex {
    float pos[3];
    float normal[3];
    float uv[2];
};

struct SceneData {
    float viewproj[16];
    float light_viewproj[16];
    float camera_pos[4];
    float light_dir[4];
    float light_color[4];
    float ambient[4];
    float shadow_params[4];
};

struct ModelProps {
    float model[16];
    float specular[4];
};

struct Vec {
    float x, y, z;
};

struct Buf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    void* mapped = nullptr;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

State state;
SceneData scene;
std::vector<uint8_t> model_data;
VkDeviceSize model_stride = 0;

Buf vertex_buf, index_buf, scene_buf, model_buf;

Texture tex_object, tex_floor;

VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_alloc = nullptr;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;

VkDescriptorSetLayout set_layout_a = VK_NULL_HANDLE;
VkDescriptorSetLayout set_layout_b = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet set_a = VK_NULL_HANDLE;
VkDescriptorSet set_b[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipelineLayout shadow_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

Vec sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec normalize(Vec a) {
    float l = std::sqrt(dot(a, a));
    return l > 1e-8f ? Vec{a.x / l, a.y / l, a.z / l} : Vec{0.0f, 1.0f, 0.0f};
}

void identity(float* m) {
    for (int i = 0; i < 16; ++i) m[i] = (i % 5 == 0) ? 1.0f : 0.0f;
}

void mul(const float* a, const float* b, float* r) {
    float t[16];
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + row] * b[c * 4 + k];
            t[c * 4 + row] = s;
        }
    for (int i = 0; i < 16; ++i) r[i] = t[i];
}

void translation(float x, float y, float z, float* m) {
    identity(m);
    m[12] = x; m[13] = y; m[14] = z;
}

void scaling(float x, float y, float z, float* m) {
    identity(m);
    m[0] = x; m[5] = y; m[10] = z;
}

void rotation_x(float a, float* m) {
    identity(m);
    float c = std::cos(a), s = std::sin(a);
    m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
}

void rotation_y(float a, float* m) {
    identity(m);
    float c = std::cos(a), s = std::sin(a);
    m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
}

void rotation_z(float a, float* m) {
    identity(m);
    float c = std::cos(a), s = std::sin(a);
    m[0] = c; m[1] = s; m[4] = -s; m[5] = c;
}

void perspective_matrix(float fov, float aspect, float n, float f, float* m) {
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    float k = 1.0f / std::tan(fov * 0.5f);
    m[0] = k / aspect;
    m[5] = -k;
    m[10] = f / (n - f);
    m[11] = -1.0f;
    m[14] = n * f / (n - f);
}

void ortho_matrix(float h, float aspect, float n, float f, float* m) {
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    float w = h * aspect;
    m[0] = 1.0f / w;
    m[5] = -1.0f / h;
    m[10] = 1.0f / (n - f);
    m[14] = n / (n - f);
    m[15] = 1.0f;
}

void look_at(Vec eye, Vec target, Vec up, float* m) {
    Vec f = normalize(sub(target, eye));
    Vec s = normalize(cross(f, up));
    Vec u = cross(s, f);
    identity(m);
    m[0] = s.x; m[4] = s.y; m[8] = s.z;
    m[1] = u.x; m[5] = u.y; m[9] = u.z;
    m[2] = -f.x; m[6] = -f.y; m[10] = -f.z;
    m[12] = -dot(s, eye);
    m[13] = -dot(u, eye);
    m[14] = dot(f, eye);
}

VkShaderModule load_shader(VkDevice device, const char* path) {
    FILE* file = std::fopen(path, "rb");
    if (!file) return VK_NULL_HANDLE;
    std::fseek(file, 0, SEEK_END);
    size_t size = static_cast<size_t>(std::ftell(file));
    std::fseek(file, 0, SEEK_SET);
    std::vector<char> code(size);
    std::fread(code.data(), 1, size, file);
    std::fclose(file);

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &info, nullptr, &module);
    return module;
}

bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host, Buf& out) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc{};
    if (host) {
        alloc.usage = VMA_MEMORY_USAGE_AUTO;
        alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } else {
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    }

    VmaAllocationInfo result{};
    if (vmaCreateBuffer(graphics::internal::context.allocator, &info, &alloc, &out.buffer, &out.alloc, &result) != VK_SUCCESS)
        return false;
    out.mapped = result.pMappedData;
    return true;
}

void destroy_buffer(Buf& b) {
    if (b.buffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(graphics::internal::context.allocator, b.buffer, b.alloc);
    b = Buf{};
}

template <class F>
bool immediate(F&& record) {
    auto& ctx = graphics::internal::context;

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = ctx.graphics_queue_index;
    VkCommandPool pool;
    if (vkCreateCommandPool(ctx.device, &pool_info, nullptr, &pool) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx.device, &alloc, &cmd);

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    record(cmd);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    VkResult result = vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyCommandPool(ctx.device, pool, nullptr);
    return result == VK_SUCCESS;
}

bool upload_buffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buf& out) {
    auto& ctx = graphics::internal::context;

    Buf staging;
    if (!create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, staging)) return false;
    std::memcpy(staging.mapped, data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.allocator, staging.alloc, 0, VK_WHOLE_SIZE);

    if (!create_buffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, out)) {
        destroy_buffer(staging);
        return false;
    }

    bool ok = immediate([&](VkCommandBuffer cmd) {
        VkBufferCopy region{0, 0, size};
        vkCmdCopyBuffer(cmd, staging.buffer, out.buffer, 1, &region);
    });

    destroy_buffer(staging);
    return ok;
}

bool upload_texture(const char* path, Texture& tex) {
    auto& ctx = graphics::internal::context;

    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = stbi_load(path, &w, &h, &channels, 4);
    if (!pixels) {
        std::cerr << "Failed to load texture " << path << ": " << stbi_failure_reason() << '\n';
        return false;
    }
    VkDeviceSize size = static_cast<VkDeviceSize>(w) * static_cast<VkDeviceSize>(h) * 4;

    Buf staging;
    if (!create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, staging)) {
        stbi_image_free(pixels);
        return false;
    }
    std::memcpy(staging.mapped, pixels, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.allocator, staging.alloc, 0, VK_WHOLE_SIZE);
    stbi_image_free(pixels);

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R8G8B8A8_SRGB;
    image_info.extent = {static_cast<uint32_t>(w), static_cast<uint32_t>(h), 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    if (vmaCreateImage(ctx.allocator, &image_info, &alloc_info, &tex.image, &tex.alloc, nullptr) != VK_SUCCESS) {
        destroy_buffer(staging);
        return false;
    }

    bool ok = immediate([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = tex.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {static_cast<uint32_t>(w), static_cast<uint32_t>(h), 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
    });

    destroy_buffer(staging);
    if (!ok) return false;

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = tex.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_SRGB;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &view_info, nullptr, &tex.view) != VK_SUCCESS) return false;

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.maxLod = 0.0f;
    return vkCreateSampler(ctx.device, &sampler_info, nullptr, &tex.sampler) == VK_SUCCESS;
}

void destroy_texture(Texture& tex) {
    auto& ctx = graphics::internal::context;
    if (tex.sampler != VK_NULL_HANDLE) vkDestroySampler(ctx.device, tex.sampler, nullptr);
    if (tex.view != VK_NULL_HANDLE) vkDestroyImageView(ctx.device, tex.view, nullptr);
    if (tex.image != VK_NULL_HANDLE) vmaDestroyImage(ctx.allocator, tex.image, tex.alloc);
    tex = Texture{};
}

bool create_shadow_map() {
    auto& ctx = graphics::internal::context;

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = kShadowFormat;
    image_info.extent = {kShadowSize, kShadowSize, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(ctx.allocator, &image_info, &alloc_info, &shadow_image, &shadow_alloc, nullptr) != VK_SUCCESS)
        return false;

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = shadow_image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = kShadowFormat;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &view_info, nullptr, &shadow_view) != VK_SUCCESS) return false;

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sampler_info.compareEnable = VK_TRUE;
    sampler_info.compareOp = VK_COMPARE_OP_LESS;
    sampler_info.maxLod = 0.0f;
    return vkCreateSampler(ctx.device, &sampler_info, nullptr, &shadow_sampler) == VK_SUCCESS;
}

void shadow_barrier(VkCommandBuffer cmd, VkImageLayout old_layout, VkImageLayout new_layout,
                    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                    VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = shadow_image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void build_icosahedron(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
    const float t = 1.6180339887f;
    const Vec v[12] = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
        {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
        {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}
    };
    const int f[20][3] = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
        {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
        {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
    };

    for (const auto& face : f) {
        Vec p[3] = {normalize(v[face[0]]), normalize(v[face[1]]), normalize(v[face[2]])};
        Vec n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        if (dot(n, p[0]) < 0.0f) {
            std::swap(p[1], p[2]);
            n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        }
        n = normalize(n);

        Vec world_up = {0.0f, 1.0f, 0.0f};
        Vec up = sub(world_up, {n.x * n.y, n.y * n.y, n.z * n.y});
        if (dot(up, up) < 1e-6f) {
            world_up = {0.0f, 0.0f, 1.0f};
            float d = dot(world_up, n);
            up = sub(world_up, {n.x * d, n.y * d, n.z * d});
        }
        up = normalize(up);
        Vec right = normalize(cross(up, n));

        float x[3], y[3];
        for (int k = 0; k < 3; ++k) {
            x[k] = dot(p[k], right);
            y[k] = dot(p[k], up);
        }
        float min_x = std::fmin(x[0], std::fmin(x[1], x[2]));
        float max_x = std::fmax(x[0], std::fmax(x[1], x[2]));
        float min_y = std::fmin(y[0], std::fmin(y[1], y[2]));
        float max_y = std::fmax(y[0], std::fmax(y[1], y[2]));
        float size = std::fmax(max_x - min_x, max_y - min_y);

        for (int k = 0; k < 3; ++k) {
            float u = (x[k] - min_x) / size;
            float w = 1.0f - (y[k] - min_y) / size;
            indices.push_back(static_cast<uint16_t>(vertices.size()));
            vertices.push_back({{p[k].x, p[k].y, p[k].z}, {n.x, n.y, n.z}, {u, w}});
        }
    }
}

void build_floor(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
    const float tile = 6.0f;
    const Vertex quad[4] = {
        {{-1.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f}},
        {{-1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, tile}},
        {{1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {tile, tile}},
        {{1.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {tile, 0.0f}},
    };
    const int order[6] = {0, 1, 2, 0, 2, 3};
    for (int i : order) {
        indices.push_back(static_cast<uint16_t>(vertices.size()));
        vertices.push_back(quad[i]);
    }
}

VkPipeline create_pipeline(VkPipelineLayout layout, VkShaderModule vs, VkShaderModule fs, bool shadow) {
    auto& ctx = graphics::internal::context;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    if (fs != VK_NULL_HANDLE) {
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
    }

    VkVertexInputBindingDescription input_binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[3]{};
    attributes[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
    attributes[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};
    attributes[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)};

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &input_binding;
    vertex_input.vertexAttributeDescriptionCount = shadow ? 1 : 3;
    vertex_input.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = shadow ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = shadow ? 0 : 1;
    blend.pAttachments = shadow ? nullptr : &attachment;

    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;

    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.depthAttachmentFormat = kShadowFormat;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = shadow ? &rendering : nullptr;
    info.stageCount = fs != VK_NULL_HANDLE ? 2 : 1;
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    info.renderPass = shadow ? VK_NULL_HANDLE : ctx.render_pass;
    info.subpass = 0;

    VkPipeline result = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &result);
    return result;
}

void draw_scene(VkCommandBuffer cmd, VkPipelineLayout layout, bool main_pass) {
    for (uint32_t i = 0; i < kObjectCount; ++i) {
        uint32_t dynamic_offset = static_cast<uint32_t>(i * model_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set_a, 1, &dynamic_offset);
        if (main_pass) {
            VkDescriptorSet tex_set = (i == 0) ? set_b[1] : set_b[0];
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &tex_set, 0, nullptr);
        }
        if (i == 0)
            vkCmdDrawIndexed(cmd, kFloorIndexCount, 1, kIndexCount, 0, 0);
        else
            vkCmdDrawIndexed(cmd, kIndexCount, 1, 0, 0, 0);
    }
}

void record_shadow_pass(VkCommandBuffer cmd) {
    shadow_barrier(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                   VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                   0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

    VkRenderingAttachmentInfo depth_attachment{};
    depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth_attachment.imageView = shadow_view;
    depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth_attachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, {kShadowSize, kShadowSize}};
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depth_attachment;

    vkCmdBeginRendering(cmd, &rendering);

    VkViewport vp{};
    vp.width = static_cast<float>(kShadowSize);
    vp.height = static_cast<float>(kShadowSize);
    vp.maxDepth = 1.0f;
    VkRect2D scissor{{0, 0}, {kShadowSize, kShadowSize}};
    VkDeviceSize offset = 0;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buf.buffer, &offset);
    vkCmdBindIndexBuffer(cmd, index_buf.buffer, 0, VK_INDEX_TYPE_UINT16);
    draw_scene(cmd, shadow_layout, false);

    vkCmdEndRendering(cmd);

    shadow_barrier(cmd, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}

}

bool initialize() {
    auto& ctx = graphics::internal::context;

    if (!upload_texture(kTexturePath, tex_object)) return false;
    if (!upload_texture(kFloorTexturePath, tex_floor)) return false;
    if (!create_shadow_map()) return false;

    std::vector<Vertex> vertices;
    std::vector<uint16_t> indices;
    build_icosahedron(vertices, indices);
    build_floor(vertices, indices);
    if (!upload_buffer(vertices.data(), vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buf)) return false;
    if (!upload_buffer(indices.data(), indices.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buf)) return false;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &props);
    VkDeviceSize align = props.limits.minUniformBufferOffsetAlignment;
    if (align == 0) align = 1;
    model_stride = (sizeof(ModelProps) + align - 1) / align * align;
    model_data.assign(static_cast<size_t>(model_stride * kObjectCount), 0);

    if (!create_buffer(sizeof(SceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, scene_buf)) return false;
    if (!create_buffer(model_data.size(), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, model_buf)) return false;

    VkDescriptorSetLayoutBinding bindings_a[2]{};
    bindings_a[0].binding = 0;
    bindings_a[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings_a[0].descriptorCount = 1;
    bindings_a[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings_a[1].binding = 1;
    bindings_a[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    bindings_a[1].descriptorCount = 1;
    bindings_a[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layout_a_info{};
    layout_a_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_a_info.bindingCount = 2;
    layout_a_info.pBindings = bindings_a;
    vkCreateDescriptorSetLayout(ctx.device, &layout_a_info, nullptr, &set_layout_a);

    VkDescriptorSetLayoutBinding bindings_b[2]{};
    bindings_b[0].binding = 0;
    bindings_b[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings_b[0].descriptorCount = 1;
    bindings_b[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings_b[1].binding = 1;
    bindings_b[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings_b[1].descriptorCount = 1;
    bindings_b[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layout_b_info{};
    layout_b_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_b_info.bindingCount = 2;
    layout_b_info.pBindings = bindings_b;
    vkCreateDescriptorSetLayout(ctx.device, &layout_b_info, nullptr, &set_layout_b);

    VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 3;
    pool_info.poolSizeCount = 3;
    pool_info.pPoolSizes = pool_sizes;
    vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &descriptor_pool);

    VkDescriptorSetLayout layouts[3] = {set_layout_a, set_layout_b, set_layout_b};
    VkDescriptorSet sets[3];
    VkDescriptorSetAllocateInfo set_alloc{};
    set_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_alloc.descriptorPool = descriptor_pool;
    set_alloc.descriptorSetCount = 3;
    set_alloc.pSetLayouts = layouts;
    vkAllocateDescriptorSets(ctx.device, &set_alloc, sets);
    set_a = sets[0];
    set_b[0] = sets[1];
    set_b[1] = sets[2];

    VkDescriptorBufferInfo scene_info{scene_buf.buffer, 0, sizeof(SceneData)};
    VkDescriptorBufferInfo model_info{model_buf.buffer, 0, sizeof(ModelProps)};
    VkDescriptorImageInfo albedo_info[2] = {
        {tex_object.sampler, tex_object.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {tex_floor.sampler, tex_floor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkDescriptorImageInfo shadow_info{shadow_sampler, shadow_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet writes[6]{};
    for (auto& w : writes) {
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.descriptorCount = 1;
    }
    writes[0].dstSet = set_a;
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &scene_info;
    writes[1].dstSet = set_a;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    writes[1].pBufferInfo = &model_info;
    for (int k = 0; k < 2; ++k) {
        writes[2 + k * 2].dstSet = set_b[k];
        writes[2 + k * 2].dstBinding = 0;
        writes[2 + k * 2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[2 + k * 2].pImageInfo = &albedo_info[k];
        writes[3 + k * 2].dstSet = set_b[k];
        writes[3 + k * 2].dstBinding = 1;
        writes[3 + k * 2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[3 + k * 2].pImageInfo = &shadow_info;
    }
    vkUpdateDescriptorSets(ctx.device, 6, writes, 0, nullptr);

    VkPipelineLayoutCreateInfo main_layout_info{};
    main_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    main_layout_info.setLayoutCount = 2;
    main_layout_info.pSetLayouts = layouts;
    vkCreatePipelineLayout(ctx.device, &main_layout_info, nullptr, &pipeline_layout);

    VkPipelineLayoutCreateInfo shadow_layout_info{};
    shadow_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    shadow_layout_info.setLayoutCount = 1;
    shadow_layout_info.pSetLayouts = &set_layout_a;
    vkCreatePipelineLayout(ctx.device, &shadow_layout_info, nullptr, &shadow_layout);

    VkShaderModule vs = load_shader(ctx.device, "shaders/icosahedron.vert.spv");
    VkShaderModule fs = load_shader(ctx.device, "shaders/icosahedron.frag.spv");
    VkShaderModule shadow_vs = load_shader(ctx.device, "shaders/shadow.vert.spv");
    if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE || shadow_vs == VK_NULL_HANDLE) return false;

    pipeline = create_pipeline(pipeline_layout, vs, fs, false);
    shadow_pipeline = create_pipeline(shadow_layout, shadow_vs, VK_NULL_HANDLE, true);

    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyShaderModule(ctx.device, shadow_vs, nullptr);

    return pipeline != VK_NULL_HANDLE && shadow_pipeline != VK_NULL_HANDLE;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkDeviceWaitIdle(ctx.device);
    vkDestroyPipeline(ctx.device, shadow_pipeline, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, shadow_layout, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout_b, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout_a, nullptr);
    vkDestroySampler(ctx.device, shadow_sampler, nullptr);
    vkDestroyImageView(ctx.device, shadow_view, nullptr);
    vmaDestroyImage(ctx.allocator, shadow_image, shadow_alloc);
    destroy_texture(tex_floor);
    destroy_texture(tex_object);
    destroy_buffer(model_buf);
    destroy_buffer(scene_buf);
    destroy_buffer(index_buf);
    destroy_buffer(vertex_buf);
}

void update(double time) {
    ImGui::Begin("Controls");

    ImGui::SeparatorText("Camera");
    ImGui::DragFloat3("Position", state.cam_pos, 0.05f);
    ImGui::SliderFloat("Yaw", &state.cam_yaw, -180.0f, 180.0f);
    ImGui::SliderFloat("Pitch", &state.cam_pitch, -89.0f, 89.0f);
    ImGui::SliderFloat("FOV", &state.fov, 10.0f, 90.0f);

    ImGui::SeparatorText("Object");
    ImGui::DragFloat3("Rotation", state.rot, 0.5f);
    ImGui::Checkbox("Auto rotate", &state.auto_rotate);

    ImGui::SeparatorText("Directional light");
    ImGui::DragFloat3("Direction", state.light_dir, 0.01f);
    ImGui::ColorEdit3("Light color", state.light_color);
    ImGui::SliderFloat("Intensity", &state.light_intensity, 0.0f, 5.0f);
    ImGui::ColorEdit3("Ambient", state.ambient);

    ImGui::SeparatorText("Shadow");
    ImGui::SliderFloat("Shadow area", &state.shadow_size, 2.0f, 30.0f);
    ImGui::SliderFloat("Depth bias", &state.shadow_bias, 0.0f, 0.01f, "%.4f");

    ImGui::SeparatorText("Material");
    ImGui::ColorEdit3("Specular color", state.specular);
    ImGui::SliderFloat("Shininess", &state.shininess, 1.0f, 256.0f);

    if (ImGui::Button("Reset")) state = State{};
    ImGui::End();

    if (state.auto_rotate) state.rot[1] += 45.0f * ImGui::GetIO().DeltaTime;

    auto extent = graphics::internal::context.swapchain_extent;
    float aspect = extent.height ? static_cast<float>(extent.width) / static_cast<float>(extent.height) : 1.0f;

    float t[16], s[16], rx[16], ry[16], rz[16], tmp[16];
    float cry[16], crx[16], view[16], proj[16];
    translation(-state.cam_pos[0], -state.cam_pos[1], -state.cam_pos[2], t);
    rotation_y(-state.cam_yaw * kDeg2Rad, cry);
    rotation_x(-state.cam_pitch * kDeg2Rad, crx);
    mul(cry, t, tmp);
    mul(crx, tmp, view);
    perspective_matrix(state.fov * kDeg2Rad, aspect, 0.1f, 100.0f, proj);
    mul(proj, view, scene.viewproj);

    Vec d = normalize({state.light_dir[0], state.light_dir[1], state.light_dir[2]});
    Vec eye = {-d.x * kLightDistance, -d.y * kLightDistance, -d.z * kLightDistance};
    Vec up = std::fabs(d.y) > 0.99f ? Vec{0.0f, 0.0f, 1.0f} : Vec{0.0f, 1.0f, 0.0f};
    float light_view[16], light_proj[16];
    look_at(eye, {0.0f, 0.0f, 0.0f}, up, light_view);
    ortho_matrix(state.shadow_size, 1.0f, 1.0f, 60.0f, light_proj);
    mul(light_proj, light_view, scene.light_viewproj);

    scene.camera_pos[0] = state.cam_pos[0];
    scene.camera_pos[1] = state.cam_pos[1];
    scene.camera_pos[2] = state.cam_pos[2];
    scene.camera_pos[3] = 1.0f;

    scene.light_dir[0] = d.x; scene.light_dir[1] = d.y; scene.light_dir[2] = d.z; scene.light_dir[3] = 0.0f;
    for (int i = 0; i < 3; ++i) {
        scene.light_color[i] = state.light_color[i] * state.light_intensity;
        scene.ambient[i] = state.ambient[i];
    }
    scene.light_color[3] = 1.0f;
    scene.ambient[3] = 1.0f;
    scene.shadow_params[0] = state.shadow_bias;
    scene.shadow_params[1] = 0.0f;
    scene.shadow_params[2] = 0.0f;
    scene.shadow_params[3] = 0.0f;

    ModelProps props[kObjectCount]{};

    translation(0.0f, -1.6f, 0.0f, t);
    scaling(8.0f, 1.0f, 8.0f, s);
    mul(t, s, props[0].model);

    rotation_x(state.rot[0] * kDeg2Rad, rx);
    rotation_y(state.rot[1] * kDeg2Rad, ry);
    rotation_z(state.rot[2] * kDeg2Rad, rz);
    mul(ry, rz, tmp);
    mul(rx, tmp, props[1].model);

    translation(2.5f, -0.5f, 0.0f, t);
    rotation_y(static_cast<float>(time) * 0.7f, ry);
    scaling(0.5f, 0.5f, 0.5f, s);
    mul(ry, s, tmp);
    mul(t, tmp, props[2].model);

    for (uint32_t i = 0; i < kObjectCount; ++i) {
        props[i].specular[0] = state.specular[0];
        props[i].specular[1] = state.specular[1];
        props[i].specular[2] = state.specular[2];
        props[i].specular[3] = state.shininess;
        std::memcpy(model_data.data() + i * model_stride, &props[i], sizeof(ModelProps));
    }
}

void render(const graphics::internal::FrameData& frame) {
    auto& ctx = graphics::internal::context;
    VkCommandBuffer cmd = frame.command_buffer;
    auto extent = ctx.swapchain_extent;

    std::memcpy(scene_buf.mapped, &scene, sizeof(SceneData));
    vmaFlushAllocation(ctx.allocator, scene_buf.alloc, 0, VK_WHOLE_SIZE);
    std::memcpy(model_buf.mapped, model_data.data(), model_data.size());
    vmaFlushAllocation(ctx.allocator, model_buf.alloc, 0, VK_WHOLE_SIZE);

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);

    record_shadow_pass(cmd);

    VkClearValue clears[2]{};
    clears[0].color = {{0.08f, 0.08f, 0.1f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo pass{};
    pass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    pass.renderPass = ctx.render_pass;
    pass.framebuffer = frame.framebuffer;
    pass.renderArea.extent = extent;
    pass.clearValueCount = 2;
    pass.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{};
    vp.width = static_cast<float>(extent.width);
    vp.height = static_cast<float>(extent.height);
    vp.maxDepth = 1.0f;
    VkRect2D scissor{{0, 0}, extent};

    VkDeviceSize offset = 0;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buf.buffer, &offset);
    vkCmdBindIndexBuffer(cmd, index_buf.buffer, 0, VK_INDEX_TYPE_UINT16);
    draw_scene(cmd, pipeline_layout, true);

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

}