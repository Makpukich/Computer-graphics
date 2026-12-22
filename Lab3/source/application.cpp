#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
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
constexpr uint32_t kObjectCount = 2;
constexpr uint32_t kIndexCount = 60;
constexpr float kDeg2Rad = 3.14159265358979f / 180.0f;

struct State {
    float cam_pos[3] = {0.0f, 0.0f, 7.0f};
    float cam_yaw = 0.0f;
    float cam_pitch = 0.0f;
    float fov = 45.0f;

    float rot[3] = {20.0f, 30.0f, 0.0f};
    bool auto_rotate = false;

    float light_dir[3] = {-0.4f, -0.7f, -0.6f};
    float light_color[3] = {1.0f, 1.0f, 1.0f};
    float light_intensity = 1.0f;
    float ambient[3] = {0.15f, 0.15f, 0.18f};

    float specular[3] = {0.5f, 0.5f, 0.5f};
    float shininess = 32.0f;
};

struct Vertex {
    float pos[3];
    float normal[3];
    float uv[2];
};

struct SceneData {
    float viewproj[16];
    float camera_pos[4];
    float light_dir[4];
    float light_color[4];
    float ambient[4];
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

State state;
SceneData scene;
std::vector<uint8_t> model_data;
VkDeviceSize model_stride = 0;

Buf vertex_buf, index_buf, scene_buf, model_buf;

VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_alloc = nullptr;
VkImageView texture_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;

VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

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

bool upload_texture(const char* path) {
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

    if (vmaCreateImage(ctx.allocator, &image_info, &alloc_info, &texture_image, &texture_alloc, nullptr) != VK_SUCCESS) {
        destroy_buffer(staging);
        return false;
    }

    bool ok = immediate([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = texture_image;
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
        vkCmdCopyBufferToImage(cmd, staging.buffer, texture_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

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
    view_info.image = texture_image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_SRGB;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &view_info, nullptr, &texture_view) != VK_SUCCESS) return false;

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.maxLod = 0.0f;
    return vkCreateSampler(ctx.device, &sampler_info, nullptr, &texture_sampler) == VK_SUCCESS;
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
    const float uvs[3][2] = {{0.0f, 1.0f}, {1.0f, 1.0f}, {0.5f, 0.0f}};

    for (const auto& face : f) {
        Vec a = normalize(v[face[0]]);
        Vec b = normalize(v[face[1]]);
        Vec c = normalize(v[face[2]]);
        Vec n = cross(sub(b, a), sub(c, a));
        if (dot(n, a) < 0.0f) {
            std::swap(b, c);
            n = cross(sub(b, a), sub(c, a));
        }
        n = normalize(n);
        const Vec p[3] = {a, b, c};
        for (int k = 0; k < 3; ++k) {
            indices.push_back(static_cast<uint16_t>(vertices.size()));
            vertices.push_back({{p[k].x, p[k].y, p[k].z}, {n.x, n.y, n.z}, {uvs[k][0], uvs[k][1]}});
        }
    }
}

}

bool initialize() {
    auto& ctx = graphics::internal::context;

    if (!upload_texture(kTexturePath)) return false;

    std::vector<Vertex> vertices;
    std::vector<uint16_t> indices;
    build_icosahedron(vertices, indices);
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

    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = 3;
    set_layout_info.pBindings = bindings;
    vkCreateDescriptorSetLayout(ctx.device, &set_layout_info, nullptr, &set_layout);

    VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 3;
    pool_info.pPoolSizes = pool_sizes;
    vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &descriptor_pool);

    VkDescriptorSetAllocateInfo set_alloc{};
    set_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_alloc.descriptorPool = descriptor_pool;
    set_alloc.descriptorSetCount = 1;
    set_alloc.pSetLayouts = &set_layout;
    vkAllocateDescriptorSets(ctx.device, &set_alloc, &descriptor_set);

    VkDescriptorBufferInfo scene_info{scene_buf.buffer, 0, sizeof(SceneData)};
    VkDescriptorBufferInfo model_info{model_buf.buffer, 0, sizeof(ModelProps)};
    VkDescriptorImageInfo image_info{texture_sampler, texture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet writes[3]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = descriptor_set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &scene_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = descriptor_set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    writes[1].pBufferInfo = &model_info;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = descriptor_set;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &image_info;
    vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);

    VkShaderModule vs = load_shader(ctx.device, "shaders/icosahedron.vert.spv");
    VkShaderModule fs = load_shader(ctx.device, "shaders/icosahedron.frag.spv");
    if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) return false;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout;
    vkCreatePipelineLayout(ctx.device, &layout_info, nullptr, &pipeline_layout);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription input_binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[3]{};
    attributes[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
    attributes[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};
    attributes[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)};

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &input_binding;
    vertex_input.vertexAttributeDescriptionCount = 3;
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
    raster.cullMode = VK_CULL_MODE_BACK_BIT;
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
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;

    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = pipeline_layout;
    info.renderPass = ctx.render_pass;
    info.subpass = 0;
    VkResult result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);

    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);

    return result == VK_SUCCESS;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkDeviceWaitIdle(ctx.device);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    vkDestroySampler(ctx.device, texture_sampler, nullptr);
    vkDestroyImageView(ctx.device, texture_view, nullptr);
    vmaDestroyImage(ctx.allocator, texture_image, texture_alloc);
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

    scene.camera_pos[0] = state.cam_pos[0];
    scene.camera_pos[1] = state.cam_pos[1];
    scene.camera_pos[2] = state.cam_pos[2];
    scene.camera_pos[3] = 1.0f;

    Vec d = normalize({state.light_dir[0], state.light_dir[1], state.light_dir[2]});
    scene.light_dir[0] = d.x; scene.light_dir[1] = d.y; scene.light_dir[2] = d.z; scene.light_dir[3] = 0.0f;
    for (int i = 0; i < 3; ++i) {
        scene.light_color[i] = state.light_color[i] * state.light_intensity;
        scene.ambient[i] = state.ambient[i];
    }
    scene.light_color[3] = 1.0f;
    scene.ambient[3] = 1.0f;

    ModelProps props[kObjectCount]{};

    rotation_x(state.rot[0] * kDeg2Rad, rx);
    rotation_y(state.rot[1] * kDeg2Rad, ry);
    rotation_z(state.rot[2] * kDeg2Rad, rz);
    mul(ry, rz, tmp);
    mul(rx, tmp, props[0].model);

    translation(2.5f, 0.0f, 0.0f, t);
    rotation_y(static_cast<float>(time) * 0.7f, ry);
    scaling(0.5f, 0.5f, 0.5f, s);
    mul(ry, s, tmp);
    mul(t, tmp, props[1].model);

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

    for (uint32_t i = 0; i < kObjectCount; ++i) {
        uint32_t dynamic_offset = static_cast<uint32_t>(i * model_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1,
                                &descriptor_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(cmd, kIndexCount, 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

}