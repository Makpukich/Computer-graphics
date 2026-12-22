#include "application.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

namespace application {

namespace {

struct State {
    float cam_pos[3] = {0.0f, 0.0f, 6.0f};
    float cam_yaw = 0.0f;
    float cam_pitch = 0.0f;
    float fov = 45.0f;

    float rot[3] = {20.0f, 30.0f, 0.0f};
    bool auto_rotate = false;

    float light_dir[3] = {-0.4f, -0.7f, -0.6f};
    float light_color[3] = {1.0f, 1.0f, 1.0f};
    float light_intensity = 1.0f;
    float ambient[3] = {0.1f, 0.1f, 0.12f};

    float albedo[3] = {0.8f, 0.3f, 0.2f};
    float specular[3] = {1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;
};

struct Vertex {
    float pos[3];
    float normal[3];
};

struct Ubo {
    float model[16];
    float viewproj[16];
    float camera_pos[4];
    float light_dir[4];
    float light_color[4];
    float ambient[4];
    float albedo[4];
    float specular[4];
};

struct Vec {
    float x, y, z;
};

State state;
Ubo ubo;

VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = nullptr;
VkBuffer ubo_buffer = VK_NULL_HANDLE;
VmaAllocation ubo_allocation = nullptr;
void* ubo_mapped = nullptr;

constexpr uint32_t kVertexCount = 60;
constexpr float kDeg2Rad = 3.14159265358979f / 180.0f;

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
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return VK_NULL_HANDLE;
    size_t size = static_cast<size_t>(file.tellg());
    std::vector<char> code(size);
    file.seekg(0);
    file.read(code.data(), static_cast<std::streamsize>(size));

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &info, nullptr, &module);
    return module;
}

bool create_mapped_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer* buffer,
                          VmaAllocation* allocation, void** mapped) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO;
    alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo result{};
    if (vmaCreateBuffer(graphics::internal::context.allocator, &info, &alloc, buffer, allocation, &result) != VK_SUCCESS)
        return false;
    *mapped = result.pMappedData;
    return true;
}

std::vector<Vertex> build_icosahedron() {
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

    std::vector<Vertex> out;
    out.reserve(kVertexCount);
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
        for (Vec p : {a, b, c}) out.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
    }
    return out;
}

}

bool initialize() {
    auto& ctx = graphics::internal::context;

    std::vector<Vertex> vertices = build_icosahedron();
    void* mapped = nullptr;
    if (!create_mapped_buffer(vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vertex_buffer, &vertex_allocation, &mapped))
        return false;
    std::memcpy(mapped, vertices.data(), vertices.size() * sizeof(Vertex));
    vmaFlushAllocation(ctx.allocator, vertex_allocation, 0, VK_WHOLE_SIZE);

    if (!create_mapped_buffer(sizeof(Ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                              &ubo_buffer, &ubo_allocation, &ubo_mapped))
        return false;

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = 1;
    set_layout_info.pBindings = &binding;
    vkCreateDescriptorSetLayout(ctx.device, &set_layout_info, nullptr, &set_layout);

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &descriptor_pool);

    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = descriptor_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout;
    vkAllocateDescriptorSets(ctx.device, &alloc_info, &descriptor_set);

    VkDescriptorBufferInfo buffer_info{ubo_buffer, 0, sizeof(Ubo)};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = descriptor_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &buffer_info;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);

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
    VkVertexInputAttributeDescription attributes[2]{};
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = offsetof(Vertex, pos);
    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = offsetof(Vertex, normal);

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &input_binding;
    vertex_input.vertexAttributeDescriptionCount = 2;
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
    raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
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
    vmaDestroyBuffer(ctx.allocator, ubo_buffer, ubo_allocation);
    vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_allocation);
}

void update(double) {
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
    ImGui::ColorEdit3("Albedo", state.albedo);
    ImGui::ColorEdit3("Specular color", state.specular);
    ImGui::SliderFloat("Shininess", &state.shininess, 1.0f, 256.0f);

    if (ImGui::Button("Reset")) state = State{};
    ImGui::End();

    if (state.auto_rotate) state.rot[1] += 45.0f * ImGui::GetIO().DeltaTime;

    auto extent = graphics::internal::context.swapchain_extent;
    float aspect = extent.height ? static_cast<float>(extent.width) / static_cast<float>(extent.height) : 1.0f;

    float rx[16], ry[16], rz[16], tmp[16];
    rotation_x(state.rot[0] * kDeg2Rad, rx);
    rotation_y(state.rot[1] * kDeg2Rad, ry);
    rotation_z(state.rot[2] * kDeg2Rad, rz);
    mul(ry, rz, tmp);
    mul(rx, tmp, ubo.model);

    float t[16], cry[16], crx[16], view[16], proj[16];
    translation(-state.cam_pos[0], -state.cam_pos[1], -state.cam_pos[2], t);
    rotation_y(-state.cam_yaw * kDeg2Rad, cry);
    rotation_x(-state.cam_pitch * kDeg2Rad, crx);
    mul(cry, t, tmp);
    mul(crx, tmp, view);
    perspective_matrix(state.fov * kDeg2Rad, aspect, 0.1f, 100.0f, proj);
    mul(proj, view, ubo.viewproj);

    ubo.camera_pos[0] = state.cam_pos[0];
    ubo.camera_pos[1] = state.cam_pos[1];
    ubo.camera_pos[2] = state.cam_pos[2];
    ubo.camera_pos[3] = 1.0f;

    Vec d = normalize({state.light_dir[0], state.light_dir[1], state.light_dir[2]});
    ubo.light_dir[0] = d.x; ubo.light_dir[1] = d.y; ubo.light_dir[2] = d.z; ubo.light_dir[3] = 0.0f;

    for (int i = 0; i < 3; ++i) {
        ubo.light_color[i] = state.light_color[i] * state.light_intensity;
        ubo.ambient[i] = state.ambient[i];
        ubo.albedo[i] = state.albedo[i];
        ubo.specular[i] = state.specular[i];
    }
    ubo.light_color[3] = 1.0f;
    ubo.ambient[3] = 1.0f;
    ubo.albedo[3] = 1.0f;
    ubo.specular[3] = state.shininess;
}

void render(const graphics::internal::FrameData& frame) {
    auto& ctx = graphics::internal::context;
    VkCommandBuffer cmd = frame.command_buffer;
    auto extent = ctx.swapchain_extent;

    std::memcpy(ubo_mapped, &ubo, sizeof(Ubo));
    vmaFlushAllocation(ctx.allocator, ubo_allocation, 0, VK_WHOLE_SIZE);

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
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
    vkCmdDraw(cmd, kVertexCount, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

}