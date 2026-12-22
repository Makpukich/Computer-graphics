#include "application.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

namespace application {

namespace {

struct State {
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float rot[3] = {20.0f, 30.0f, 0.0f};
    float scale[3] = {1.0f, 1.0f, 1.0f};
    bool perspective = true;
    bool auto_rotate = false;
    float fov = 60.0f;
    float near_plane = 0.1f;
    float far_plane = 100.0f;
    float ortho_size = 2.5f;
    float distance = 5.0f;
};

struct PushConstants {
    float model[16];
    float viewproj[16];
};

State state;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
PushConstants push;

constexpr float kDeg2Rad = 3.14159265358979f / 180.0f;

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

}

bool initialize() {
    auto& ctx = graphics::internal::context;

    VkShaderModule vs = load_shader(ctx.device, "shaders/icosahedron.vert.spv");
    VkShaderModule fs = load_shader(ctx.device, "shaders/icosahedron.frag.spv");
    if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) return false;

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    range.offset = 0;
    range.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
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

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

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
}

void update(double) {
    ImGui::Begin("Controls");
    ImGui::Checkbox("Perspective", &state.perspective);
    if (state.perspective)
        ImGui::SliderFloat("FOV", &state.fov, 10.0f, 150.0f);
    else
        ImGui::SliderFloat("Ortho size", &state.ortho_size, 0.5f, 10.0f);
    ImGui::SliderFloat("Near", &state.near_plane, 0.01f, 5.0f);
    ImGui::SliderFloat("Far", &state.far_plane, 5.0f, 200.0f);
    ImGui::SliderFloat("Camera distance", &state.distance, 1.0f, 20.0f);
    ImGui::DragFloat3("Position", state.pos, 0.02f);
    ImGui::DragFloat3("Rotation", state.rot, 0.5f);
    ImGui::DragFloat3("Scale", state.scale, 0.01f, 0.1f, 5.0f);
    ImGui::Checkbox("Auto rotate", &state.auto_rotate);
    if (ImGui::Button("Reset")) state = State{};
    ImGui::End();

    if (state.auto_rotate) state.rot[1] += 45.0f * ImGui::GetIO().DeltaTime;

    auto extent = graphics::internal::context.swapchain_extent;
    float aspect = extent.height ? static_cast<float>(extent.width) / static_cast<float>(extent.height) : 1.0f;

    float t[16], rx[16], ry[16], rz[16], s[16], tmp[16], model[16];
    translation(state.pos[0], state.pos[1], state.pos[2], t);
    rotation_x(state.rot[0] * kDeg2Rad, rx);
    rotation_y(state.rot[1] * kDeg2Rad, ry);
    rotation_z(state.rot[2] * kDeg2Rad, rz);
    scaling(state.scale[0], state.scale[1], state.scale[2], s);
    mul(rz, s, tmp);
    mul(ry, tmp, model);
    mul(rx, model, tmp);
    mul(t, tmp, model);

    float view[16], proj[16];
    translation(0.0f, 0.0f, -state.distance, view);
    if (state.perspective)
        perspective_matrix(state.fov * kDeg2Rad, aspect, state.near_plane, state.far_plane, proj);
    else
        ortho_matrix(state.ortho_size, aspect, state.near_plane, state.far_plane, proj);

    for (int i = 0; i < 16; ++i) push.model[i] = model[i];
    mul(proj, view, push.viewproj);
}

void render(const graphics::internal::FrameData& frame) {
    VkCommandBuffer cmd = frame.command_buffer;
    auto extent = graphics::internal::context.swapchain_extent;

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);

    VkClearValue clears[2]{};
    clears[0].color = {{0.08f, 0.08f, 0.1f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo pass{};
    pass.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    pass.renderPass = graphics::internal::context.render_pass;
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

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PushConstants), &push);
    vkCmdDraw(cmd, 60, 1, 0, 0);

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

}