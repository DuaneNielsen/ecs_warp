#!/bin/env python
# coding: utf-8

"""
Step 1: Testing instanced rendering with hardcoded shader positions.
Renders 4 triangles using gl_InstanceIndex with a single draw call.
"""

# flake8: noqa
import ctypes
import os
import sys
import sdl2
import sdl2.ext
import time
from dataclasses import dataclass
from vulkan import *

from archetype_ecs import (
    ArchetypeWorld, System, Entity,
    Position, Velocity, Name, Health,
    MovementSystem, HealthDecaySystem
)


WIDTH = 800
HEIGHT = 600


# =============================================================================
# Low-Overhead Timer for Profiling
# =============================================================================

class Timer:
    """Low-overhead timer using time.perf_counter_ns()."""

    def __init__(self):
        self.samples = {}  # name -> list of durations (ns)
        self._start_times = {}  # name -> start time (ns)

    def start(self, name: str):
        self._start_times[name] = time.perf_counter_ns()

    def stop(self, name: str):
        end = time.perf_counter_ns()
        duration = end - self._start_times[name]
        if name not in self.samples:
            self.samples[name] = []
        self.samples[name].append(duration)

    def report(self, clear=True):
        """Print average times in milliseconds."""
        for name, samples in self.samples.items():
            avg_ns = sum(samples) / len(samples)
            avg_ms = avg_ns / 1_000_000
            print(f"  {name}: {avg_ms:.3f}ms ({len(samples)} samples)")
        if clear:
            self.samples.clear()


# Global timer instance
timer = Timer()


# Instance buffer constants
INSTANCE_SIZE = 32  # bytes per instance: vec2 pos (8) + vec2 scale (8) + vec4 color (16)
MAX_INSTANCES = 10000  # Support 10,000 entities
FRAMES_IN_FLIGHT = 2  # Double buffering


# =============================================================================
# Rendering Components
# =============================================================================

@dataclass
class Color:
    """RGBA color component."""
    r: float = 1.0
    g: float = 1.0
    b: float = 1.0
    a: float = 1.0


@dataclass
class Scale:
    """Scale component for entity size."""
    x: float = 1.0
    y: float = 1.0


@dataclass
class Renderable:
    """Marks entity as renderable."""
    visible: bool = True


# =============================================================================
# Vulkan Renderer
# =============================================================================

class VulkanRenderer:
    """Vulkan renderer with push constants for position/color."""

    def __init__(self):
        self.running = True
        self.draw_list = []  # List of (x, y, r, g, b, a) tuples
        self.instance_count = 0  # Number of instances to draw
        self.current_frame = 0  # For double buffering

    def queue_triangle(self, x: float, y: float, r: float, g: float, b: float, a: float = 1.0):
        """Queue a triangle to draw at position (x, y) with color (r, g, b, a).
        Position is in NDC: -1 to 1 range."""
        self.draw_list.append((x, y, r, g, b, a))

    def _find_memory_type(self, type_filter: int, properties: int) -> int:
        """Find a memory type that satisfies the requirements."""
        mem_properties = vkGetPhysicalDeviceMemoryProperties(self.physical_device)
        for i in range(mem_properties.memoryTypeCount):
            if (type_filter & (1 << i)) and \
               (mem_properties.memoryTypes[i].propertyFlags & properties) == properties:
                return i
        raise RuntimeError("Failed to find suitable memory type")

    def _create_buffer(self, size: int, usage: int, properties: int):
        """Create a Vulkan buffer with allocated memory.
        Returns (buffer, memory) tuple."""
        buffer_info = VkBufferCreateInfo(
            sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            size=size,
            usage=usage,
            sharingMode=VK_SHARING_MODE_EXCLUSIVE)

        buffer = vkCreateBuffer(self.device, buffer_info, None)

        mem_requirements = vkGetBufferMemoryRequirements(self.device, buffer)
        alloc_info = VkMemoryAllocateInfo(
            sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize=mem_requirements.size,
            memoryTypeIndex=self._find_memory_type(
                mem_requirements.memoryTypeBits, properties))

        memory = vkAllocateMemory(self.device, alloc_info, None)
        vkBindBufferMemory(self.device, buffer, memory, 0)

        return buffer, memory

    def update_instance_data(self, instances: list):
        """Write instance data to the current frame's GPU buffer.
        Each instance is (x, y, scale_x, scale_y, r, g, b, a) - 8 floats = 32 bytes."""
        if not instances:
            self.instance_count = 0
            return

        timer.start('gpu_upload')

        count = min(len(instances), MAX_INSTANCES)
        self.instance_count = count

        # Use current frame's buffer
        frame_idx = self.current_frame % FRAMES_IN_FLIGHT
        memory = self.instance_memories[frame_idx]

        # Map memory and write data
        data_ptr = vkMapMemory(self.device, memory, 0,
                               count * INSTANCE_SIZE, 0)

        # Pack instance data as floats using ffi.new
        float_array = ffi.new(f'float[{count * 8}]')
        for i, inst in enumerate(instances[:count]):
            base = i * 8  # 8 floats per instance
            float_array[base + 0] = inst[0]  # x
            float_array[base + 1] = inst[1]  # y
            float_array[base + 2] = inst[2]  # scale_x
            float_array[base + 3] = inst[3]  # scale_y
            float_array[base + 4] = inst[4]  # r
            float_array[base + 5] = inst[5]  # g
            float_array[base + 6] = inst[6]  # b
            float_array[base + 7] = inst[7]  # a

        # Copy to mapped memory
        ffi.memmove(data_ptr, float_array, count * INSTANCE_SIZE)

        vkUnmapMemory(self.device, memory)

        timer.stop('gpu_upload')

    def initialize(self):
        # Init SDL2
        if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO) != 0:
            raise Exception(sdl2.SDL_GetError())

        self.window = sdl2.SDL_CreateWindow(
            b'Step 1: Instanced Rendering Test',
            sdl2.SDL_WINDOWPOS_UNDEFINED,
            sdl2.SDL_WINDOWPOS_UNDEFINED, WIDTH, HEIGHT, 0)

        if not self.window:
            raise Exception(sdl2.SDL_GetError())

        wm_info = sdl2.SDL_SysWMinfo()
        sdl2.SDL_VERSION(wm_info.version)
        sdl2.SDL_GetWindowWMInfo(self.window, ctypes.byref(wm_info))
        self.wm_info = wm_info

        # Create instance
        appInfo = VkApplicationInfo(
            sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName="ECS Push Constants",
            applicationVersion=VK_MAKE_VERSION(1, 0, 0),
            pEngineName="No Engine",
            engineVersion=VK_MAKE_VERSION(1, 0, 0),
            apiVersion=VK_API_VERSION_1_0)

        layers = vkEnumerateInstanceLayerProperties()
        layers = [l.layerName for l in layers]

        if 'VK_LAYER_KHRONOS_validation' in layers:
            self.layers = ['VK_LAYER_KHRONOS_validation']
        else:
            self.layers = []

        extensions = ['VK_KHR_surface', 'VK_EXT_debug_report']

        if wm_info.subsystem == sdl2.SDL_SYSWM_X11:
            extensions.append('VK_KHR_xlib_surface')
        elif wm_info.subsystem == sdl2.SDL_SYSWM_WAYLAND:
            extensions.append('VK_KHR_wayland_surface')
        else:
            raise Exception("Platform not supported")

        createInfo = VkInstanceCreateInfo(
            sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            flags=0,
            pApplicationInfo=appInfo,
            enabledExtensionCount=len(extensions),
            ppEnabledExtensionNames=extensions,
            enabledLayerCount=len(self.layers),
            ppEnabledLayerNames=self.layers)

        self.instance = vkCreateInstance(createInfo, None)

        # Debug callback
        vkCreateDebugReportCallbackEXT = vkGetInstanceProcAddr(
            self.instance, "vkCreateDebugReportCallbackEXT")
        self.vkDestroyDebugReportCallbackEXT = vkGetInstanceProcAddr(
            self.instance, "vkDestroyDebugReportCallbackEXT")

        def debugCallback(*args):
            print('DEBUG: ' + args[5] + ' ' + args[6])
            return 0

        debug_create = VkDebugReportCallbackCreateInfoEXT(
            sType=VK_STRUCTURE_TYPE_DEBUG_REPORT_CALLBACK_CREATE_INFO_EXT,
            flags=VK_DEBUG_REPORT_ERROR_BIT_EXT | VK_DEBUG_REPORT_WARNING_BIT_EXT,
            pfnCallback=debugCallback)
        self.callback = vkCreateDebugReportCallbackEXT(self.instance, debug_create, None)

        # Create surface
        self.vkDestroySurfaceKHR = vkGetInstanceProcAddr(self.instance, "vkDestroySurfaceKHR")

        if wm_info.subsystem == sdl2.SDL_SYSWM_X11:
            vkCreateXlibSurfaceKHR = vkGetInstanceProcAddr(self.instance, "vkCreateXlibSurfaceKHR")
            surface_create = VkXlibSurfaceCreateInfoKHR(
                sType=VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR,
                dpy=wm_info.info.x11.display,
                window=wm_info.info.x11.window,
                flags=0)
            self.surface = vkCreateXlibSurfaceKHR(self.instance, surface_create, None)
        elif wm_info.subsystem == sdl2.SDL_SYSWM_WAYLAND:
            vkCreateWaylandSurfaceKHR = vkGetInstanceProcAddr(self.instance, "vkCreateWaylandSurfaceKHR")
            surface_create = VkWaylandSurfaceCreateInfoKHR(
                sType=VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                display=wm_info.info.wl.display,
                surface=wm_info.info.wl.surface,
                flags=0)
            self.surface = vkCreateWaylandSurfaceKHR(self.instance, surface_create, None)

        # Select physical device
        physical_devices = vkEnumeratePhysicalDevices(self.instance)
        self.physical_device = physical_devices[0]
        self.physical_device_features = vkGetPhysicalDeviceFeatures(self.physical_device)
        props = vkGetPhysicalDeviceProperties(self.physical_device)
        print(f"Selected GPU: {props.deviceName}")

        # Select queue family
        queue_families = vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice=self.physical_device)
        self.queue_family_index = -1
        for i, qf in enumerate(queue_families):
            if qf.queueCount > 0 and qf.queueFlags & VK_QUEUE_GRAPHICS_BIT:
                self.queue_family_index = i
                break

        # Create logical device
        queue_create = VkDeviceQueueCreateInfo(
            sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=self.queue_family_index,
            queueCount=1,
            pQueuePriorities=[1.0],
            flags=0)

        device_create = VkDeviceCreateInfo(
            sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pQueueCreateInfos=[queue_create],
            queueCreateInfoCount=1,
            pEnabledFeatures=self.physical_device_features,
            enabledExtensionCount=1,
            ppEnabledExtensionNames=[VK_KHR_SWAPCHAIN_EXTENSION_NAME],
            enabledLayerCount=len(self.layers),
            ppEnabledLayerNames=self.layers)

        self.device = vkCreateDevice(self.physical_device, device_create, None)
        self.queue = vkGetDeviceQueue(self.device, self.queue_family_index, 0)

        # Create swapchain
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR = vkGetInstanceProcAddr(
            self.instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")
        vkGetPhysicalDeviceSurfaceFormatsKHR = vkGetInstanceProcAddr(
            self.instance, "vkGetPhysicalDeviceSurfaceFormatsKHR")

        caps = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(self.physical_device, self.surface)
        formats = vkGetPhysicalDeviceSurfaceFormatsKHR(self.physical_device, self.surface)

        self.surface_format = formats[0]
        for f in formats:
            if f.format == VK_FORMAT_B8G8R8A8_UNORM:
                self.surface_format = f
                break

        self.extent = VkExtent2D(width=WIDTH, height=HEIGHT)

        vkCreateSwapchainKHR = vkGetInstanceProcAddr(self.instance, 'vkCreateSwapchainKHR')
        self.vkDestroySwapchainKHR = vkGetInstanceProcAddr(self.instance, 'vkDestroySwapchainKHR')
        vkGetSwapchainImagesKHR = vkGetInstanceProcAddr(self.instance, 'vkGetSwapchainImagesKHR')

        swapchain_create = VkSwapchainCreateInfoKHR(
            sType=VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            surface=self.surface,
            minImageCount=caps.minImageCount + 1,
            imageFormat=self.surface_format.format,
            imageColorSpace=self.surface_format.colorSpace,
            imageExtent=self.extent,
            imageArrayLayers=1,
            imageUsage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            imageSharingMode=VK_SHARING_MODE_EXCLUSIVE,
            preTransform=caps.currentTransform,
            compositeAlpha=VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            presentMode=VK_PRESENT_MODE_FIFO_KHR,
            clipped=VK_TRUE)

        self.swapchain = vkCreateSwapchainKHR(self.device, swapchain_create, None)
        self.swapchain_images = vkGetSwapchainImagesKHR(self.device, self.swapchain)

        # Create image views
        self.image_views = []
        for image in self.swapchain_images:
            view_create = VkImageViewCreateInfo(
                sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                image=image,
                viewType=VK_IMAGE_VIEW_TYPE_2D,
                format=self.surface_format.format,
                components=VkComponentMapping(
                    r=VK_COMPONENT_SWIZZLE_IDENTITY,
                    g=VK_COMPONENT_SWIZZLE_IDENTITY,
                    b=VK_COMPONENT_SWIZZLE_IDENTITY,
                    a=VK_COMPONENT_SWIZZLE_IDENTITY),
                subresourceRange=VkImageSubresourceRange(
                    aspectMask=VK_IMAGE_ASPECT_COLOR_BIT,
                    baseMipLevel=0, levelCount=1,
                    baseArrayLayer=0, layerCount=1))
            self.image_views.append(vkCreateImageView(self.device, view_create, None))

        # Load SSBO shaders (reads instance data from storage buffer)
        path = os.path.dirname(os.path.abspath(__file__))
        shader_path = os.path.join(path, "shaders")
        with open(os.path.join(shader_path, "triangle_ssbo_vert.spv"), 'rb') as f:
            vert_code = f.read()
        with open(os.path.join(shader_path, "triangle_ssbo_frag.spv"), 'rb') as f:
            frag_code = f.read()

        vert_module = vkCreateShaderModule(self.device, VkShaderModuleCreateInfo(
            sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(vert_code), pCode=vert_code), None)
        frag_module = vkCreateShaderModule(self.device, VkShaderModuleCreateInfo(
            sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(frag_code), pCode=frag_code), None)

        self.vert_module = vert_module
        self.frag_module = frag_module

        vert_stage = VkPipelineShaderStageCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=VK_SHADER_STAGE_VERTEX_BIT,
            module=vert_module, pName='main')
        frag_stage = VkPipelineShaderStageCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=VK_SHADER_STAGE_FRAGMENT_BIT,
            module=frag_module, pName='main')

        # Create render pass
        color_attachment = VkAttachmentDescription(
            format=self.surface_format.format,
            samples=VK_SAMPLE_COUNT_1_BIT,
            loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp=VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout=VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout=VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)

        color_ref = VkAttachmentReference(
            attachment=0,
            layout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)

        subpass = VkSubpassDescription(
            pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS,
            colorAttachmentCount=1,
            pColorAttachments=[color_ref])

        dependency = VkSubpassDependency(
            srcSubpass=VK_SUBPASS_EXTERNAL, dstSubpass=0,
            srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            srcAccessMask=0,
            dstStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)

        self.render_pass = vkCreateRenderPass(self.device, VkRenderPassCreateInfo(
            sType=VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            attachmentCount=1, pAttachments=[color_attachment],
            subpassCount=1, pSubpasses=[subpass],
            dependencyCount=1, pDependencies=[dependency]), None)

        # Create pipeline with push constants
        vertex_input = VkPipelineVertexInputStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)

        input_assembly = VkPipelineInputAssemblyStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitiveRestartEnable=VK_FALSE)

        viewport = VkViewport(0, 0, WIDTH, HEIGHT, 0, 1)
        scissor = VkRect2D(VkOffset2D(0, 0), self.extent)

        viewport_state = VkPipelineViewportStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            viewportCount=1, pViewports=[viewport],
            scissorCount=1, pScissors=[scissor])

        rasterizer = VkPipelineRasterizationStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            depthClampEnable=VK_FALSE,
            rasterizerDiscardEnable=VK_FALSE,
            polygonMode=VK_POLYGON_MODE_FILL,
            lineWidth=1,
            cullMode=VK_CULL_MODE_NONE,  # No culling for 2D
            frontFace=VK_FRONT_FACE_CLOCKWISE,
            depthBiasEnable=VK_FALSE)

        multisampling = VkPipelineMultisampleStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            sampleShadingEnable=VK_FALSE,
            rasterizationSamples=VK_SAMPLE_COUNT_1_BIT)

        color_blend_attachment = VkPipelineColorBlendAttachmentState(
            colorWriteMask=VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            blendEnable=VK_FALSE)

        color_blending = VkPipelineColorBlendStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            logicOpEnable=VK_FALSE,
            attachmentCount=1,
            pAttachments=[color_blend_attachment])

        # Create descriptor set layout for storage buffer (Step 6)
        layout_binding = VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            stageFlags=VK_SHADER_STAGE_VERTEX_BIT)

        self.descriptor_set_layout = vkCreateDescriptorSetLayout(self.device,
            VkDescriptorSetLayoutCreateInfo(
                sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                bindingCount=1,
                pBindings=[layout_binding]), None)

        # Pipeline layout with descriptor set (no push constants needed anymore)
        self.pipeline_layout = vkCreatePipelineLayout(self.device,
            VkPipelineLayoutCreateInfo(
                sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                setLayoutCount=1,
                pSetLayouts=[self.descriptor_set_layout]), None)

        pipeline_info = VkGraphicsPipelineCreateInfo(
            sType=VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            stageCount=2,
            pStages=[vert_stage, frag_stage],
            pVertexInputState=vertex_input,
            pInputAssemblyState=input_assembly,
            pViewportState=viewport_state,
            pRasterizationState=rasterizer,
            pMultisampleState=multisampling,
            pColorBlendState=color_blending,
            layout=self.pipeline_layout,
            renderPass=self.render_pass,
            subpass=0)

        self.pipeline = vkCreateGraphicsPipelines(self.device, None, 1, [pipeline_info], None)[0]

        # Create framebuffers
        self.framebuffers = []
        for iv in self.image_views:
            fb = vkCreateFramebuffer(self.device, VkFramebufferCreateInfo(
                sType=VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                renderPass=self.render_pass,
                attachmentCount=1, pAttachments=[iv],
                width=WIDTH, height=HEIGHT, layers=1), None)
            self.framebuffers.append(fb)

        # Create command pool with reset flag
        self.command_pool = vkCreateCommandPool(self.device, VkCommandPoolCreateInfo(
            sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.queue_family_index,
            flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT), None)

        # Allocate command buffers
        self.command_buffers = vkAllocateCommandBuffers(self.device, VkCommandBufferAllocateInfo(
            sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=self.command_pool,
            level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=len(self.framebuffers)))

        # Create sync objects
        self.image_available = vkCreateSemaphore(self.device, VkSemaphoreCreateInfo(
            sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO), None)
        self.render_finished = vkCreateSemaphore(self.device, VkSemaphoreCreateInfo(
            sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO), None)

        self.vkAcquireNextImageKHR = vkGetInstanceProcAddr(self.instance, "vkAcquireNextImageKHR")
        self.vkQueuePresentKHR = vkGetInstanceProcAddr(self.instance, "vkQueuePresentKHR")

        # Create instance storage buffers (double buffered - Step 11)
        buffer_size = INSTANCE_SIZE * MAX_INSTANCES
        self.instance_buffers = []
        self.instance_memories = []
        for i in range(FRAMES_IN_FLIGHT):
            buf, mem = self._create_buffer(
                size=buffer_size,
                usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                properties=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            self.instance_buffers.append(buf)
            self.instance_memories.append(mem)
        print(f"Instance buffers created: {FRAMES_IN_FLIGHT}x {buffer_size} bytes ({MAX_INSTANCES} instances)")

        # Create descriptor pool for multiple sets
        pool_size = VkDescriptorPoolSize(
            type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=FRAMES_IN_FLIGHT)

        self.descriptor_pool = vkCreateDescriptorPool(self.device,
            VkDescriptorPoolCreateInfo(
                sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                maxSets=FRAMES_IN_FLIGHT,
                poolSizeCount=1,
                pPoolSizes=[pool_size]), None)

        # Allocate and bind descriptor sets (one per frame)
        self.descriptor_sets = []
        for i in range(FRAMES_IN_FLIGHT):
            desc_set = vkAllocateDescriptorSets(self.device,
                VkDescriptorSetAllocateInfo(
                    sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    descriptorPool=self.descriptor_pool,
                    descriptorSetCount=1,
                    pSetLayouts=[self.descriptor_set_layout]))[0]
            self.descriptor_sets.append(desc_set)

            # Bind buffer to descriptor set
            buffer_info = VkDescriptorBufferInfo(
                buffer=self.instance_buffers[i],
                offset=0,
                range=INSTANCE_SIZE * MAX_INSTANCES)

            write_descriptor = VkWriteDescriptorSet(
                sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=desc_set,
                dstBinding=0,
                dstArrayElement=0,
                descriptorCount=1,
                descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[buffer_info])

            vkUpdateDescriptorSets(self.device, 1, [write_descriptor], 0, None)

        # Create fences for CPU-GPU sync (one per frame in flight)
        self.in_flight_fences = []
        for i in range(FRAMES_IN_FLIGHT):
            fence = vkCreateFence(self.device, VkFenceCreateInfo(
                sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                flags=VK_FENCE_CREATE_SIGNALED_BIT), None)  # Start signaled
            self.in_flight_fences.append(fence)

        print(f"Double buffering initialized: {FRAMES_IN_FLIGHT} frames in flight")

        print("Vulkan initialized with instanced rendering!")
        return True

    def _record_command_buffer(self, cmd, framebuffer_index):
        """Record command buffer with current draw list."""
        vkResetCommandBuffer(cmd, 0)

        vkBeginCommandBuffer(cmd, VkCommandBufferBeginInfo(
            sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))

        clear_color = VkClearValue(color=VkClearColorValue(float32=[0.1, 0.1, 0.15, 1.0]))

        vkCmdBeginRenderPass(cmd, VkRenderPassBeginInfo(
            sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            renderPass=self.render_pass,
            framebuffer=self.framebuffers[framebuffer_index],
            renderArea=VkRect2D(VkOffset2D(0, 0), self.extent),
            clearValueCount=1,
            pClearValues=[clear_color]), VK_SUBPASS_CONTENTS_INLINE)

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipeline)

        # Bind current frame's descriptor set for storage buffer
        frame_idx = self.current_frame % FRAMES_IN_FLIGHT
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            self.pipeline_layout, 0, 1, [self.descriptor_sets[frame_idx]], 0, None)

        # Draw instances from storage buffer
        if self.instance_count > 0:
            vkCmdDraw(cmd, 3, self.instance_count, 0, 0)

        vkCmdEndRenderPass(cmd)
        vkEndCommandBuffer(cmd)

    def draw_frame(self):
        timer.start('gpu_draw')

        frame_idx = self.current_frame % FRAMES_IN_FLIGHT
        fence = self.in_flight_fences[frame_idx]

        # Wait for previous frame using this buffer to complete
        vkWaitForFences(self.device, 1, [fence], VK_TRUE, UINT64_MAX)
        vkResetFences(self.device, 1, [fence])

        try:
            image_index = self.vkAcquireNextImageKHR(
                self.device, self.swapchain, UINT64_MAX, self.image_available, None)
        except VkNotReady:
            self.draw_list.clear()
            timer.stop('gpu_draw')
            return

        # Record command buffer with current draw list
        cmd = self.command_buffers[image_index]
        self._record_command_buffer(cmd, image_index)

        # Submit with fence
        submit_info = VkSubmitInfo(
            sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
            waitSemaphoreCount=1,
            pWaitSemaphores=[self.image_available],
            pWaitDstStageMask=[VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT],
            commandBufferCount=1,
            pCommandBuffers=[cmd],
            signalSemaphoreCount=1,
            pSignalSemaphores=[self.render_finished])

        submit_list = ffi.new('VkSubmitInfo[1]', [submit_info])
        vkQueueSubmit(self.queue, 1, submit_list, fence)  # Signal fence when done

        # Present
        present_info = VkPresentInfoKHR(
            sType=VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            waitSemaphoreCount=1,
            pWaitSemaphores=[self.render_finished],
            swapchainCount=1,
            pSwapchains=[self.swapchain],
            pImageIndices=[image_index])

        self.vkQueuePresentKHR(self.queue, present_info)

        timer.stop('gpu_draw')

        # Advance frame counter for double buffering
        self.current_frame += 1

        # Clear draw list for next frame
        self.draw_list.clear()

    def process_events(self):
        events = sdl2.ext.get_events()
        for event in events:
            if event.type == sdl2.SDL_QUIT:
                self.running = False
                vkDeviceWaitIdle(self.device)
                return False
        return True

    def cleanup(self):
        vkDeviceWaitIdle(self.device)
        # Destroy fences
        for fence in self.in_flight_fences:
            vkDestroyFence(self.device, fence, None)
        # Destroy descriptor resources
        vkDestroyDescriptorPool(self.device, self.descriptor_pool, None)
        vkDestroyDescriptorSetLayout(self.device, self.descriptor_set_layout, None)
        # Destroy instance buffers
        for buf, mem in zip(self.instance_buffers, self.instance_memories):
            vkDestroyBuffer(self.device, buf, None)
            vkFreeMemory(self.device, mem, None)
        vkDestroySemaphore(self.device, self.image_available, None)
        vkDestroySemaphore(self.device, self.render_finished, None)
        vkDestroyCommandPool(self.device, self.command_pool, None)
        for fb in self.framebuffers:
            vkDestroyFramebuffer(self.device, fb, None)
        vkDestroyPipeline(self.device, self.pipeline, None)
        vkDestroyPipelineLayout(self.device, self.pipeline_layout, None)
        vkDestroyRenderPass(self.device, self.render_pass, None)
        vkDestroyShaderModule(self.device, self.vert_module, None)
        vkDestroyShaderModule(self.device, self.frag_module, None)
        for iv in self.image_views:
            vkDestroyImageView(self.device, iv, None)
        self.vkDestroySwapchainKHR(self.device, self.swapchain, None)
        vkDestroyDevice(self.device, None)
        self.vkDestroySurfaceKHR(self.instance, self.surface, None)
        self.vkDestroyDebugReportCallbackEXT(self.instance, self.callback, None)
        vkDestroyInstance(self.instance, None)
        sdl2.SDL_DestroyWindow(self.window)
        sdl2.SDL_Quit()


class RenderSystem(System):
    """Render system that renders entities with Position components."""

    # Default colors by entity name
    DEFAULT_COLORS = {
        'Player': (0.2, 0.6, 1.0, 1.0),   # Blue
        'Enemy': (1.0, 0.3, 0.3, 1.0),     # Red
        'Rock': (0.5, 0.5, 0.5, 1.0),      # Gray
        'Powerup': (1.0, 0.9, 0.2, 1.0),   # Gold
    }

    def __init__(self, renderer: VulkanRenderer):
        super().__init__()
        self.renderer = renderer

    def update(self, delta_time: float):
        # Build instance data from ECS entities
        timer.start('ecs_iteration')
        instances = []

        for entity, position in self.world.query(Position):
            # Check if renderable
            renderable = self.world.get_component(entity, Renderable)
            if renderable and not renderable.visible:
                continue

            # Get color from Color component or default based on name
            color = self.world.get_component(entity, Color)
            if color:
                r, g, b, a = color.r, color.g, color.b, color.a
            else:
                name = self.world.get_component(entity, Name)
                name_str = name.value if name else 'default'
                r, g, b, a = self.DEFAULT_COLORS.get(name_str, (1.0, 1.0, 1.0, 1.0))

            # Convert pixel position to NDC (-1 to 1)
            ndc_x = (position.x / WIDTH) * 2.0 - 1.0
            ndc_y = (position.y / HEIGHT) * 2.0 - 1.0

            # Get scale from Scale component or default to 1.0
            scale = self.world.get_component(entity, Scale)
            scale_x = scale.x if scale else 1.0
            scale_y = scale.y if scale else 1.0

            # Instance data: (x, y, scale_x, scale_y, r, g, b, a)
            instances.append((ndc_x, ndc_y, scale_x, scale_y, r, g, b, a))

        timer.stop('ecs_iteration')

        # Upload all instances to GPU and render
        self.renderer.update_instance_data(instances)
        self.renderer.draw_frame()


if __name__ == "__main__":
    import random

    print("=== Step 12: 10,000 Entity Stress Test ===\n")
    print("Testing performance with 10,000 moving entities.")
    print()

    renderer = VulkanRenderer()
    if not renderer.initialize():
        sys.exit(1)

    world = ArchetypeWorld()

    # Create 10,000 entities with random positions, velocities, colors, and scales
    NUM_ENTITIES = 10000
    print(f"Creating {NUM_ENTITIES} entities...")

    for i in range(NUM_ENTITIES):
        entity = world.create_entity()
        world.add_component(entity, Position(
            random.uniform(50, WIDTH - 50),
            random.uniform(50, HEIGHT - 50)))
        world.add_component(entity, Velocity(
            random.uniform(-100, 100),
            random.uniform(-100, 100)))
        world.add_component(entity, Scale(
            random.uniform(0.2, 0.5),
            random.uniform(0.2, 0.5)))
        world.add_component(entity, Color(
            random.random(),
            random.random(),
            random.random(),
            1.0))
        world.add_component(entity, Renderable())

    # Add systems (no health decay for stress test)
    world.add_system(MovementSystem())
    world.add_system(RenderSystem(renderer))

    print(f"Created {NUM_ENTITIES} entities!")
    print("All rendered with ONE draw call via storage buffer!\n")

    # Main loop
    clock = time.perf_counter
    last_time = clock() * 1000
    last_frame = clock()
    fps = 0

    while renderer.running:
        now = clock()
        delta_time = now - last_frame
        last_frame = now

        fps += 1
        if clock() * 1000 - last_time >= 1000:
            last_time = clock() * 1000
            print(f"FPS: {fps}")
            timer.report()
            fps = 0

        if not renderer.process_events():
            break

        world.update(delta_time)

    renderer.cleanup()
    print("\n=== Done ===")
