"""
Vulkan renderer implementation.

This module handles all Vulkan-specific code for rendering.
It has no knowledge of ECS - it simply receives instance data and renders it.
"""

import ctypes
import os

import sdl2
import sdl2.ext
from vulkan import *

from config import WIDTH, HEIGHT, INSTANCE_SIZE, MAX_INSTANCES, FRAMES_IN_FLIGHT


class VulkanRenderer:
    """
    Vulkan renderer with instanced rendering via storage buffers.

    This class is responsible for:
    - Vulkan initialization (instance, device, swapchain, pipeline)
    - Managing GPU buffers for instance data
    - Recording and submitting command buffers
    - Presenting frames to the screen

    It does NOT know about ECS - it receives pre-packed instance data.
    """

    def __init__(self):
        self.running = True
        self.instance_count = 0  # Number of instances to draw
        self.current_frame = 0  # For double buffering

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
        """
        Write instance data to the current frame's GPU buffer.

        Each instance is (x, y, scale_x, scale_y, r, g, b, a, world_id) - 10 floats = 40 bytes.
        Positions should be in NDC (-1 to 1 range).
        """
        if not instances:
            self.instance_count = 0
            return

        count = min(len(instances), MAX_INSTANCES)
        self.instance_count = count

        # Use current frame's buffer
        frame_idx = self.current_frame % FRAMES_IN_FLIGHT
        memory = self.instance_memories[frame_idx]

        # Map memory and write data
        data_ptr = vkMapMemory(self.device, memory, 0,
                               count * INSTANCE_SIZE, 0)

        # Pack instance data as floats using ffi.new (12 floats per instance: 9 data + 3 padding for std430)
        float_array = ffi.new(f'float[{count * 12}]')
        for i, inst in enumerate(instances[:count]):
            base = i * 12  # 12 floats per instance (48 bytes)
            float_array[base + 0] = inst[0]   # x
            float_array[base + 1] = inst[1]   # y
            float_array[base + 2] = inst[2]   # scale_x
            float_array[base + 3] = inst[3]   # scale_y
            float_array[base + 4] = inst[4]   # r
            float_array[base + 5] = inst[5]   # g
            float_array[base + 6] = inst[6]   # b
            float_array[base + 7] = inst[7]   # a
            float_array[base + 8] = inst[8]   # world_id
            float_array[base + 9] = inst[9] if len(inst) > 9 else 0.0  # shape (0=tri, 1=quad)
            float_array[base + 10] = 0.0      # padding
            float_array[base + 11] = 0.0      # padding

        # Copy to mapped memory
        ffi.memmove(data_ptr, float_array, count * INSTANCE_SIZE)

        vkUnmapMemory(self.device, memory)

    def initialize(self, title: str = "ECS Warp"):
        """Initialize Vulkan and create all required resources."""
        # Init SDL2
        if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO) != 0:
            raise Exception(sdl2.SDL_GetError())

        self.window = sdl2.SDL_CreateWindow(
            title.encode('utf-8'),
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
            pApplicationName=title,
            applicationVersion=VK_MAKE_VERSION(1, 0, 0),
            pEngineName="ECS Warp",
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
        path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
            blendEnable=VK_TRUE,
            srcColorBlendFactor=VK_BLEND_FACTOR_SRC_ALPHA,
            dstColorBlendFactor=VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp=VK_BLEND_OP_ADD,
            srcAlphaBlendFactor=VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor=VK_BLEND_FACTOR_ZERO,
            alphaBlendOp=VK_BLEND_OP_ADD)

        color_blending = VkPipelineColorBlendStateCreateInfo(
            sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            logicOpEnable=VK_FALSE,
            attachmentCount=1,
            pAttachments=[color_blend_attachment])

        # Create descriptor set layout for storage buffer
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

        # Pipeline layout with descriptor set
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

        # Create instance storage buffers (double buffered)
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

        # Draw instances from storage buffer (6 vertices = quad for circles)
        if self.instance_count > 0:
            vkCmdDraw(cmd, 6, self.instance_count, 0, 0)

        vkCmdEndRenderPass(cmd)
        vkEndCommandBuffer(cmd)

    def draw_frame(self):
        """Submit the current frame for rendering."""
        frame_idx = self.current_frame % FRAMES_IN_FLIGHT
        fence = self.in_flight_fences[frame_idx]

        # Wait for previous frame using this buffer to complete
        vkWaitForFences(self.device, 1, [fence], VK_TRUE, UINT64_MAX)
        vkResetFences(self.device, 1, [fence])

        try:
            image_index = self.vkAcquireNextImageKHR(
                self.device, self.swapchain, UINT64_MAX, self.image_available, None)
        except VkNotReady:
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

        # Advance frame counter for double buffering
        self.current_frame += 1

    def process_events(self):
        """Process SDL events. Returns False if quit requested."""
        events = sdl2.ext.get_events()
        for event in events:
            if event.type == sdl2.SDL_QUIT:
                self.running = False
                vkDeviceWaitIdle(self.device)
                return False
        return True

    def cleanup(self):
        """Release all Vulkan resources."""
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
