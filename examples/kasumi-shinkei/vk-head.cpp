// Optional final projection. No Vulkan handles cross the decoder worker.
#include "vk-head.h"
#include "ggml-cpu.h"
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace shinkei {
namespace {
#include "head-spv.h"
constexpr uint32_t chunks=4, rows=151936/chunks, row_bytes=2100;
constexpr size_t chunk_bytes=rows*row_bytes;
constexpr uint32_t vocab=151936,tiles=(vocab+255)/256;
constexpr size_t input_bytes=2920, output_bytes=vocab*sizeof(float)+(tiles+1)*sizeof(uint32_t);
void check(VkResult r) {
    if (r!=VK_SUCCESS) throw std::runtime_error("Vulkan non disponibile o memoria insufficiente");
}

struct buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void * ptr{};
    size_t bytes{};
};
}

struct vk_head::data {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    uint32_t family{};
    VkQueue queue{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeline_layout{};
    VkDescriptorPool descriptors{};
    VkShaderModule shader{};
    VkPipeline pipeline{};
    VkCommandPool commands{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    buffer weights[chunks], input, output;

    void release(buffer & b) {
        if (b.ptr) vkUnmapMemory(device,b.memory);
        if (b.handle) vkDestroyBuffer(device,b.handle,nullptr);
        if (b.memory) vkFreeMemory(device,b.memory,nullptr);
    }

    ~data() {
        if (device) {
            vkDeviceWaitIdle(device);
            if (fence) vkDestroyFence(device,fence,nullptr);
            if (commands) vkDestroyCommandPool(device,commands,nullptr);
            if (pipeline) vkDestroyPipeline(device,pipeline,nullptr);
            if (shader) vkDestroyShaderModule(device,shader,nullptr);
            if (descriptors) vkDestroyDescriptorPool(device,descriptors,nullptr);
            if (pipeline_layout) vkDestroyPipelineLayout(device,pipeline_layout,nullptr);
            if (layout) vkDestroyDescriptorSetLayout(device,layout,nullptr);
            for (auto & b:weights) release(b);
            release(input);
            release(output);
            vkDestroyDevice(device,nullptr);
        }
        if (instance) vkDestroyInstance(instance,nullptr);
    }

    void allocate(buffer & b,size_t bytes) {
        b.bytes=bytes;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size=bytes;
        info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device,&info,nullptr,&b.handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device,b.handle,&req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(physical,&props);
        const VkMemoryPropertyFlags flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i=0;i<props.memoryTypeCount;i++) {
            if (!(req.memoryTypeBits&(1u<<i)) || (props.memoryTypes[i].propertyFlags&flags)!=flags) continue;
            VkMemoryAllocateInfo mem{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mem.allocationSize=req.size;
            mem.memoryTypeIndex=i;
            check(vkAllocateMemory(device,&mem,nullptr,&b.memory));
            check(vkBindBufferMemory(device,b.handle,b.memory,0));
            check(vkMapMemory(device,b.memory,0,bytes,0,&b.ptr));
            return;
        }
        throw std::runtime_error("Vulkan senza memoria condivisa compatibile");
    }

    void open(const uint8_t * q6) {
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=0;
        check(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        if (!count) throw std::runtime_error("Nessuna GPU Vulkan");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        for (auto candidate:devices) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(candidate,&props);
            if (props.limits.maxStorageBufferRange<chunk_bytes ||
                props.limits.maxComputeWorkGroupCount[0]<rows) continue;
            uint32_t n=0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate,&n,nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate,&n,families.data());
            for (uint32_t i=0;i<n;++i) {
                if (families[i].queueFlags&VK_QUEUE_COMPUTE_BIT) {
                    physical=candidate; family=i; break;
                }
            }
            if (physical) break;
        }
        if (!physical) throw std::runtime_error("Vulkan compute non disponibile");
        float priority=1.0f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi;
        check(vkCreateDevice(physical,&di,nullptr,&device));
        vkGetDeviceQueue(device,family,0,&queue);

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i=0;i<3;i++) bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount=3; li.pBindings=bindings;
        check(vkCreateDescriptorSetLayout(device,&li,nullptr,&layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,4};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount=1; pli.pSetLayouts=&layout;
        pli.pushConstantRangeCount=1; pli.pPushConstantRanges=&range;
        check(vkCreatePipelineLayout(device,&pli,nullptr,&pipeline_layout));
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize=sizeof(head_spv); mi.pCode=head_spv;
        check(vkCreateShaderModule(device,&mi,nullptr,&shader));
        VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pc.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; pc.stage.module=shader;
        pc.stage.pName="main"; pc.layout=pipeline_layout;
        check(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pc,nullptr,&pipeline));

        allocate(input,input_bytes);
        allocate(output,output_bytes);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3*chunks};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets=chunks; pi.poolSizeCount=1; pi.pPoolSizes=&ps;
        check(vkCreateDescriptorPool(device,&pi,nullptr,&descriptors));
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex=family;
        check(vkCreateCommandPool(device,&cpi,nullptr,&commands));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool=commands; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount=1;
        check(vkAllocateCommandBuffers(device,&ai,&cmd));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd,&begin));
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        for (uint32_t i=0;i<chunks;++i) {
            allocate(weights[i],chunk_bytes);
            std::memcpy(weights[i].ptr,q6+i*chunk_bytes,chunk_bytes);
            VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            alloc.descriptorPool=descriptors; alloc.descriptorSetCount=1; alloc.pSetLayouts=&layout;
            VkDescriptorSet set{};
            check(vkAllocateDescriptorSets(device,&alloc,&set));
            buffer * bufs[]={&weights[i],&input,&output};
            VkDescriptorBufferInfo infos[3]{};
            VkWriteDescriptorSet writes[3]{};
            for (uint32_t j=0;j<3;j++) {
                infos[j]={bufs[j]->handle,0,bufs[j]->bytes};
                auto & w=writes[j];
                w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet=set; w.dstBinding=j; w.descriptorCount=1;
                w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo=&infos[j];
            }
            vkUpdateDescriptorSets(device,3,writes,0,nullptr);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline_layout,0,1,&set,0,nullptr);
            uint32_t base=i*rows;
            vkCmdPushConstants(cmd,pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&base);
            vkCmdDispatch(cmd,rows,1,1);
        }
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        // The last descriptor set still binds the shared output. Neither
        // reduction reads weights. Synchronize on the queue, not the host.
        for (uint32_t mode:{vocab,vocab+1}) {
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            vkCmdPushConstants(cmd,pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&mode);
            vkCmdDispatch(cmd,mode==vocab ? tiles : 1,1,1);
        }
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        check(vkEndCommandBuffer(cmd));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device,&fi,nullptr,&fence));
    }
};

vk_head::vk_head(const void * q6,size_t bytes):state(new data) {
    if (bytes!=chunks*chunk_bytes || ggml_row_size(GGML_TYPE_Q8_K,2560)!=input_bytes ||
        !ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float)
        throw std::runtime_error("Formato Vulkan incompatibile");
    state->open(static_cast<const uint8_t *>(q6));
}

vk_head::~vk_head()=default;

const float * vk_head::compute(const float * hidden,int & token) {
    auto & s=*state;
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(hidden,s.input.ptr,2560);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount=1; si.pCommandBuffers=&s.cmd;
    check(vkResetFences(s.device,1,&s.fence));
    check(vkQueueSubmit(s.queue,1,&si,s.fence));
    check(vkWaitForFences(s.device,1,&s.fence,VK_TRUE,UINT64_MAX));
    uint32_t selected;
    std::memcpy(&selected,static_cast<const uint8_t *>(s.output.ptr)+output_bytes-sizeof(selected),sizeof(selected));
    if (selected>=vocab) throw std::runtime_error("Selezione Vulkan non valida");
    token=int(selected);
    return static_cast<const float *>(s.output.ptr);
}
}
