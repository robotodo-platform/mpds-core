// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <gst/gst.h>
#include <map>
#include <memory>
#include <mutex>

namespace mpds::codecs::detail {

// Keep device contexts across independent codec sessions. GStreamer's CUDA
// plugins publish persistent GstContexts, including the device ID, so sharing
// them does not require linking CUDA or retaining decoders/pipelines.
class CudaContexts {
  public:
    void handle(GstMessage* message) {
        if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_HAVE_CONTEXT) {
            GstContext* published = nullptr;
            gst_message_parse_have_context(message, &published);
            std::shared_ptr<GstContext> context(published, gst_context_unref);
            guint device;
            if (!gst_context_has_context_type(context.get(), "gst.cuda.context") ||
                !gst_context_is_persistent(context.get()) ||
                !gst_structure_get_uint(gst_context_get_structure(context.get()), "cuda-device-id",
                                        &device))
                return;
            std::lock_guard lock(mutex_);
            contexts_.try_emplace(device, std::move(context));
        } else if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_NEED_CONTEXT) {
            const gchar* type = nullptr;
            gst_message_parse_context_type(message, &type);
            if (g_strcmp0(type, "gst.cuda.context") != 0 ||
                !GST_IS_ELEMENT(GST_MESSAGE_SRC(message)))
                return;
            auto* element = GST_ELEMENT(GST_MESSAGE_SRC(message));
            auto* property =
                g_object_class_find_property(G_OBJECT_GET_CLASS(element), "cuda-device-id");
            if (!property || !(property->flags & G_PARAM_READABLE))
                return;
            // Device-specific factories expose uint; transforms allow -1 for
            // automatic selection. Never supply a context for another device.
            gint64 device;
            if (G_IS_PARAM_SPEC_UINT(property)) {
                guint value;
                g_object_get(element, "cuda-device-id", &value, nullptr);
                device = value;
            } else if (G_IS_PARAM_SPEC_INT(property)) {
                gint value;
                g_object_get(element, "cuda-device-id", &value, nullptr);
                device = value;
            } else {
                return;
            }
            std::shared_ptr<GstContext> context;
            {
                std::lock_guard lock(mutex_);
                auto found =
                    device < 0 ? contexts_.begin() : contexts_.find(static_cast<guint>(device));
                if (found != contexts_.end())
                    context = found->second;
            }
            // Setting a context can synchronously post more bus messages.
            // Do not hold the registry lock across GStreamer calls.
            if (context)
                gst_element_set_context(element, context.get());
        }
    }

  private:
    std::mutex mutex_;
    std::map<guint, std::shared_ptr<GstContext>> contexts_;
};

inline CudaContexts& cuda_contexts() {
    static CudaContexts contexts;
    return contexts;
}

} // namespace mpds::codecs::detail
