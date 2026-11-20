// SPDX-License-Identifier: Apache-2.0
#include "../../../src/codecs/av_gstreamer/contexts.hpp"
#include <future>
#include <stdexcept>
#include <vector>

namespace {
// A context consumer with the same documented device-selector property as
// GStreamer CUDA elements. No driver is needed to test device routing/lifetime.
struct ContextConsumer {
    GstElement parent;
    gint device = -1;
};

struct ContextConsumerClass {
    GstElementClass parent;
};
G_DEFINE_TYPE(ContextConsumer, context_consumer, GST_TYPE_ELEMENT)

void context_consumer_class_init(ContextConsumerClass* klass) {
    auto* object = G_OBJECT_CLASS(klass);
    object->get_property = [](GObject* object, guint, GValue* value, GParamSpec*) {
        g_value_set_int(value, reinterpret_cast<ContextConsumer*>(object)->device);
    };
    object->set_property = [](GObject* object, guint, const GValue* value, GParamSpec*) {
        reinterpret_cast<ContextConsumer*>(object)->device = g_value_get_int(value);
    };
    g_object_class_install_property(object, 1,
                                    g_param_spec_int("cuda-device-id", "Device", "Device selector",
                                                     -1, G_MAXINT, -1, G_PARAM_READWRITE));
}

void context_consumer_init(ContextConsumer* self) {
    self->device = -1;
}

using Context = std::unique_ptr<GstContext, decltype(&gst_context_unref)>;
using Element = std::unique_ptr<GstElement, decltype(&gst_object_unref)>;

Element consumer(gint device) {
    return Element(
        GST_ELEMENT(g_object_new(context_consumer_get_type(), "cuda-device-id", device, nullptr)),
        gst_object_unref);
}

void publish(mpds::codecs::detail::CudaContexts& contexts, GstElement* source, guint device,
             gboolean persistent = TRUE, const char* type = "gst.cuda.context") {
    auto* context = gst_context_new(type, persistent);
    gst_structure_set(gst_context_writable_structure(context), "cuda-device-id", G_TYPE_UINT,
                      device, nullptr);
    auto* message = gst_message_new_have_context(GST_OBJECT(source), context);
    contexts.handle(message);
    gst_message_unref(message);
}

Context request(mpds::codecs::detail::CudaContexts& contexts, GstElement* element) {
    auto* message = gst_message_new_need_context(GST_OBJECT(element), "gst.cuda.context");
    contexts.handle(message);
    gst_message_unref(message);
    return Context(gst_element_get_context(element, "gst.cuda.context"), gst_context_unref);
}

void check(bool value, const char* reason) {
    if (!value)
        throw std::runtime_error(reason);
}

void test_device_context_routing() {
    mpds::codecs::detail::CudaContexts contexts;
    auto source = consumer(-1);
    check(!request(contexts, source.get()), "empty context registry answered a request");
    publish(contexts, source.get(), 0, FALSE);
    publish(contexts, source.get(), 0, TRUE, "unrelated.context");
    check(!request(contexts, source.get()), "nonpersistent/foreign context was retained");
    publish(contexts, source.get(), 0);
    publish(contexts, source.get(), 1);
    auto first = consumer(0);
    auto second = consumer(1);
    auto absent = consumer(2);
    auto a = request(contexts, first.get());
    auto b = request(contexts, second.get());
    check(a && b && a.get() != b.get(), "device contexts were mixed");
    check(!request(contexts, absent.get()), "unavailable device borrowed another device context");
    first.reset();
    auto reopened = consumer(0);
    check(request(contexts, reopened.get()).get() == a.get(),
          "context was lost when its consumer closed");
    auto automatic = consumer(-1);
    check(static_cast<bool>(request(contexts, automatic.get())),
          "automatic device could not reuse a context");

    std::vector<std::future<void>> jobs;
    for (gint device : {0, 1, 0, 1}) {
        jobs.push_back(std::async(std::launch::async, [&, device] {
            for (int i = 0; i < 100; ++i) {
                auto element = consumer(device);
                auto context = request(contexts, element.get());
                guint actual = 99;
                check(context &&
                          gst_structure_get_uint(gst_context_get_structure(context.get()),
                                                 "cuda-device-id", &actual) &&
                          actual == static_cast<guint>(device),
                      "concurrent context request used the wrong device");
                publish(contexts, element.get(), device);
            }
        }));
    }
    for (auto& job : jobs)
        job.get();
}
} // namespace

void test_main(int, char**) {
    gst_init(nullptr, nullptr);
    test_device_context_routing();
}
