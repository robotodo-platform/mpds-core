#include "mpds/metadata.hpp"
#include <charconv>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace mpds {
namespace {
void validate_keys(simdjson::dom::element element, unsigned depth = 0) {
    if (depth > 128)
        throw std::invalid_argument("JSON nesting exceeds 128");
    if (element.is_object()) {
        std::unordered_set<std::string_view> keys;
        auto obj = element.get_object().value();
        for (const auto member : obj) {
            if (!keys.insert(member.key).second)
                throw std::invalid_argument("duplicate JSON key");
            validate_keys(member.value, depth + 1);
        }
    } else if (element.is_array()) {
        auto arr = element.get_array().value();
        for (const auto child : arr)
            validate_keys(child, depth + 1);
    }
}
} // namespace

utils::Fraction Metadata::timebase(simdjson::dom::element feature) {
    auto f = feature.at_key("time_base");
    if (f.error() == simdjson::NO_SUCH_FIELD)
        return {1, 1'000'000};
    if (f.error())
        throw std::invalid_argument("invalid MPDS time_base");
    const auto value = f.value();
    utils::Fraction result;
    if (value.is_string())
        result = utils::Fraction::parse(value.get_string().value());
    else if (value.is_int64())
        result = {value.get_int64().value(), 1};
    else if (value.is_uint64()) {
        const auto n = value.get_uint64().value();
        if (n > INT64_MAX)
            throw std::invalid_argument("MPDS time_base exceeds int64 bounds");
        result = {static_cast<std::int64_t>(n), 1};
    } else if (value.is_double())
        result = utils::Fraction::from_double(value.get_double().value());
    else
        throw std::invalid_argument("MPDS time_base must be a number or rational string");
    if (result <= utils::Fraction{})
        throw std::invalid_argument("MPDS time_base must be positive");
    return result;
}

Metadata::Metadata(jsoncons::ojson document) : Metadata(std::string_view(document.to_string())) {}

Metadata Metadata::parse(std::string_view text) {
    return Metadata(text);
}

Metadata::Metadata(std::string_view text) : parser_(std::make_shared<simdjson::dom::parser>()) {
    const auto err = parser_->parse(text).get(document_);
    if (err)
        throw std::invalid_argument(std::string("invalid JSON: ") + simdjson::error_message(err));
    validate_keys(document_);
    if (!document_.is_object())
        throw std::invalid_argument("MPDS metadata must be a JSON object");
    if (auto ver = document_.at_key("version"); !ver.error()) {
        if (!ver.value().is_string())
            throw std::invalid_argument("invalid MPDS metadata version");
        std::string_view version = ver.value().get_string().value();
        if (version.empty())
            throw std::invalid_argument("invalid MPDS metadata version");
        // mpds-python accepts any semantic version whose major is not newer
        // than the supported MPDS major (including 0.x.y).
        std::size_t offset = 0;
        unsigned major = 0;
        for (int component = 0; component < 3; ++component) {
            const auto start = offset;
            if (start == version.size() || version[start] < '0' || version[start] > '9')
                throw std::invalid_argument("invalid MPDS metadata semantic version");
            while (offset < version.size() && version[offset] >= '0' && version[offset] <= '9')
                ++offset;
            if (offset - start > 1 && version[start] == '0')
                throw std::invalid_argument("invalid MPDS metadata semantic version");
            unsigned number = 0;
            const auto [end, ec] =
                std::from_chars(version.data() + start, version.data() + offset, number);
            if (ec != std::errc{} || end != version.data() + offset)
                throw std::invalid_argument("invalid MPDS metadata semantic version");
            if (component == 0)
                major = number;
            if (component != 2) {
                if (offset == version.size() || version[offset] != '.')
                    throw std::invalid_argument("invalid MPDS metadata semantic version");
                ++offset;
            }
        }
        if (offset < version.size()) {
            if (version[offset] != '-' && version[offset] != '+')
                throw std::invalid_argument("invalid MPDS metadata semantic version");
            for (std::size_t i = offset + 1; i < version.size(); ++i) {
                const char c = version[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      c == '-' || c == '.' || c == '+'))
                    throw std::invalid_argument("invalid MPDS metadata semantic version");
                if ((c == '.' || c == '+') && (i == offset + 1 || i + 1 == version.size() ||
                                               version[i - 1] == '.' || version[i - 1] == '+'))
                    throw std::invalid_argument("invalid MPDS metadata semantic version");
            }
            if (offset + 1 == version.size())
                throw std::invalid_argument("invalid MPDS metadata semantic version");
        }
        if (major > 1)
            throw std::invalid_argument("unsupported MPDS metadata version");
        version_ = version;
    }
    auto entries = document_.at_key("features");
    if (entries.error() || !entries.value().is_object())
        throw std::invalid_argument("MPDS metadata requires a features object");
    std::unordered_set<std::size_t> used;
    auto features = entries.value().get_object().value();
    for (const auto [key, declaration] : features) {
        std::string name(key);
        if (name.empty())
            throw std::invalid_argument("empty MPDS feature name");
        auto type = declaration.at_key("type");
        if (type.error() || !type.value().is_string())
            throw std::invalid_argument("MPDS feature requires a type: " + name);
        std::string kind(type.value().get_string().value());
        if (kind.empty())
            throw std::invalid_argument("MPDS feature requires a type: " + name);
        std::size_t index = features_.size();
        if (auto number = declaration.at_key("index"); !number.error()) {
            if (!number.value().is_int64() && !number.value().is_uint64())
                throw std::invalid_argument("invalid MPDS feature index: " + name);
            auto candidate = number.value().get_uint64();
            if (candidate.error() || candidate.value() > std::numeric_limits<std::size_t>::max())
                throw std::invalid_argument("invalid MPDS feature index: " + name);
            index = static_cast<std::size_t>(candidate.value());
        }
        if (!used.insert(index).second)
            throw std::invalid_argument("duplicate MPDS feature index");
        features_.push_back(
            {std::move(name), std::move(kind), timebase(declaration), index, declaration});
    }
}

std::string Metadata::serialize() const {
    // Metadata is the only MPDS layer that normalizes schema defaults.
    // Use a typed ordered document; no manual JSON syntax assembly.
    auto document = jsoncons::ojson::parse(simdjson::to_string(document_));
    if (!document.contains("version"))
        document["version"] = version_;
    for (const auto& feature : features_) {
        auto& declaration = document["features"][feature.name];
        if (!declaration.contains("index"))
            declaration["index"] = static_cast<std::uint64_t>(feature.index);
        if (!declaration.contains("time_base"))
            declaration["time_base"] = std::to_string(feature.time_base.numerator()) + "/" +
                                       std::to_string(feature.time_base.denominator());
    }
    return document.to_string();
}

} // namespace mpds
