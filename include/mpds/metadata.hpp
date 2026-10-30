#pragma once
#include "mpds/utils/fraction.hpp"
#include <cstddef>
#include <jsoncons/json.hpp>
#include <memory>
#include <simdjson.h>
#include <string>
#include <string_view>
#include <vector>

namespace mpds {
struct FeatureInfo {
    std::string name;
    std::string type;
    utils::Fraction time_base{1, 1'000'000};
    std::size_t index = 0;
    simdjson::dom::element metadata;
};

// MPDS schema semantics, not a generic JSON abstraction.
class Metadata {
  public:
    // Construct from a structured document; serialized JSON is for I/O only.
    explicit Metadata(jsoncons::ojson document);
    static Metadata parse(std::string_view text);

    std::string_view version() const noexcept {
        return version_;
    }

    simdjson::dom::element document() const noexcept {
        return document_;
    }

    const std::vector<FeatureInfo>& features() const noexcept {
        return features_;
    }

    std::string serialize() const;

  private:
    explicit Metadata(std::string_view text);
    static utils::Fraction timebase(simdjson::dom::element declaration);
    std::string version_ = "1.1.0";
    std::shared_ptr<simdjson::dom::parser> parser_;
    simdjson::dom::element document_;
    std::vector<FeatureInfo> features_;
};
} // namespace mpds
