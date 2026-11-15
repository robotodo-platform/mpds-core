#pragma once

#include "mpds/container/mp4.hpp"
#include "mpds/dataset/spec.hpp"
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace mpds::dataset_detail {

struct ResolvedColumn {
    container::TrackIndex track;
    std::optional<codecs::CodecConfig> config_override;
};

struct ResolvedDataset {
    DatasetSpec spec;
    std::map<std::string, ResolvedColumn> columns;
};

// Returns nullopt for non-legacy metadata. All legacy interpretation stays in
// the implementation, never in the container or normal Dataset read path.
std::optional<ResolvedDataset> resolve_legacy(std::string_view metadata,
                                              container::MP4Container& container);

} // namespace mpds::dataset_detail
