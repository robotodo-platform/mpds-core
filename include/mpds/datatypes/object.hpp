// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

namespace mpds {

// Any JSON value, not necessarily a JSON object.
using Object = nlohmann::ordered_json;

} // namespace mpds
