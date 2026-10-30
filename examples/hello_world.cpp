#include "mpds/dataset.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

int main(int argc, char** argv) {
    try {
        const std::filesystem::path path = argc > 1 ? argv[1] : "hello_world.mp4";
        const std::string message = "Hello, MPDS!";

        jsoncons::ojson schema(jsoncons::json_object_arg);
        schema["features"]["message"]["type"] = "text/plain";
        schema["features"]["message"]["time_base"] = 1;

        {
            auto dataset = mpds::Dataset::create(path, mpds::Metadata(std::move(schema)));

            dataset
                ->write(mpds::Timestamp(1, 1),
                        {{"message", mpds::Bytes(message.begin(), message.end())}})
                .get();
            dataset->close().get();
        }

        auto dataset = mpds::Dataset::open(path);
        const auto row = dataset->read(mpds::Timestamp(1, 1)).get();
        const auto& value = std::get<mpds::Bytes>(row.at("message"));
        const std::string result(value.begin(), value.end());

        if (result != message)
            throw std::runtime_error("MPDS round-trip returned the wrong message");

        dataset->close().get();

        std::cout << result << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "MPDS hello world: " << error.what() << std::endl;
        return 1;
    }
}
