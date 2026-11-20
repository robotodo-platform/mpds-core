// SPDX-License-Identifier: Apache-2.0
#include "mpds/errors.hpp"

#include <iostream>

void test_main(int argc, char** argv);

int main(int argc, char** argv) {
    try {
        test_main(argc, argv);
    } catch (const mpds::UnsupportedError& error) {
        std::cerr << "SKIP: " << error.what() << '\n';
        return 77;
    }
    return 0;
}
