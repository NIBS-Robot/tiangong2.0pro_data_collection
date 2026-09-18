#include "../build/dora-node-api.h"
#include <iostream>
#include <vector>

int run(DoraNode& node) {
    unsigned char counter = 0;

    for (int i = 0; i < 20; i++) {
        auto event = next_event(node.events);
        if (!event.operator->()) {  // Check if Box is empty
            std::cerr << "[c++ node] ERROR: unexpected end of event\n";
            return -1;
        }

        auto ty = event_type(event);

        if (ty == DoraEventType::Input) {
            auto input = event_as_input(std::move(event));
            
            std::cout << "[c++ node] received input on " << input.id.c_str() << "\n";
            
            // Process input data
            counter++;
            std::vector<uint8_t> output_data = {counter};
            
            // Send output
            auto result = send_output(
                node.send_output,
                "counter",
                rust::Slice<const uint8_t>(output_data.data(), output_data.size())
            );
            
            if (!result.error.empty()) {
                std::cerr << "failed to send output: " << result.error.c_str() << "\n";
                return 1;
            }

        } else if (ty == DoraEventType::Stop) {
            std::cout << "[c++ node] received stop event\n";
            return 0;
        }
    }

    return 0;
}

int main() {
    std::cout << "HELLO FROM C++ (using C++ API)\n";

    auto node = init_dora_node();
    auto ret = run(node);

    std::cout << "GOODBYE FROM C++ node (using C++ API)\n";

    return ret;
}
