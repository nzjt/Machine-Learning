module;

#include <cassert>

export module TensorLayout;

import std;

export struct TensorLayout {
    std::vector<size_t> shape;
    std::vector<std::size_t> stride;

    template <std::integral... U>
    explicit TensorLayout(U... args) : shape{static_cast<std::size_t>(args)...}, stride(sizeof...(args)) {
        static_assert(sizeof...(args) >= 1);

        std::size_t current_stride = 1;
        for (std::size_t i = sizeof...(args); i-- > 0;) {
            stride[i] = current_stride;
            current_stride *= shape[i];
        }
    }

    template <std::integral... U>
    [[nodiscard]] std::size_t getOffset(U... args) const {
        assert(sizeof...(args) == shape.size());

        std::array<std::size_t, sizeof...(args)> indices{
            static_cast<std::size_t>(args)...
        };
        std::size_t offset = 0;
        for (std::size_t i = 0; i < sizeof...(args); ++i) {
            assert(indices[i] < shape[i]);
            offset += stride[i] * indices[i];
        }

        return offset;
    }

    [[nodiscard]] std::size_t size() const {
        return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies{});
    }
};
