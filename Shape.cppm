export module Shape;

import std;

export {
    using Shape = std::vector<std::size_t>;

    Shape broadcastShape(const Shape &a, const Shape &b) {
        if (a.size() > b.size()) {
            return broadcastShape(b, a);
        }

        Shape ret = b;
        auto it = ret.end() - a.size();
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (it[i] == 1) {
                it[i] = a[i];
            } else if (a[i] != 1 and a[i] != it[i]) {
                throw std::invalid_argument("Incompatible shapes");
            }
        }

        return ret;
    }
}