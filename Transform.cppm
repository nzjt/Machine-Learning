export module Transform;

import std;

export struct Transform {
    struct Parameters {
        double mean = 0, range = 1;
    };
    std::vector<Parameters> params;

    Transform(int n) : params(n) {}

    void fit(const std::vector<double> &x) {
        std::vector<std::vector<double>> x2(x.size());
        for (int i = 0; i < x.size(); ++i) {
            x2[i] = {x[i]};
        }
        fit(x2);
    }

    void fit(const std::vector<std::vector<double>> &x) {
        int m = x.size(), n = x[0].size();
        for (int i = 0; i < n; ++i) {
            double mn = x[0][i], mx = x[0][i], sum = x[0][i];
            for (int j = 0; ++j < m;) {
                mn = std::min(mn, x[j][i]);
                mx = std::max(mx, x[j][i]);
                sum += x[j][i];
            }
            params[i] = {sum / m, mn == mx ? 1 : mx - mn};
        }
    }

    [[nodiscard]] std::vector<double> operator()(const std::vector<double> &x) const {
        int n = x.size();
        std::vector<double> ret(n);
        for (int i = 0; i < n; ++i) {
            ret[i] = (x[i] - params[i].mean) / params[i].range;
        }
        return ret;
    }

    template <class T>
    [[nodiscard]] std::vector<T> operator()(const std::vector<T> &x) const {
        std::vector<T> ret;
        for (int i = 0; i < x.size(); ++i) {
            ret.push_back((*this)(x[i]));
        }
        return ret;
    }

    [[nodiscard]] std::vector<double> inverse(const std::vector<double> &x) const {
        int n = x.size();
        std::vector<double> ret(n);
        for (int i = 0; i < n; ++i) {
            ret[i] = x[i] * params[i].range + params[i].mean;
        }
        return ret;
    }

    template <class T>
    [[nodiscard]] std::vector<T> inverse(const std::vector<T> &x) const {
        std::vector<T> ret;
        for (int i = 0; i < x.size(); ++i) {
            ret.push_back(inverse(x[i]));
        }
        return ret;
    }
};
