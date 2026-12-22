export module linalg;

import std;

export {
    std::ostream &operator<<(std::ostream &o, const std::vector<double> &x) {
        o << '[';
        for (auto &xi: x) o << xi << ' ';
        return o << "\b]";
    }

    std::ostream &operator<<(std::ostream &o, const std::vector<std::vector<double>> &mat) {
        o << '[';
        for (int i = 0; i < mat.size(); ++i) {
            for (int j = 0; j < mat[i].size(); ++j) {
                if (i or j) {
                    o << ' ';
                }
                o << mat[i][j];
            }
            if (i + 1 == mat.size()) {
                o << ']';
            } else {
                o << std::endl;
            }
        }
        return o;
    }

    template <class T>
    std::vector<T> operator*=(std::vector<T> &a, const std::vector<T> &b) {
        for (int i = 0; i < a.size(); ++i) a[i] *= b[i];
        return a;
    }

    template <class T>
    std::vector<T> operator*(std::vector<T> a, const std::vector<T> &b) {
        return a *= b;
    }

    template <class T, class U>
    std::vector<T> operator*=(std::vector<T> &a, const U &b) {
        for (auto &ai: a) ai *= b;
        return a;
    }

    template <class T, class U>
    std::vector<T> operator*(std::vector<T> a, const U &b) {
        return a *= b;
    }

    template <class T>
    std::vector<T> &operator+=(std::vector<T> &a, const std::vector<T> &b) {
        for (int i = 0; i < a.size(); ++i) a[i] += b[i];
        return a;
    }

    template <class T>
    std::vector<T> operator+(std::vector<T> a, const std::vector<T> &b) {
        return a += b;
    }

    template <class T>
    std::vector<T> &operator+=(std::vector<T> &a, const T &b) {
        for (auto &ai: a) ai += b;
        return a;
    }

    template <class T>
    std::vector<T> operator+(std::vector<T> a, const T &b) {
        return a += b;
    }

    template <class T>
    std::vector<T> &operator-=(std::vector<T> &a, const std::vector<T> &b) {
        for (int i = 0; i < a.size(); ++i) a[i] -= b[i];
        return a;
    }

    template <class T>
    std::vector<T> operator-(std::vector<T> a, const std::vector<T> &b) {
        return a -= b;
    }

    template <class T>
    std::vector<T> &operator-=(std::vector<T> &a, const T &b) {
        for (auto &ai: a) ai -= b;
        return a;
    }

    template <class T>
    std::vector<T> operator-(std::vector<T> a, const T &b) {
        return a -= b;
    }

    template <class T>
    std::vector<T> operator-(const T &a, std::vector<T> b) {
        for (auto &bi: b) bi = a - bi;
        return b;
    }

    template <class T>
    std::vector<T> operator/=(std::vector<T> &a, const std::vector<T> &b) {
        for (int i = 0; i < a.size(); ++i) {
            a[i] /= b[i];
        }
        return a;
    }

    template <class T>
    std::vector<T> operator/(std::vector<T> a, const std::vector<T> &b) {
        return a /= b;
    }

    template <class T, class U>
    std::vector<T> operator/=(std::vector<T> &a, const U &b) {
        for (auto &ai: a) ai /= b;
        return a;
    }

    template <class T, class U>
    std::vector<T> operator/(std::vector<T> a, const U &b) {
        return a /= b;
    }

    template <class T>
    std::vector<T> operator-(std::vector<T> a) {
        for (auto &ai: a) ai = -ai;
        return a;
    }

    double dot(const std::vector<double> &a, const std::vector<double> &b) {
        int n = a.size();
        double s = 0;
#pragma omp simd reduction(+:s)
        for (int i = 0; i < n; ++i) {
            s += a[i] * b[i];
        }
        return s;
    }

    template <class T>
    T dot(const std::vector<T> &a, const std::vector<T> &b) {
        T ret = a[0] * b[0];
        for (int i = 0; ++i < a.size();) ret += a[i] * b[i];
        return ret;
    }

    template <class T>
    T sum(const std::vector<T> &a) {
        return accumulate(++a.begin(), a.end(), *a.begin());
    }

    using std::exp;

    template <class T>
    std::vector<T> exp(const std::vector<T> &x) {
        std::vector<T> ret;
        for (const auto &xi: x) {
            ret.push_back(exp(xi));
        }
        return ret;
    }

    using std::sqrt;

    template <class T>
    std::vector<T> sqrt(std::vector<T> a) {
        for (auto &ai: a) {
            ai = sqrt(ai);
        }
        return a;
    }

    using std::log;

    template <class T>
    std::vector<T> log(std::vector<T> a) {
        for (auto &ai: a) {
            ai = log(ai);
        }
        return a;
    }

    using std::log1p;

    template <class T>
    std::vector<T> log1p(std::vector<T> a) {
        for (auto &ai: a) {
            ai = log1p(ai);
        }
        return a;
    }
}
