#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

struct Point {
    double x, y;
};

inline bool inside(double x, double y) {
    return std::abs(x) + std::abs(y) < 2.0 && y < 1.0;
}

inline double fraction(double x, double y, double hx, double hy) {
    const std::array<std::array<double, 3>, 5> planes{{
        {{1, 1, 2 - x - y}}, {{1, -1, 2 - x + y}},
        {{-1, 1, 2 + x - y}}, {{-1, -1, 2 + x + y}}, {{0, 1, 1 - y}}
    }};
    bool full = true;
    for (const auto& p : planes) {
        const double radius = (std::abs(p[0]) * hx + std::abs(p[1]) * hy) / 2;
        if (p[2] <= -radius) return 0;
        if (p[2] < radius) full = false;
    }
    if (full) return 1;
    std::vector<Point> polygon{{-hx/2, -hy/2}, {hx/2, -hy/2},
                               {hx/2, hy/2}, {-hx/2, hy/2}};
    for (const auto& p : planes) {
        std::vector<Point> clipped;
        if (polygon.empty()) return 0;
        Point a = polygon.back();
        double da = p[0] * a.x + p[1] * a.y - p[2];
        for (Point b : polygon) {
            const double db = p[0] * b.x + p[1] * b.y - p[2];
            if ((da <= 0) != (db <= 0)) {
                const double t = da / (da - db);
                clipped.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
            }
            if (db <= 0) clipped.push_back(b);
            a = b;
            da = db;
        }
        polygon.swap(clipped);
    }
    double twice_area = 0;
    for (std::size_t k = 0; k < polygon.size(); ++k) {
        const Point a = polygon[k], b = polygon[(k + 1) % polygon.size()];
        twice_area += a.x * b.y - b.x * a.y;
    }
    return std::max(0.0, std::min(1.0, std::abs(twice_area) / (2 * hx * hy)));
}

struct Block {
    int first, count;
};

inline int cut(int intervals, int parts, int coordinate) {
    return coordinate * (intervals / parts) + std::min(coordinate, intervals % parts);
}

inline Block owned_block(int intervals, int parts, int coordinate) {
    const int first = std::max(1, cut(intervals, parts, coordinate));
    const int end = cut(intervals, parts, coordinate + 1);
    return {first, end - first};
}

inline std::array<int, 2> process_grid(int m, int n, int processes) {
    std::array<int, 2> best{{0, 0}};
    double best_score = 1e300;
    for (int px = 1; px <= processes; ++px) {
        if (processes % px != 0) continue;
        const int py = processes / px;
        if (m / px < 2 || n / py < 2) continue;
        const int xmin = m / px + 1, xmax = xmin + (m % px != 0);
        const int ymin = n / py + 1, ymax = ymin + (n % py != 0);
        if (2 * xmin < ymax || 2 * ymin < xmax) continue;
        const double score = std::abs(std::log((double(m) / px + 1) / (double(n) / py + 1)));
        if (score < best_score) {
            best = {{px, py}};
            best_score = score;
        }
    }
    if (best[0] == 0) throw std::runtime_error("No rectangular decomposition satisfies the domain constraints");
    return best;
}
