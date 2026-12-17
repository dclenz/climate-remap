#ifndef MFA_REMAP_CELL_INTEGRALS_HPP
#define MFA_REMAP_CELL_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <diy/thirdparty/fmt/format.h>
#include <mfa/mfa.hpp>

#include "remap_conservation.hpp"

namespace remap_cell_integrals
{

template <typename T>
struct CellPolygon
{
    // Counterclockwise vertices in normalized horizontal parameter space [0, 1]^2
    std::vector<std::array<T, 2>> vertices;
    std::array<T, 2> centroid = {0, 0};
    T u1Min = 0;
    T u1Max = 0;
    T u2Min = 0;
    T u2Max = 0;
    T paramArea = 0;
    T physArea = 0;
};

template <typename T>
struct CellIntegralGeometry
{
    T minHeight = 0;
    T maxHeight = 0;
    // Extruded layer bounds [bottom, top] whose midpoint matches sourceHeights_
    std::vector<ConservationLayer<T>> layers;
    // One entry per selected source column; empty vertices for halo columns
    std::vector<CellPolygon<T>> columns;
};

template <typename T>
struct HorizontalBasisEntry
{
    int j1;
    int j2;
    T avgWeight; // (1 / |P_e|) * \iint_{P_e} B_{j1}(u1) B_{j2}(u2) du1 du2
};

template <typename T>
struct QuadPoint2D
{
    T u1;
    T u2;
    T weight; // normalized so sum(weight) == 1 over the polygon
};

// 1D Gauss-Legendre nodes and weights on [-1, 1] for orders 1..6 (exact up to degree 11)
template <typename T>
inline std::vector<std::pair<T, T>> gaussLegendre1D(int order)
{
    switch (order)
    {
        case 1:
            return {{T(0), T(2)}};
        case 2:
            return {
                {T(-0.57735026918962573), T(1)},
                {T(+0.57735026918962573), T(1)},
            };
        case 3:
            return {
                {T(-0.77459666924148340), T(0.55555555555555547)},
                {T(0.0), T(0.88888888888888895)},
                {T(+0.77459666924148340), T(0.55555555555555547)},
            };
        case 4:
            return {
                {T(-0.86113631159405257), T(0.34785484513745346)},
                {T(-0.33998104358485626), T(0.65214515486254654)},
                {T(+0.33998104358485626), T(0.65214515486254654)},
                {T(+0.86113631159405257), T(0.34785484513745346)},
            };
        case 5:
            return {
                {T(-0.90617984593866396), T(0.23692688505618939)},
                {T(-0.53846931010568311), T(0.47862867049936625)},
                {T(0.0), T(0.56888888888888856)},
                {T(+0.53846931010568311), T(0.47862867049936625)},
                {T(+0.90617984593866396), T(0.23692688505618939)},
            };
        default:
            return {
                {T(-0.93246951420315205), T(0.17132449237917038)},
                {T(-0.66120938646626448), T(0.36076157304813872)},
                {T(-0.23861918608319690), T(0.46791393457269104)},
                {T(+0.23861918608319690), T(0.46791393457269104)},
                {T(+0.66120938646626448), T(0.36076157304813872)},
                {T(+0.93246951420315205), T(0.17132449237917038)},
            };
    }
}

// 6-point Dunavant symmetric Gauss quadrature on the reference triangle (exact for degree <= 4)
// Returns (lambda1, lambda2, weight) with lambda3 = 1 - lambda1 - lambda2 and sum(weight) = 1.
template <typename T>
inline std::array<std::array<T, 3>, 6> dunavantDeg4()
{
    constexpr T a1 = T(0.81684757298045851);
    constexpr T b1 = T(0.5) * (T(1) - a1);
    constexpr T w1 = T(0.10995174365532187);
    constexpr T a2 = T(0.10810301816807023);
    constexpr T b2 = T(0.5) * (T(1) - a2);
    constexpr T w2 = T(0.22338158967801146);
    return {{
        {a1, b1, w1},
        {b1, a1, w1},
        {b1, b1, w1},
        {a2, b2, w2},
        {b2, a2, w2},
        {b2, b2, w2},
    }};
}

// Exact 2D horizontal B-spline basis integrals over a CCW polygon P_e via Green's theorem:
//   (1/|P_e|) \iint_{P_e} B_{j1,p1}(u1) B_{j2,p2}(u2) du1 du2
//   = (1/|P_e|) \oint_{\partial P_e} F_{j1}(u1) B_{j2,p2}(u2) du2,
// where F_{j1}(u1) = \int_{u1Min}^{u1} B_{j1,p1}(t) dt is computed via MFA's IntBasisFun.
template <typename T>
std::vector<HorizontalBasisEntry<T>> integratePolygonGreen(
    const mfa::MFA_Data<T>& model,
    const CellPolygon<T>& poly,
    mfa::BasisFunInfo<T>& scratch)
{
    const int p0 = model.p(0);
    const int p1 = model.p(1);
    const int n0 = model.tmesh.tensor_prods[0].nctrl_pts(0);
    const int n1 = model.tmesh.tensor_prods[0].nctrl_pts(1);
    const auto& knots0 = model.tmesh.all_knots[0];
    const auto& knots1 = model.tmesh.all_knots[1];

    if (poly.vertices.size() < 3 || poly.paramArea <= T(0))
        return {};

    const T u1Min = std::clamp(poly.u1Min, T(0), T(1));
    const T u1Max = std::clamp(poly.u1Max, T(0), T(1));
    const int spanMin0 = model.tmesh.FindSpan(0, u1Min);
    const int spanMax0 = model.tmesh.FindSpan(0, u1Max);
    const int j1Begin = std::max(0, spanMin0 - p0);
    const int j1End = std::min(n0 - 1, spanMax0);

    // Degree of F_{j1}(u1(t)) * B_{j2}(u2(t)) on a knot-free edge sub-segment is p0 + p1 + 1.
    const int glOrder = std::min(6, (p0 + p1 + 1) / 2 + 1);
    const auto glRule = gaussLegendre1D<T>(glOrder);

    std::vector<T> basis1(p1 + 1);
    std::unordered_map<int, T> accum;
    accum.reserve(static_cast<size_t>((j1End - j1Begin + 1) * (p1 + 3)));

    std::vector<T> splits;
    splits.reserve(16);

    const size_t nv = poly.vertices.size();
    for (size_t m = 0; m < nv; ++m)
    {
        const auto& va = poly.vertices[m];
        const auto& vb = poly.vertices[(m + 1) % nv];
        const T du1 = vb[0] - va[0];
        const T du2 = vb[1] - va[1];
        if (std::abs(du2) <= T(1e-15))
            continue;

        // Collect 1D knot crossings along edge [va -> vb] in parameter t in [0, 1]
        splits.clear();
        splits.push_back(T(0));
        splits.push_back(T(1));
        if (std::abs(du1) > T(1e-15))
        {
            const T lo = std::min(va[0], vb[0]);
            const T hi = std::max(va[0], vb[0]);
            for (T knot : knots0)
            {
                if (knot > lo + T(1e-14) && knot < hi - T(1e-14))
                    splits.push_back((knot - va[0]) / du1);
            }
        }
        {
            const T lo = std::min(va[1], vb[1]);
            const T hi = std::max(va[1], vb[1]);
            for (T knot : knots1)
            {
                if (knot > lo + T(1e-14) && knot < hi - T(1e-14))
                    splits.push_back((knot - va[1]) / du2);
            }
        }
        std::sort(splits.begin(), splits.end());

        // Integrate each knot-free 1D sub-segment [ta, tb]
        for (size_t s = 0; s + 1 < splits.size(); ++s)
        {
            const T ta = splits[s];
            const T tb = splits[s + 1];
            const T dt = tb - ta;
            if (dt <= T(1e-14))
                continue;
            const T du2Seg = du2 * dt;
            for (const auto& [xi, w] : glRule)
            {
                const T t = T(0.5) * (ta + tb) + T(0.5) * dt * xi;
                const T u1 = std::clamp(va[0] + t * du1, u1Min, T(1));
                const T u2 = std::clamp(va[1] + t * du2, T(0), T(1));
                if (u1 <= u1Min)
                    continue;
                const T wEff = T(0.5) * w * du2Seg;

                const int spanU1 = model.tmesh.FindSpan(0, u1);
                const int spanU2 = model.tmesh.FindSpan(1, u2);
                const int j2Start = spanU2 - p1;
                model.FastBasisFuns(1, u2, spanU2, basis1, scratch);

                for (int j1 = j1Begin; j1 <= j1End; ++j1)
                {
                    // Skip if B_{j1} starts strictly to the right of u1
                    if (knots0[j1] >= u1)
                        continue;
                    const T F = model.IntBasisFun(0, j1, u1Min, u1, spanMin0, spanU1, scratch);
                    if (F == T(0))
                        continue;
                    const T wF = wEff * F;
                    for (int b = 0; b <= p1; ++b)
                    {
                        const int j2 = j2Start + b;
                        if (j2 < 0 || j2 >= n1)
                            continue;
                        const T contrib = wF * basis1[b];
                        if (contrib != T(0))
                            accum[j1 * n1 + j2] += contrib;
                    }
                }
            }
        }
    }

    std::vector<HorizontalBasisEntry<T>> result;
    result.reserve(accum.size());
    const T invArea = T(1) / poly.paramArea;
    for (const auto& [key, val] : accum)
    {
        const T avg = val * invArea;
        if (std::abs(avg) > T(1e-16))
            result.push_back({key / n1, key % n1, avg});
    }
    return result;
}

// Build unclipped triangle-fan 2D quadrature rules from the polygon centroid:
//   - dunavantPts: 6-point degree-4 Dunavant rule per triangle (sum(w) == 1)
//   - tri1Pts:     1-point centroid rule per triangle (sum(w) == 1, collaborator's 6-triangle rule)
template <typename T>
inline void buildTriangleFanQuadrature(
    const CellPolygon<T>& poly,
    std::vector<QuadPoint2D<T>>& dunavantPts,
    std::vector<QuadPoint2D<T>>& tri1Pts)
{
    dunavantPts.clear();
    tri1Pts.clear();
    const size_t nv = poly.vertices.size();
    if (nv < 3 || poly.paramArea <= T(0))
        return;

    const auto rule = dunavantDeg4<T>();
    dunavantPts.reserve(nv * 6);
    tri1Pts.reserve(nv);

    const auto& c = poly.centroid;
    T totalArea = 0;
    for (size_t m = 0; m < nv; ++m)
    {
        const auto& va = poly.vertices[m];
        const auto& vb = poly.vertices[(m + 1) % nv];
        const T triArea = T(0.5) * std::abs(
            (va[0] - c[0]) * (vb[1] - c[1]) - (va[1] - c[1]) * (vb[0] - c[0]));
        if (triArea <= T(0))
            continue;
        totalArea += triArea;
        tri1Pts.push_back({
            std::clamp((c[0] + va[0] + vb[0]) / T(3), T(0), T(1)),
            std::clamp((c[1] + va[1] + vb[1]) / T(3), T(0), T(1)),
            triArea,
        });
        for (const auto& q : rule)
        {
            const T l1 = q[0];
            const T l2 = q[1];
            const T l3 = T(1) - l1 - l2;
            dunavantPts.push_back({
                std::clamp(l1 * c[0] + l2 * va[0] + l3 * vb[0], T(0), T(1)),
                std::clamp(l1 * c[1] + l2 * va[1] + l3 * vb[1], T(0), T(1)),
                triArea * q[2],
            });
        }
    }
    if (totalArea > T(0))
    {
        const T inv = T(1) / totalArea;
        for (auto& pt : dunavantPts)
            pt.weight *= inv;
        for (auto& pt : tri1Pts)
            pt.weight *= inv;
    }
}

template <typename T>
struct CellMetricBucket
{
    size_t count = 0;
    T totalVolume = 0;
    T origMin = std::numeric_limits<T>::max();
    T origMax = std::numeric_limits<T>::lowest();

    // Pointwise error e_pt = f_hat(x_c) - y
    T ptSum = 0;
    T ptSqSum = 0;
    T ptVolSqSum = 0;
    T ptMaxAbs = 0;
    std::vector<T> ptAbs;

    // Exact Green cell-average error e_avg = f_bar_green - y
    T avgSum = 0;
    T avgSqSum = 0;
    T avgVolSqSum = 0;
    T avgMaxAbs = 0;
    std::vector<T> avgAbs;

    // Finite-volume midpoint-average shift delta = f_bar_green - f_hat(x_c)
    T fvShiftSqSum = 0;
    T fvShiftVolSqSum = 0;
    T fvShiftMaxAbs = 0;
    std::vector<T> fvShiftAbs;

    // Intra-cell standard deviation sigma = sqrt(Var_{Omega}(f_hat))
    T intraStdSqSum = 0;
    T intraStdVolSqSum = 0;
    T intraStdMax = 0;
    std::vector<T> intraStd;

    // Quadrature cross-checks vs exact Green cell average
    T diffDunavantSqSum = 0;
    T diffDunavantMax = 0;
    T diffTri1SqSum = 0;
    T diffTri1Max = 0;

    void add(T orig, T ptVal, T greenMean, T dunavantMean, T tri1Mean, T intraSigma, T volume)
    {
        count++;
        totalVolume += volume;
        origMin = std::min(origMin, orig);
        origMax = std::max(origMax, orig);

        const T ePt = ptVal - orig;
        const T aPt = std::abs(ePt);
        ptSum += ePt;
        ptSqSum += ePt * ePt;
        ptVolSqSum += volume * ePt * ePt;
        ptMaxAbs = std::max(ptMaxAbs, aPt);
        ptAbs.push_back(aPt);

        const T eAvg = greenMean - orig;
        const T aAvg = std::abs(eAvg);
        avgSum += eAvg;
        avgSqSum += eAvg * eAvg;
        avgVolSqSum += volume * eAvg * eAvg;
        avgMaxAbs = std::max(avgMaxAbs, aAvg);
        avgAbs.push_back(aAvg);

        const T fvShift = greenMean - ptVal;
        const T aShift = std::abs(fvShift);
        fvShiftSqSum += fvShift * fvShift;
        fvShiftVolSqSum += volume * fvShift * fvShift;
        fvShiftMaxAbs = std::max(fvShiftMaxAbs, aShift);
        fvShiftAbs.push_back(aShift);

        intraStdSqSum += intraSigma * intraSigma;
        intraStdVolSqSum += volume * intraSigma * intraSigma;
        intraStdMax = std::max(intraStdMax, intraSigma);
        intraStd.push_back(intraSigma);

        const T dDun = std::abs(dunavantMean - greenMean);
        diffDunavantSqSum += dDun * dDun;
        diffDunavantMax = std::max(diffDunavantMax, dDun);

        const T dTri = std::abs(tri1Mean - greenMean);
        diffTri1SqSum += dTri * dTri;
        diffTri1Max = std::max(diffTri1Max, dTri);
    }
};

template <typename T>
inline T quantileValue(std::vector<T> values, double q)
{
    if (values.empty())
        return T(0);
    std::sort(values.begin(), values.end());
    const double idx = q * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(values.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return static_cast<T>((1.0 - frac) * values[lo] + frac * values[hi]);
}

template <typename T>
void evaluateAndWriteMetrics(
    const mfa::MFA<T>& forwardMFA,
    const mfa::PointSet<T>& sourceInput,
    const mfa::PointSet<T>& sourceReconstruction,
    const CellIntegralGeometry<T>& geometry,
    const std::vector<std::vector<int>>& cellIds,
    const std::vector<char>& isCore,
    const std::vector<char>& isHeldOut,
    const std::vector<std::string>& varNames,
    int geomDim,
    int maxLevel,
    const std::string& filename)
{
    if (forwardMFA.nvars() != 1 || forwardMFA.var(0).ntensors() != 1 || forwardMFA.dom_dim != 3)
        throw std::runtime_error("Cell-average metrics require one 3D science tensor.");

    const double startTime = MPI_Wtime();
    const auto& model = forwardMFA.var(0);
    const auto& tensor = model.tmesh.tensor_prods[0];
    const auto& nctrl = tensor.nctrl_pts;
    const auto& ctrl = tensor.ctrl_pts;
    const int nvars = model.dim();
    const int p0 = model.p(0);
    const int p1 = model.p(1);
    const int p2 = model.p(2);
    const auto& knots2 = model.tmesh.all_knots[2];
    const T depthRange = geometry.maxHeight - geometry.minHeight;
    if (depthRange <= T(0))
        throw std::runtime_error("Invalid depth range for cell-average metrics.");

    const VectorXi integratedOrder = model.p + VectorXi::Constant(3, 2);
    mfa::BasisFunInfo<T> scratch(integratedOrder);
    std::vector<T> bx(p0 + 1), by(p1 + 1), bz(p2 + 1);

    // 3-point 1D Gauss-Legendre rule for vertical quadrature (exact for f^2 of degree 2*p2 = 4)
    const auto glZ = gaussLegendre1D<T>(3);

    const bool hasHoldout = std::any_of(isHeldOut.begin(), isHeldOut.end(), [](char f) { return f != 0; });

    // Index 0..maxLevel-1 are per-level buckets; index maxLevel is "overall"
    std::vector<std::vector<CellMetricBucket<T>>> coreBuckets(
        nvars, std::vector<CellMetricBucket<T>>(maxLevel + 1));
    std::vector<std::vector<CellMetricBucket<T>>> trainBuckets;
    std::vector<std::vector<CellMetricBucket<T>>> holdoutBuckets;
    if (hasHoldout)
    {
        trainBuckets.assign(nvars, std::vector<CellMetricBucket<T>>(maxLevel + 1));
        holdoutBuckets.assign(nvars, std::vector<CellMetricBucket<T>>(maxLevel + 1));
    }

    T maxPartitionErr = 0;
    size_t coreColumnsProcessed = 0;

    std::vector<QuadPoint2D<T>> dunPts, tri1Pts;
    std::vector<T> zSplits;
    zSplits.reserve(8);

    // Helper: pre-contract horizontal quadrature point basis values with ctrl_pts -> (nPts, nctrl_z, nvars)
    auto precontractHorizontalPts = [&](const std::vector<QuadPoint2D<T>>& pts,
                                        std::vector<T>& out)
    {
        const size_t nq = pts.size();
        out.assign(nq * static_cast<size_t>(nctrl(2)) * static_cast<size_t>(nvars), T(0));
        for (size_t q = 0; q < nq; ++q)
        {
            const int sx = model.tmesh.FindSpan(0, pts[q].u1);
            const int sy = model.tmesh.FindSpan(1, pts[q].u2);
            const int x0 = sx - p0;
            const int y0 = sy - p1;
            model.FastBasisFuns(0, pts[q].u1, sx, bx, scratch);
            model.FastBasisFuns(1, pts[q].u2, sy, by, scratch);
            for (int j3 = 0; j3 < nctrl(2); ++j3)
            {
                T* dst = &out[(q * static_cast<size_t>(nctrl(2)) + static_cast<size_t>(j3)) * static_cast<size_t>(nvars)];
                const int zOffset = j3 * nctrl(1);
                for (int iy = 0; iy <= p1; ++iy)
                {
                    const T wy = by[iy];
                    const int yzOffset = (zOffset + y0 + iy) * nctrl(0);
                    for (int ix = 0; ix <= p0; ++ix)
                    {
                        const T wxy = wy * bx[ix];
                        const int ctrlIdx = yzOffset + x0 + ix;
                        for (int v = 0; v < nvars; ++v)
                            dst[v] += wxy * ctrl(ctrlIdx, v);
                    }
                }
            }
        }
    };

    MatrixX<T> colGreenCtrl(nctrl(2), nvars);
    std::vector<T> dunCtrl, tri1Ctrl;
    VectorX<T> greenVal(nvars), dunMean(nvars), dunSqMean(nvars), tri1Mean(nvars);
    VectorX<T> ptEval(nvars);

    for (size_t col = 0; col < geometry.columns.size(); ++col)
    {
        if (!isCore[col])
            continue;
        const auto& poly = geometry.columns[col];
        if (poly.vertices.size() < 3 || poly.paramArea <= T(0))
            continue;

        // 1. Exact Green's-theorem 2D horizontal basis integrals (once per column)
        const auto greenBasis = integratePolygonGreen(model, poly, scratch);
        T pouSum = 0;
        colGreenCtrl.setZero();
        for (const auto& entry : greenBasis)
        {
            pouSum += entry.avgWeight;
            const int xyIdx = entry.j2 * nctrl(0) + entry.j1;
            for (int j3 = 0; j3 < nctrl(2); ++j3)
            {
                const int ctrlIdx = j3 * nctrl(1) * nctrl(0) + xyIdx;
                for (int v = 0; v < nvars; ++v)
                    colGreenCtrl(j3, v) += entry.avgWeight * ctrl(ctrlIdx, v);
            }
        }
        maxPartitionErr = std::max(maxPartitionErr, std::abs(pouSum - T(1)));
        coreColumnsProcessed++;

        // 2. Triangle-fan 6-pt Dunavant and 1-pt-per-triangle quadrature (pre-contracted once per column)
        buildTriangleFanQuadrature(poly, dunPts, tri1Pts);
        precontractHorizontalPts(dunPts, dunCtrl);
        precontractHorizontalPts(tri1Pts, tri1Ctrl);

        const bool held = hasHoldout && isHeldOut[col] != 0;

        // 3. Evaluate every active vertical layer k in this column
        for (size_t level = 0; level < cellIds[col].size(); ++level)
        {
            const int cell = cellIds[col][level];
            const auto& layer = geometry.layers[cell];
            const T bottom = std::max(layer.bottom, geometry.minHeight);
            const T top = std::min(layer.top, geometry.maxHeight);
            const T wetThickness = top - bottom;
            if (wetThickness <= T(0))
                continue;

            const T a = std::clamp((bottom - geometry.minHeight) / depthRange, T(0), T(1));
            const T b = std::clamp((top - geometry.minHeight) / depthRange, T(0), T(1));
            const T du3 = b - a;
            if (du3 <= T(1e-15))
                continue;
            const T cellVolume = poly.physArea * wetThickness;

            // 3a. Exact Green's-theorem 3D cell average using analytical vertical IntBasisFun
            const int spanA = model.tmesh.FindSpan(2, a);
            const int spanB = model.tmesh.FindSpan(2, b);
            greenVal.setZero();
            for (int j3 = std::max(0, spanA - p2); j3 <= std::min(nctrl(2) - 1, spanB); ++j3)
            {
                const T iz = model.IntBasisFun(2, j3, a, b, spanA, spanB, scratch) / du3;
                if (iz != T(0))
                    greenVal += iz * colGreenCtrl.row(j3).transpose();
            }

            // 3b. Knot-split 3-pt Gauss-Legendre in z x 6-pt Dunavant in (x, y) for cross-check & intra-cell variance
            zSplits.clear();
            zSplits.push_back(a);
            for (T knot : knots2)
            {
                if (knot > a + T(1e-14) && knot < b - T(1e-14))
                    zSplits.push_back(knot);
            }
            zSplits.push_back(b);

            dunMean.setZero();
            dunSqMean.setZero();
            const size_t nDun = dunPts.size();
            for (size_t zs = 0; zs + 1 < zSplits.size(); ++zs)
            {
                const T za = zSplits[zs];
                const T zb = zSplits[zs + 1];
                const T dz = zb - za;
                if (dz <= T(1e-15))
                    continue;
                for (const auto& [xi, wz] : glZ)
                {
                    const T uz = std::clamp(T(0.5) * (za + zb) + T(0.5) * dz * xi, T(0), T(1));
                    const T wzNorm = (T(0.5) * wz * dz) / du3;
                    const int sz = model.tmesh.FindSpan(2, uz);
                    const int z0 = sz - p2;
                    model.FastBasisFuns(2, uz, sz, bz, scratch);

                    for (size_t q = 0; q < nDun; ++q)
                    {
                        const T w3d = wzNorm * dunPts[q].weight;
                        ptEval.setZero();
                        const size_t qBase = q * static_cast<size_t>(nctrl(2));
                        for (int iz = 0; iz <= p2; ++iz)
                        {
                            const T* src = &dunCtrl[(qBase + static_cast<size_t>(z0 + iz)) * static_cast<size_t>(nvars)];
                            const T bzv = bz[iz];
                            for (int v = 0; v < nvars; ++v)
                                ptEval(v) += bzv * src[v];
                        }
                        for (int v = 0; v < nvars; ++v)
                        {
                            dunMean(v) += w3d * ptEval(v);
                            dunSqMean(v) += w3d * ptEval(v) * ptEval(v);
                        }
                    }
                }
            }

            // 3c. Collaborator's 1-point-per-triangle rule (6 sub-triangle centroids x vertical midpoint)
            const T uMid = std::clamp(T(0.5) * (a + b), T(0), T(1));
            const int szMid = model.tmesh.FindSpan(2, uMid);
            const int z0Mid = szMid - p2;
            model.FastBasisFuns(2, uMid, szMid, bz, scratch);
            tri1Mean.setZero();
            const size_t nTri1 = tri1Pts.size();
            for (size_t q = 0; q < nTri1; ++q)
            {
                const T w2d = tri1Pts[q].weight;
                const size_t qBase = q * static_cast<size_t>(nctrl(2));
                for (int iz = 0; iz <= p2; ++iz)
                {
                    const T* src = &tri1Ctrl[(qBase + static_cast<size_t>(z0Mid + iz)) * static_cast<size_t>(nvars)];
                    const T w = w2d * bz[iz];
                    for (int v = 0; v < nvars; ++v)
                        tri1Mean(v) += w * src[v];
                }
            }

            // 4. Record metrics into overall and per-level buckets
            for (int v = 0; v < nvars; ++v)
            {
                const T orig = sourceInput.domain(cell, geomDim + v);
                const T ptRec = sourceReconstruction.domain(cell, geomDim + v);
                const T varIntra = std::max(T(0), dunSqMean(v) - dunMean(v) * dunMean(v));
                const T sigmaIntra = std::sqrt(varIntra);

                coreBuckets[v][level].add(orig, ptRec, greenVal(v), dunMean(v), tri1Mean(v), sigmaIntra, cellVolume);
                coreBuckets[v][maxLevel].add(orig, ptRec, greenVal(v), dunMean(v), tri1Mean(v), sigmaIntra, cellVolume);
                if (hasHoldout)
                {
                    auto& splitBuckets = held ? holdoutBuckets : trainBuckets;
                    splitBuckets[v][level].add(orig, ptRec, greenVal(v), dunMean(v), tri1Mean(v), sigmaIntra, cellVolume);
                    splitBuckets[v][maxLevel].add(orig, ptRec, greenVal(v), dunMean(v), tri1Mean(v), sigmaIntra, cellVolume);
                }
            }
        }
    }

    const double elapsed = MPI_Wtime() - startTime;
    fmt::print(stderr,
               "Cell-average integration ({} core cols, Green + 6-pt Dunavant + 1-pt/tri): {:.3f} s "
               "(max partition-of-unity err={:.3e})\n",
               coreColumnsProcessed, elapsed, maxPartitionErr);

    // Write CSV
    std::ofstream out(filename);
    if (!out)
        throw std::runtime_error(fmt::format("Failed to open '{}' for writing.", filename));
    out << std::setprecision(17);
    out << "variable,scope,level,count,total_volume,"
        << "pt_rmse,pt_vol_rmse,pt_nrmse,pt_p99,pt_max,pt_bias,"
        << "avg_rmse,avg_vol_rmse,avg_nrmse,avg_p99,avg_max,avg_bias,"
        << "fv_shift_rms,fv_shift_vol_rms,fv_shift_p99,fv_shift_max,"
        << "intracell_std_rms,intracell_std_vol_rms,intracell_std_p99,intracell_std_max,"
        << "quad_diff_dunavant_rms,quad_diff_dunavant_max,"
        << "quad_diff_tri1_rms,quad_diff_tri1_max\n";

    auto writeRow = [&](const std::string& varName, const std::string& scope,
                        const std::string& levelLabel, const CellMetricBucket<T>& b)
    {
        if (b.count == 0)
            return;
        const T n = static_cast<T>(b.count);
        const T range = b.origMax - b.origMin;
        const T ptRmse = std::sqrt(b.ptSqSum / n);
        const T ptVolRmse = b.totalVolume > 0 ? std::sqrt(b.ptVolSqSum / b.totalVolume) : T(0);
        const T ptNrmse = range > 0 ? ptRmse / range : T(0);
        const T avgRmse = std::sqrt(b.avgSqSum / n);
        const T avgVolRmse = b.totalVolume > 0 ? std::sqrt(b.avgVolSqSum / b.totalVolume) : T(0);
        const T avgNrmse = range > 0 ? avgRmse / range : T(0);
        const T fvRms = std::sqrt(b.fvShiftSqSum / n);
        const T fvVolRms = b.totalVolume > 0 ? std::sqrt(b.fvShiftVolSqSum / b.totalVolume) : T(0);
        const T stdRms = std::sqrt(b.intraStdSqSum / n);
        const T stdVolRms = b.totalVolume > 0 ? std::sqrt(b.intraStdVolSqSum / b.totalVolume) : T(0);
        const T dDunRms = std::sqrt(b.diffDunavantSqSum / n);
        const T dTriRms = std::sqrt(b.diffTri1SqSum / n);

        out << varName << ',' << scope << ',' << levelLabel << ',' << b.count << ',' << b.totalVolume << ','
            << ptRmse << ',' << ptVolRmse << ',' << ptNrmse << ','
            << quantileValue(b.ptAbs, 0.99) << ',' << b.ptMaxAbs << ',' << (b.ptSum / n) << ','
            << avgRmse << ',' << avgVolRmse << ',' << avgNrmse << ','
            << quantileValue(b.avgAbs, 0.99) << ',' << b.avgMaxAbs << ',' << (b.avgSum / n) << ','
            << fvRms << ',' << fvVolRms << ','
            << quantileValue(b.fvShiftAbs, 0.99) << ',' << b.fvShiftMaxAbs << ','
            << stdRms << ',' << stdVolRms << ','
            << quantileValue(b.intraStd, 0.99) << ',' << b.intraStdMax << ','
            << dDunRms << ',' << b.diffDunavantMax << ','
            << dTriRms << ',' << b.diffTri1Max << '\n';
    };

    for (int v = 0; v < nvars; ++v)
    {
        writeRow(varNames[v], "core", "overall", coreBuckets[v][maxLevel]);
        if (hasHoldout)
        {
            writeRow(varNames[v], "train_core", "overall", trainBuckets[v][maxLevel]);
            writeRow(varNames[v], "holdout_core", "overall", holdoutBuckets[v][maxLevel]);
        }
        for (int level = 0; level < maxLevel; ++level)
        {
            const std::string lbl = std::to_string(level);
            writeRow(varNames[v], "core", lbl, coreBuckets[v][level]);
            if (hasHoldout)
            {
                writeRow(varNames[v], "train_core", lbl, trainBuckets[v][level]);
                writeRow(varNames[v], "holdout_core", lbl, holdoutBuckets[v][level]);
            }
        }
        const auto& ov = coreBuckets[v][maxLevel];
        const T n = static_cast<T>(ov.count);
        fmt::print(stderr,
                   "Cell-avg '{}' (core n={}): pt_RMSE={:.6g} (vol={:.6g}) vs avg_RMSE={:.6g} (vol={:.6g}) | "
                   "fv_shift_RMS={:.6g} intra_std_RMS={:.6g} | Green-vs-Dunavant max={:.3e}, Green-vs-Tri1 max={:.3e}\n",
                   varNames[v], ov.count,
                   std::sqrt(ov.ptSqSum / n), std::sqrt(ov.ptVolSqSum / ov.totalVolume),
                   std::sqrt(ov.avgSqSum / n), std::sqrt(ov.avgVolSqSum / ov.totalVolume),
                   std::sqrt(ov.fvShiftSqSum / n), std::sqrt(ov.intraStdSqSum / n),
                   ov.diffDunavantMax, ov.diffTri1Max);
    }
    fmt::print(stderr, "Wrote cell-average metrics to '{}'.\n", filename);
}

} // namespace remap_cell_integrals

#endif
