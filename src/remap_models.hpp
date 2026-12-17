//--------------------------------------------------------------
// Forward and reverse MFA model operations for climate remapping
//--------------------------------------------------------------
#ifndef MFA_REMAP_REMAP_MODELS_HPP
#define MFA_REMAP_REMAP_MODELS_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <mfa/mfa.hpp>

#include "remap_domain.hpp"

// Creates a knot vector that follows the distribution of vertical levels in the ocean mesh.
// The knots are roughly distributed across the depth levels, so the distribution of knots is
// consistent with the distribution of levels, even when the number of knots is not equal to
// the number of levels.
// Does not handle repeated end knots.
template <typename T>
std::vector<T> interpolateInteriorKnots(const std::vector<T>& levelParams,
                                        int numInteriorKnots)
{
    std::vector<T> knots(numInteriorKnots);
    for (int i = 0; i < numInteriorKnots; i++)
    {
        T position = static_cast<T>(i + 1) * (levelParams.size() - 1) /
                     static_cast<T>(numInteriorKnots + 1);
        size_t lower = static_cast<size_t>(std::floor(position));
        size_t upper = std::min(lower + 1, levelParams.size() - 1);
        T fraction = position - lower;
        knots[i] = levelParams[lower] + fraction * (levelParams[upper] - levelParams[lower]);
    }
    return knots;
}

template <typename T>
struct VerticalKnotConfig
{
    bool uniform = false;
    bool fieldAdaptive = false;
    T gamma = static_cast<T>(0.65);
    T floor = static_cast<T>(0.10);
    T maxPerGap = static_cast<T>(0.95);
};

// Distributes numInteriorKnots along monotonically increasing levelParams using nonnegative
// per-gap weights (size = levelParams.size() - 1), enforcing a water-filling cap of at most
// maxPerGap knots per discrete level gap so no vertical knot span is left devoid of samples.
template <typename T>
std::vector<T> interpolateWeightedInteriorKnots(const std::vector<T>& levelParams,
                                                const std::vector<T>& rawGapWeights,
                                                int numInteriorKnots,
                                                T maxPerGap)
{
    const size_t nGaps = levelParams.size() - 1;
    const T targetSum = static_cast<T>(numInteriorKnots + 1);
    std::vector<T> w(nGaps, static_cast<T>(1));
    for (size_t m = 0; m < nGaps; ++m)
        w[m] = std::max(rawGapWeights[m], static_cast<T>(1e-12));

    // Water-filling cap: scale free weights to hit targetSum while clamping any weight > maxPerGap.
    if (maxPerGap > static_cast<T>(0) && maxPerGap * static_cast<T>(nGaps) > targetSum)
    {
        std::vector<char> fixed(nGaps, 0);
        T remaining = targetSum;
        for (size_t iter = 0; iter < nGaps; ++iter)
        {
            T freeSum = 0;
            size_t freeCount = 0;
            for (size_t m = 0; m < nGaps; ++m)
            {
                if (!fixed[m])
                {
                    freeSum += w[m];
                    ++freeCount;
                }
            }
            if (freeCount == 0)
                break;
            if (freeSum <= static_cast<T>(0))
            {
                for (size_t m = 0; m < nGaps; ++m)
                    if (!fixed[m])
                        w[m] = remaining / static_cast<T>(freeCount);
                break;
            }
            const T scale = remaining / freeSum;
            bool anyOver = false;
            size_t fixedCount = 0;
            for (size_t m = 0; m < nGaps; ++m)
            {
                if (!fixed[m])
                {
                    w[m] *= scale;
                    if (w[m] > maxPerGap)
                    {
                        w[m] = maxPerGap;
                        fixed[m] = 1;
                        anyOver = true;
                    }
                }
                if (fixed[m])
                    ++fixedCount;
            }
            if (!anyOver)
                break;
            remaining = targetSum - static_cast<T>(fixedCount) * maxPerGap;
        }
    }
    else
    {
        T sumW = 0;
        for (T v : w)
            sumW += v;
        for (T& v : w)
            v = (sumW > static_cast<T>(0)) ? (v * targetSum / sumW) : (targetSum / static_cast<T>(nGaps));
    }

    std::vector<T> cdf(nGaps + 1, static_cast<T>(0));
    for (size_t m = 0; m < nGaps; ++m)
        cdf[m + 1] = cdf[m] + w[m];

    std::vector<T> knots(numInteriorKnots);
    size_t gap = 0;
    for (int i = 0; i < numInteriorKnots; ++i)
    {
        const T target = static_cast<T>(i + 1);
        while (gap + 1 < nGaps && cdf[gap + 1] < target)
            ++gap;
        const T denom = std::max(cdf[gap + 1] - cdf[gap], static_cast<T>(1e-15));
        const T frac = std::clamp((target - cdf[gap]) / denom, static_cast<T>(0), static_cast<T>(1));
        knots[i] = levelParams[gap] + frac * (levelParams[gap + 1] - levelParams[gap]);
    }
    return knots;
}

template <typename T>
class RemapModels
{
  public:
    // Sets the final set of knot vectors for the forward MFA. Computes the nonuniform vertical knot
    // vector, adds pinned knots, and then updates the forward MFA.
    void applyForwardVerticalKnots(mfa::MFA<T>& forwardMFA,
                                   const RemapDomain<T>& domain,
                                   int domDim,
                                   const VerticalKnotConfig<T>& vcfg) const
    {
        const auto& sourceLevelMeanHeights = domain.sourceLevelMeanHeights();
        const T minHeight = domain.minHeight();
        const T maxHeight = domain.maxHeight();
        if (sourceLevelMeanHeights.size() < 2)
        {
            fmt::print(stderr, "ERROR: Need at least two MPAS vertical levels to set adaptive knots.\n");
            exit(1);
        }

        const int verticalDim = 2;
        const int degree = forwardMFA.var(0).p(verticalDim);
        const int nctrl = forwardMFA.var(0).tmesh.tensor_prods[0].nctrl_pts(verticalDim);
        const int numInteriorKnots = nctrl - degree - 1;
        if (numInteriorKnots < 0)
        {
            fmt::print(stderr, "ERROR: Invalid vertical model: nctrl={} degree={}.\n", nctrl, degree);
            exit(1);
        }

        // Prepare (param, origLevelIdx) pairs sorted ascending from deepest (0) to surface (1)
        const size_t nLevels = sourceLevelMeanHeights.size();
        std::vector<std::pair<T, size_t>> sortedLevels;
        sortedLevels.reserve(nLevels);
        for (size_t lv = 0; lv < nLevels; ++lv)
        {
            T param = (sourceLevelMeanHeights[lv] - minHeight) / (maxHeight - minHeight);
            param = std::max(static_cast<T>(0), std::min(static_cast<T>(1), param));
            sortedLevels.emplace_back(param, lv);
        }
        std::sort(sortedLevels.begin(), sortedLevels.end());

        std::vector<T> levelParams(nLevels);
        for (size_t i = 0; i < nLevels; ++i)
            levelParams[i] = sortedLevels[i].first;

        // Compute interior knots
        std::vector<T> zknots;
        if (!vcfg.fieldAdaptive)
        {
            zknots = interpolateInteriorKnots(levelParams, numInteriorKnots);
        }
        else
        {
            // Field-adaptive vertical knots: weight each discrete level gap by normalized
            // vertical first- and second-difference RMS across all active tracers, computed
            // strictly on non-held-out columns to prevent data leakage.
            const auto& evalSource = domain.sourceInput();
            const auto& cellIDs = domain.sourceCellIDs();
            const auto& heldOut = domain.sourceElementIsHeldOut();
            const int geomDim = RemapDomain<T>::GeometryDimension;
            const int nVars = static_cast<int>(evalSource.domain.cols()) - geomDim;

            std::vector<T> varMin(nVars, std::numeric_limits<T>::infinity());
            std::vector<T> varMax(nVars, -std::numeric_limits<T>::infinity());
            for (size_t e = 0; e < cellIDs.size(); ++e)
            {
                if (e < heldOut.size() && heldOut[e])
                    continue;
                for (int cid : cellIDs[e])
                {
                    for (int v = 0; v < nVars; ++v)
                    {
                        const T val = evalSource.domain(cid, geomDim + v);
                        if (val < varMin[v]) varMin[v] = val;
                        if (val > varMax[v]) varMax[v] = val;
                    }
                }
            }
            std::vector<T> invRange(nVars, static_cast<T>(1));
            for (int v = 0; v < nVars; ++v)
            {
                const T rng = varMax[v] - varMin[v];
                invRange[v] = (rng > static_cast<T>(1e-12)) ? (static_cast<T>(1) / rng) : static_cast<T>(0);
            }

            // Accumulate normalized squared d1 (on gap k..k+1) and d2 (at level k) in MPAS level index
            std::vector<double> d1SqSum(nLevels - 1, 0.0);
            std::vector<size_t> d1Count(nLevels - 1, 0);
            std::vector<double> d2SqSum(nLevels, 0.0);
            std::vector<size_t> d2Count(nLevels, 0);

            for (size_t e = 0; e < cellIDs.size(); ++e)
            {
                if (e < heldOut.size() && heldOut[e])
                    continue;
                const auto& col = cellIDs[e];
                const size_t L = std::min(col.size(), nLevels);
                for (size_t k = 0; k + 1 < L; ++k)
                {
                    double acc = 0.0;
                    for (int v = 0; v < nVars; ++v)
                    {
                        const double dv = (evalSource.domain(col[k + 1], geomDim + v) -
                                           evalSource.domain(col[k], geomDim + v)) * invRange[v];
                        acc += dv * dv;
                    }
                    d1SqSum[k] += acc / std::max(nVars, 1);
                    ++d1Count[k];
                }
                for (size_t k = 1; k + 1 < L; ++k)
                {
                    double acc = 0.0;
                    for (int v = 0; v < nVars; ++v)
                    {
                        const double d2v = (evalSource.domain(col[k + 1], geomDim + v) -
                                            2.0 * evalSource.domain(col[k], geomDim + v) +
                                            evalSource.domain(col[k - 1], geomDim + v)) * invRange[v];
                        acc += d2v * d2v;
                    }
                    d2SqSum[k] += acc / std::max(nVars, 1);
                    ++d2Count[k];
                }
            }

            std::vector<double> d1Rms(nLevels - 1, 0.0);
            for (size_t k = 0; k + 1 < nLevels; ++k)
                if (d1Count[k] > 0)
                    d1Rms[k] = std::sqrt(d1SqSum[k] / static_cast<double>(d1Count[k]));

            std::vector<double> d2Rms(nLevels, 0.0);
            for (size_t k = 1; k + 1 < nLevels; ++k)
                if (d2Count[k] > 0)
                    d2Rms[k] = std::sqrt(d2SqSum[k] / static_cast<double>(d2Count[k]));
            if (nLevels >= 3)
            {
                d2Rms[0] = d2Rms[1];
                d2Rms[nLevels - 1] = d2Rms[nLevels - 2];
            }

            // Map per-gap feature density onto sorted ascending levelParams gaps
            std::vector<T> phi(nLevels - 1, static_cast<T>(0));
            double phiMean = 0.0;
            for (size_t m = 0; m + 1 < nLevels; ++m)
            {
                const size_t lvA = sortedLevels[m].second;
                const size_t lvB = sortedLevels[m + 1].second;
                const size_t kGap = std::min(lvA, lvB);
                const double g1 = (kGap + 1 < nLevels) ? d1Rms[kGap] : 0.0;
                const double g2 = 0.5 * (d2Rms[lvA] + d2Rms[lvB]);
                const double val = std::sqrt(g1 * g1 + 4.0 * g2 * g2);
                phi[m] = static_cast<T>(val);
                phiMean += val;
            }
            phiMean /= static_cast<double>(nLevels - 1);
            const double invMean = (phiMean > 1e-12) ? (1.0 / phiMean) : 0.0;

            std::vector<T> rawWeights(nLevels - 1);
            for (size_t m = 0; m + 1 < nLevels; ++m)
            {
                const double pNorm = static_cast<double>(phi[m]) * invMean;
                rawWeights[m] = vcfg.floor + static_cast<T>(std::pow(std::max(pNorm, 0.0), static_cast<double>(vcfg.gamma)));
            }
            zknots = interpolateWeightedInteriorKnots(levelParams, rawWeights, numInteriorKnots, vcfg.maxPerGap);
            fmt::print(stderr, "Field-adaptive vertical knots (gamma={}, floor={}, cap={}): {}\n",
                       vcfg.gamma, vcfg.floor, vcfg.maxPerGap, mfa::print_vec(zknots));
        }

        // Update the forward MFA with the new vertical knot vector
        std::vector<std::vector<T>> allknots(domDim);
        for (int dim = 0; dim < domDim; dim++)
            allknots[dim] = forwardMFA.var(0).tmesh.all_knots[dim];
        allknots[verticalDim] = forwardMFA.pinKnots(zknots, degree);
        forwardMFA.setKnots(allknots);

        // Debug info
        fmt::print(stderr, "MPAS mean vertical level parameters: {}\n", mfa::print_vec(levelParams));
        fmt::print(stderr, "Adaptive vertical interior knots: {}\n", mfa::print_vec(zknots));
        fmt::print(stderr, "Vertical knot vector: {}\n", mfa::print_vec(allknots[verticalDim]));
    }

    std::unique_ptr<mfa::PointSet<T>> applyForward(
        mfa::MFA<T>& forwardMFA, RemapDomain<T>& domain, const mfa::MFAInfo& info,
        bool dumpMatrices, T conservationWeight,
        const VerticalKnotConfig<T>& vcfg = VerticalKnotConfig<T>{})
    {
        auto& target = domain.targetInput();
        const int geomDim = RemapDomain<T>::GeometryDimension;
        auto forwardApprox = std::make_unique<mfa::PointSet<T>>(target.params, target.model_dims());
        fitSource(forwardMFA, domain, info, dumpMatrices, conservationWeight,
                  forwardApprox.get(), vcfg);

        forwardApprox->domain.leftCols(geomDim) = target.domain.leftCols(geomDim);
        const double decodeStart = MPI_Wtime();
        for (int varIdx = 0; varIdx < forwardMFA.nvars(); varIdx++)
            forwardMFA.DecodeVar(varIdx, *forwardApprox);
        fmt::print(stderr, "Forward MFA science decode time: {:.3f} s\n", MPI_Wtime() - decodeStart);
        fmt::print(stderr, "Approx npts: {}\n", forwardApprox->npts);
        fmt::print(stderr, "Approx model dims: {}\n", mfa::print_vec(forwardApprox->model_dims()));
        for (int col = geomDim; col < forwardApprox->domain.cols(); ++col)
        {
            fmt::print(stderr, "Approx var {} min/max: {}/{} (has nans: {})\n",
                       col - geomDim + 1,
                       forwardApprox->domain.col(col).minCoeff(),
                       forwardApprox->domain.col(col).maxCoeff(),
                       forwardApprox->domain.col(col).hasNaN());
        }
        return forwardApprox;
    }

    void fitSource(mfa::MFA<T>& forwardMFA, RemapDomain<T>& domain,
                   const mfa::MFAInfo& info, bool dumpMatrices,
                   T conservationWeight, mfa::PointSet<T>* target = nullptr,
                   const VerticalKnotConfig<T>& vcfg = VerticalKnotConfig<T>{})
    {
        auto& fitSourceData = domain.sourceFitInput();
        auto& evalSourceData = domain.sourceInput();
        const int geomDim = RemapDomain<T>::GeometryDimension;
        if (forwardMFA.dom_dim == 3)
        {
            if (vcfg.uniform)
            {
                const auto& zknots = forwardMFA.var(0).tmesh.all_knots[2];
                fmt::print(stderr, "Using uniform vertical knots ({} entries): {}\n",
                           zknots.size(), mfa::print_vec(zknots));
            }
            else
            {
                applyForwardVerticalKnots(forwardMFA, domain, forwardMFA.dom_dim, vcfg);
            }
        }
        if (dumpMatrices)
        {
            forwardMFA.dumpCollocationMatrixEncode(0, &fitSourceData);
            if (target)
                forwardMFA.dumpCollocationMatrixDecode(0, target);
        }

        const double encodeStart = MPI_Wtime();
        const auto conservation = domain.conservationGeometry();
        if (conservation.tilesPerAxis > 0)
            remap_conservation::encode(forwardMFA, fitSourceData, evalSourceData, info,
                                       conservationWeight, conservation,
                                       domain.sourceCellIDs(), domain.sourceElementIsHeldOut(),
                                       domain.variableNames());
        else
            forwardMFA.FixedEncode(fitSourceData, info.regularization, info.reg1and2, info.weighted);
        fmt::print(stderr, "Forward MFA encode time: {:.3f} s\n",
                   MPI_Wtime() - encodeStart);

        source_reconstruction = std::make_unique<mfa::PointSet<T>>(
            evalSourceData.params, evalSourceData.model_dims());
        source_reconstruction->domain.leftCols(geomDim) =
            evalSourceData.domain.leftCols(geomDim);
        const double sourceDecodeStart = MPI_Wtime();
        for (int varIdx = 0; varIdx < forwardMFA.nvars(); varIdx++)
            forwardMFA.DecodeVar(varIdx, *source_reconstruction);
        fmt::print(stderr, "Forward MFA source reconstruction decode time: {:.3f} s\n",
                   MPI_Wtime() - sourceDecodeStart);
    }

    void applyReverse(const mfa::MFAInfo& info, const mfa::PointSet<T>& forwardApprox,
                      const mfa::PointSet<T>& source, const VectorX<T>& targetHeights,
                      int numTargetElements, int profileLength, T minHeight, T maxHeight,
                      int domDim, int geomDim, const std::vector<std::string>& varNames)
    {
        reverse_mfa = std::make_unique<mfa::MFA<T>>(info);
        applyReverseVerticalKnots(targetHeights, numTargetElements, profileLength,
                                  minHeight, maxHeight, domDim);

        const double encodeStart = MPI_Wtime();
        reverse_mfa->FixedEncode(forwardApprox, info.regularization, info.reg1and2, info.weighted);
        fmt::print(stderr, "Reverse MFA encode time: {:.3f} s\n", MPI_Wtime() - encodeStart);

        roundtrip_approx = std::make_unique<mfa::PointSet<T>>(source.params, source.model_dims());
        roundtrip_approx->domain.leftCols(geomDim) = source.domain.leftCols(geomDim);
        const double decodeStart = MPI_Wtime();
        for (int varIdx = 0; varIdx < reverse_mfa->nvars(); varIdx++)
            reverse_mfa->DecodeVar(varIdx, *roundtrip_approx);
        fmt::print(stderr, "Reverse MFA science decode time: {:.3f} s\n", MPI_Wtime() - decodeStart);

        if (roundtrip_approx->npts != source.npts)
        {
            fmt::print(stderr, "ERROR: Reverse decode produced {} points; expected {} MPAS points.\n",
                       roundtrip_approx->npts, source.npts);
            exit(1);
        }
        for (int varIdx = 0; varIdx < varNames.size(); varIdx++)
        {
            for (int pointIdx = 0; pointIdx < roundtrip_approx->npts; pointIdx++)
            {
                if (!std::isfinite(roundtrip_approx->domain(pointIdx, geomDim + varIdx)))
                {
                    fmt::print(stderr, "ERROR: Reverse decode produced a non-finite value for '{}' at point {}.\n",
                               varNames[varIdx], pointIdx);
                    exit(1);
                }
            }
        }
        fmt::print(stderr, "Reverse decode produced {} MPAS active-level points.\n",
                   roundtrip_approx->npts);
    }

    mfa::MFA<T>* reverseMFA() const { return reverse_mfa.get(); }
    mfa::PointSet<T>* sourceReconstruction() const { return source_reconstruction.get(); }
    mfa::PointSet<T>* roundtripApproximation() const { return roundtrip_approx.get(); }

    std::unique_ptr<mfa::MFA<T>> exchangeReverseMFA(std::unique_ptr<mfa::MFA<T>> model)
    {
        reverse_mfa.swap(model);
        return model;
    }

    std::unique_ptr<mfa::PointSet<T>> exchangeRoundtripApproximation(
        std::unique_ptr<mfa::PointSet<T>> approximation)
    {
        roundtrip_approx.swap(approximation);
        return approximation;
    }

    static void printModel(const mfa::MFA<T>* model, int gid)
    {
        if (!model)
        {
            fmt::print(stderr, "gid = {}: No MFA found.\n", gid);
            return;
        }

        fmt::print(stderr, "gid = {}\n", gid);
        fmt::print(stderr, "---------------- geometry model ----------------\n");
        printKnotsAndControlPoints(model->geom());
        fmt::print(stderr, "------------------------------------------------\n");
        fmt::print(stderr, "\n----------- science variable models ------------\n");
        for (int i = 0; i < model->nvars(); i++)
        {
            fmt::print(stderr, "-------------------- var {} --------------------\n", i);
            printKnotsAndControlPoints(model->var(i));
            fmt::print(stderr, "------------------------------------------------\n");
        }
    }

  private:
    void applyReverseVerticalKnots(const VectorX<T>& targetHeights, int numTargetElements,
                                   int profileLength, T minHeight, T maxHeight, int domDim)
    {
        if (profileLength < 2)
        {
            fmt::print(stderr, "ERROR: Need at least two ROMS levels to set reverse vertical knots.\n");
            exit(1);
        }
        if (targetHeights.size() != numTargetElements * profileLength)
        {
            fmt::print(stderr, "ERROR: ROMS height count does not match target profile layout.\n");
            exit(1);
        }

        std::vector<T> levelParams(profileLength, 0);
        for (int level = 0; level < profileLength; level++)
        {
            T sum = 0;
            for (int element = 0; element < numTargetElements; element++)
                sum += targetHeights(element * profileLength + level);
            const T meanHeight = sum / numTargetElements;
            const T param = (meanHeight - minHeight) / (maxHeight - minHeight);
            levelParams[level] = std::max(static_cast<T>(0), std::min(static_cast<T>(1), param));
        }
        std::sort(levelParams.begin(), levelParams.end());

        const int verticalDim = 2;
        const int degree = reverse_mfa->var(0).p(verticalDim);
        const int nctrl = reverse_mfa->var(0).tmesh.tensor_prods[0].nctrl_pts(verticalDim);
        const int numInteriorKnots = nctrl - degree - 1;
        if (numInteriorKnots < 0)
        {
            fmt::print(stderr, "ERROR: Invalid reverse vertical model: nctrl={} degree={}.\n",
                       nctrl, degree);
            exit(1);
        }

        std::vector<T> zknots = interpolateInteriorKnots(levelParams, numInteriorKnots);
        std::vector<std::vector<T>> allknots(domDim);
        for (int dim = 0; dim < domDim; dim++)
            allknots[dim] = reverse_mfa->var(0).tmesh.all_knots[dim];
        allknots[verticalDim] = reverse_mfa->pinKnots(zknots, degree);

        fmt::print(stderr, "Reverse ROMS vertical interior knots: {}\n", mfa::print_vec(zknots));
        reverse_mfa->setKnots(allknots);
    }

    static void printKnotsAndControlPoints(const mfa::MFA_Data<T>& model)
    {
        VectorXi totalControlPointsByDimension = VectorXi::Zero(model.dom_dim);
        size_t totalControlPoints = 0;
        for (auto tensor = 0; tensor < model.ntensors(); tensor++)
        {
            totalControlPointsByDimension += model.tmesh.tensor_prods[tensor].nctrl_pts;
            totalControlPoints += model.tmesh.tensor_prods[tensor].nctrl_pts.prod();
        }
        if (model.ntensors() == 1)
            fmt::print(stderr, "# output ctrl pts     = [ {} ]\n", totalControlPointsByDimension.transpose());
        fmt::print(stderr, "tot # output ctrl pts = {}\n", totalControlPoints);

        fmt::print(stderr, "# output knots        = [ ");
        for (auto dim = 0; dim < model.tmesh.all_knots.size(); dim++)
            fmt::print(stderr, "{} ", model.tmesh.all_knots[dim].size());
        fmt::print(stderr, "]\n");
    }

    std::unique_ptr<mfa::MFA<T>> reverse_mfa;
    std::unique_ptr<mfa::PointSet<T>> source_reconstruction;
    std::unique_ptr<mfa::PointSet<T>> roundtrip_approx;
};

#endif // MFA_REMAP_REMAP_MODELS_HPP
