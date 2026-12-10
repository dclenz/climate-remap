#ifndef MFA_REMAP_OUTPUT_HPP
#define MFA_REMAP_OUTPUT_HPP

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <mfa/mfa.hpp>

#include "remap_meshes.hpp"

template <typename T>
class RemapOutput
{
  public:
    using Database = typename RemapMeshes<T>::Database;

    RemapOutput(
        RemapMeshes<T>& meshes,
        const moab::Range& selectedSourceElements,
        const std::vector<int>& sourceElementLevels,
        const std::vector<std::vector<int>>& sourceCellIDs,
        const std::vector<char>& sourceElementIsCore,
        const std::vector<char>& sourceElementIsHeldOut,
        const std::vector<T>& sourceCoverageFractions,
        const std::vector<int>& sourceCoverageClasses,
        const std::vector<char>& sourcePointEligible,
        const std::vector<std::string>& variableNames,
        int geometryDimension,
        int maximumLevel,
        mfa::PointSet<T>* sourceInput,
        mfa::PointSet<T>* forwardApproximation,
        mfa::PointSet<T>* sourceReconstruction,
        mfa::PointSet<T>* roundtripApproximation) :
        meshes_(meshes),
        selectedSourceElements_(selectedSourceElements),
        sourceElementLevels_(sourceElementLevels),
        sourceCellIDs_(sourceCellIDs),
        sourceElementIsCore_(sourceElementIsCore),
        sourceElementIsHeldOut_(sourceElementIsHeldOut),
        sourceCoverageFractions_(sourceCoverageFractions),
        sourceCoverageClasses_(sourceCoverageClasses),
        sourcePointEligible_(sourcePointEligible),
        variableNames_(variableNames),
        geometryDimension_(geometryDimension),
        maximumLevel_(maximumLevel),
        sourceInput_(sourceInput),
        forwardApproximation_(forwardApproximation),
        sourceReconstruction_(sourceReconstruction),
        roundtripApproximation_(roundtripApproximation)
    {}

    void writeLegacyTargetTags(mfa::PointSet<T>& approximation, int locationTagLength)
    {
        for (int variable = 0; variable < variableNames_.size(); variable++)
        {
            const std::string tagName = variableNames_[variable] + "_remap";
            moab::Tag remapTag = meshes_.createDenseTag(
                Database::Target, tagName, 1, moab::MB_TYPE_DOUBLE);
            std::vector<T> remapData(approximation.npts);
            for (int point = 0; point < approximation.npts; point++)
                remapData[point] = approximation.domain(point, geometryDimension_ + variable);
            meshes_.writeTag(Database::Target, remapTag, meshes_.targetElements(),
                             remapData.data(), tagName);
        }

        const int nLevels = 15;
        if (locationTagLength < nLevels)
        {
            fmt::print(stderr, "ERROR: Legacy output requires at least {} ROMS levels; found {}.\n",
                       nLevels, locationTagLength);
            std::exit(1);
        }
        for (int level = 0; level < nLevels; level++)
        {
            for (int variable = 0; variable < variableNames_.size(); variable++)
            {
                const std::string tagName = variableNames_[variable] + "_remap_" +
                                             std::to_string(level);
                moab::Tag remapTag = meshes_.createDenseTag(
                    Database::Target, tagName, 1, moab::MB_TYPE_DOUBLE);
                std::vector<T> remapData(approximation.npts / locationTagLength);
                for (int element = 0; element < meshes_.targetElements().size(); element++)
                    remapData[element] = approximation.domain(
                        element * locationTagLength + level, geometryDimension_ + variable);
            meshes_.writeTag(Database::Target, remapTag, meshes_.targetElements(),
                             remapData.data(), tagName);
            }
        }
    }

    void writeForwardRemapH5M(const std::string& filename)
    {
        if (!forwardApproximation_)
        {
            fmt::print(stderr, "ERROR: Cannot write forward profiles before remapping.\n");
            std::exit(1);
        }

        moab::Tag locationTag = meshes_.targetTag("ROMS3DLocations");
        const int profileLength = meshes_.tagLength(
            Database::Target, locationTag, "ROMS3DLocations");
        const size_t expectedPoints = meshes_.targetElements().size() * profileLength;
        if (static_cast<size_t>(forwardApproximation_->npts) != expectedPoints)
        {
            fmt::print(stderr, "ERROR: Cannot pack {} decoded points into {} target profiles of length {}.\n",
                       forwardApproximation_->npts, meshes_.targetElements().size(), profileLength);
            std::exit(1);
        }

        for (int variable = 0; variable < variableNames_.size(); variable++)
        {
            const std::string tagName = variableNames_[variable] + "_forward_remap";
            const T* profileData = forwardApproximation_->domain.col(
                geometryDimension_ + variable).data();
            for (size_t point = 0; point < expectedPoints; point++)
            {
                if (!std::isfinite(profileData[point]))
                {
                    fmt::print(stderr, "ERROR: Non-finite value in '{}' at decoded point {}.\n",
                               tagName, point);
                    std::exit(1);
                }
            }

            moab::Tag profileTag = meshes_.createDenseTag(
                Database::Target, tagName, profileLength, moab::MB_TYPE_DOUBLE);
            meshes_.writeTag(Database::Target, profileTag, meshes_.targetElements(),
                             profileData, tagName);
        }

        meshes_.writeMesh(Database::Target, filename, meshes_.targetFileSet());
        fmt::print(stderr, "Wrote {} complete forward profiles to '{}'.\n",
                   variableNames_.size(), filename);
    }

    void writeCoverageTags()
    {
        moab::Tag fractionTag = meshes_.createDenseTag(
            Database::Source, CoverageFractionTagName, 1, moab::MB_TYPE_DOUBLE);
        moab::Tag classTag = meshes_.createDenseTag(
            Database::Source, CoverageClassTagName, 1, moab::MB_TYPE_INTEGER);
        meshes_.writeTag(Database::Source, fractionTag, selectedSourceElements_,
                         sourceCoverageFractions_.data(), CoverageFractionTagName);
        meshes_.writeTag(Database::Source, classTag, selectedSourceElements_,
                         sourceCoverageClasses_.data(), CoverageClassTagName);
    }

    void writeSourceReconstructionMetrics(const std::string& filename)
    {
        if (!sourceInput_ || !sourceReconstruction_ ||
            sourceInput_->npts != sourceReconstruction_->npts ||
            sourceElementIsCore_.size() != selectedSourceElements_.size())
        {
            fmt::print(stderr,
                       "ERROR: Source input, reconstruction, and core classification "
                       "must be ready before writing source metrics.\n");
            std::exit(1);
        }

        std::vector<std::vector<DistributionMetric>> all(
            variableNames_.size(), std::vector<DistributionMetric>(maximumLevel_ + 1));
        std::vector<std::vector<DistributionMetric>> core(
            variableNames_.size(), std::vector<DistributionMetric>(maximumLevel_ + 1));
        const bool hasHoldout =
            sourceElementIsHeldOut_.size() == selectedSourceElements_.size() &&
            std::any_of(sourceElementIsHeldOut_.begin(), sourceElementIsHeldOut_.end(),
                        [](char flag) { return flag != 0; });
        std::vector<std::vector<DistributionMetric>> trainCore;
        std::vector<std::vector<DistributionMetric>> holdoutCore;
        if (hasHoldout)
        {
            trainCore.assign(variableNames_.size(),
                             std::vector<DistributionMetric>(maximumLevel_ + 1));
            holdoutCore.assign(variableNames_.size(),
                               std::vector<DistributionMetric>(maximumLevel_ + 1));
        }

        for (size_t element = 0; element < sourceElementLevels_.size(); ++element)
        {
            for (int level = 0; level < sourceElementLevels_[element]; ++level)
            {
                const int point = sourceCellIDs_[element][level];
                for (int variable = 0; variable < variableNames_.size(); ++variable)
                {
                    const T original = sourceInput_->domain(
                        point, geometryDimension_ + variable);
                    const T reconstructed = sourceReconstruction_->domain(
                        point, geometryDimension_ + variable);
                    updateDistributionMetric(all[variable][0], original, reconstructed);
                    updateDistributionMetric(all[variable][level + 1], original, reconstructed);
                    if (sourceElementIsCore_[element])
                    {
                        updateDistributionMetric(core[variable][0], original, reconstructed);
                        updateDistributionMetric(core[variable][level + 1], original, reconstructed);
                        if (hasHoldout)
                        {
                            auto& bucket = sourceElementIsHeldOut_[element] ?
                                holdoutCore[variable] : trainCore[variable];
                            updateDistributionMetric(bucket[0], original, reconstructed);
                            updateDistributionMetric(bucket[level + 1], original, reconstructed);
                        }
                    }
                }
            }
        }

        std::ofstream metrics(filename);
        if (!metrics)
        {
            fmt::print(stderr, "ERROR: Failed to open source metrics file '{}'.\n", filename);
            std::exit(1);
        }
        metrics << "variable,scope,level,count,bias,rmse,nrmse_range,"
                   "median_absolute_error,p95_absolute_error,p99_absolute_error,"
                   "max_absolute_error,original_min,original_max,"
                   "reconstructed_min,reconstructed_max,out_of_range_count,"
                   "out_of_range_fraction\n";
        metrics << std::setprecision(17);

        for (int variable = 0; variable < variableNames_.size(); ++variable)
        {
            writeDistributionMetric(metrics, variableNames_[variable], "all", "overall",
                                    all[variable][0]);
            writeDistributionMetric(metrics, variableNames_[variable], "core", "overall",
                                    core[variable][0]);
            if (hasHoldout)
            {
                writeDistributionMetric(metrics, variableNames_[variable], "train_core", "overall",
                                        trainCore[variable][0]);
                writeDistributionMetric(metrics, variableNames_[variable], "holdout_core", "overall",
                                        holdoutCore[variable][0]);
            }
            for (int level = 0; level < maximumLevel_; ++level)
            {
                writeDistributionMetric(metrics, variableNames_[variable], "all",
                                        std::to_string(level), all[variable][level + 1]);
                writeDistributionMetric(metrics, variableNames_[variable], "core",
                                        std::to_string(level), core[variable][level + 1]);
                if (hasHoldout)
                {
                    writeDistributionMetric(metrics, variableNames_[variable], "train_core",
                                            std::to_string(level), trainCore[variable][level + 1]);
                    writeDistributionMetric(metrics, variableNames_[variable], "holdout_core",
                                            std::to_string(level), holdoutCore[variable][level + 1]);
                }
            }
            const auto& metric = core[variable][0];
            fmt::print(stderr,
                       "Source reconstruction '{}': core count={} bias={} RMSE={} "
                       "p99_abs={} max_abs={}\n",
                       variableNames_[variable], metric.count,
                       metric.sumError / metric.count,
                       std::sqrt(metric.sumSquaredError / metric.count),
                       percentile(metric.absoluteErrors, 0.99),
                       *std::max_element(metric.absoluteErrors.begin(),
                                         metric.absoluteErrors.end()));
            if (hasHoldout && holdoutCore[variable][0].count > 0)
            {
                const auto& h = holdoutCore[variable][0];
                const T range = core[variable][0].originalMax - core[variable][0].originalMin;
                const T hRmse = std::sqrt(h.sumSquaredError / h.count);
                fmt::print(stderr,
                           "Holdout validation '{}': holdout_core count={} bias={} RMSE={} "
                           "nrmse_core_range={} p99_abs={} max_abs={}\n",
                           variableNames_[variable], h.count,
                           h.sumError / h.count, hRmse,
                           range > 0 ? hRmse / range : std::numeric_limits<T>::quiet_NaN(),
                           percentile(h.absoluteErrors, 0.99),
                           *std::max_element(h.absoluteErrors.begin(), h.absoluteErrors.end()));
            }
        }
        fmt::print(stderr, "Wrote source reconstruction metrics to '{}'.\n", filename);
    }

    void writeTargetFieldMetrics(const std::string& filename)
    {
        if (!forwardApproximation_ || !sourceInput_)
        {
            fmt::print(stderr, "ERROR: Forward approximation and source input required for target metrics.\n");
            std::exit(1);
        }

        std::vector<T> coreMin(variableNames_.size(), std::numeric_limits<T>::max());
        std::vector<T> coreMax(variableNames_.size(), std::numeric_limits<T>::lowest());
        for (size_t element = 0; element < sourceElementLevels_.size(); ++element)
        {
            if (!sourceElementIsCore_[element])
                continue;
            for (int level = 0; level < sourceElementLevels_[element]; ++level)
            {
                const int point = sourceCellIDs_[element][level];
                for (int variable = 0; variable < variableNames_.size(); ++variable)
                {
                    const T val = sourceInput_->domain(point, geometryDimension_ + variable);
                    coreMin[variable] = std::min(coreMin[variable], val);
                    coreMax[variable] = std::max(coreMax[variable], val);
                }
            }
        }

        std::ofstream out(filename);
        if (!out)
        {
            fmt::print(stderr, "ERROR: Failed to open target field metrics file '{}'.\n", filename);
            std::exit(1);
        }
        out << "variable,count,target_min,target_max,target_mean,target_std,"
               "core_source_min,core_source_max,below_min_count,above_max_count,"
               "out_of_range_count,out_of_range_fraction,max_undershoot,max_overshoot\n";
        out << std::setprecision(17);

        const size_t npts = static_cast<size_t>(forwardApproximation_->npts);
        for (int variable = 0; variable < variableNames_.size(); ++variable)
        {
            T tMin = std::numeric_limits<T>::max();
            T tMax = std::numeric_limits<T>::lowest();
            double sum = 0.0;
            long belowCount = 0;
            long aboveCount = 0;
            const auto col = forwardApproximation_->domain.col(geometryDimension_ + variable);
            for (size_t i = 0; i < npts; ++i)
            {
                const T v = col(i);
                if (!std::isfinite(v))
                {
                    fmt::print(stderr, "ERROR: Non-finite decoded target value for '{}' at point {}.\n",
                               variableNames_[variable], i);
                    std::exit(1);
                }
                tMin = std::min(tMin, v);
                tMax = std::max(tMax, v);
                sum += static_cast<double>(v);
                if (v < coreMin[variable])
                    belowCount++;
                else if (v > coreMax[variable])
                    aboveCount++;
            }
            const double mean = sum / static_cast<double>(npts);
            double sumSq = 0.0;
            for (size_t i = 0; i < npts; ++i)
            {
                const double d = static_cast<double>(col(i)) - mean;
                sumSq += d * d;
            }
            const double stddev = std::sqrt(sumSq / static_cast<double>(npts));
            const long oorCount = belowCount + aboveCount;
            const double oorFrac = static_cast<double>(oorCount) / static_cast<double>(npts);
            const T maxUndershoot = std::max<T>(0, coreMin[variable] - tMin);
            const T maxOvershoot = std::max<T>(0, tMax - coreMax[variable]);
            out << variableNames_[variable] << ',' << npts << ',' << tMin << ',' << tMax << ','
                << mean << ',' << stddev << ',' << coreMin[variable] << ',' << coreMax[variable]
                << ',' << belowCount << ',' << aboveCount << ',' << oorCount << ',' << oorFrac
                << ',' << maxUndershoot << ',' << maxOvershoot << '\n';
            fmt::print(stderr,
                       "Target field '{}': count={} range=[{:.6f}, {:.6f}] (core source [{:.6f}, {:.6f}]) "
                       "oor={} ({:.4f}%) max_undershoot={:.6f} max_overshoot={:.6f}\n",
                       variableNames_[variable], npts, tMin, tMax,
                       coreMin[variable], coreMax[variable], oorCount, 100.0 * oorFrac,
                       maxUndershoot, maxOvershoot);
        }
        fmt::print(stderr, "Wrote target field metrics to '{}'.\n", filename);
    }

    void writeEligibilityTags(int profileLength, const std::vector<int>& levelEligibility,
                              const std::vector<int>& cellEligibility)
    {
        moab::Tag levelTag = meshes_.createDenseTag(
            Database::Source, LevelEligibilityTagName, profileLength, moab::MB_TYPE_INTEGER);
        moab::Tag cellTag = meshes_.createDenseTag(
            Database::Source, CellEligibilityTagName, 1, moab::MB_TYPE_INTEGER);
        meshes_.writeTag(Database::Source, levelTag, selectedSourceElements_,
                         levelEligibility.data(), LevelEligibilityTagName);
        meshes_.writeTag(Database::Source, cellTag, selectedSourceElements_,
                         cellEligibility.data(), CellEligibilityTagName);
    }

    void writeRoundtripResults(const std::string& h5mFilename,
                               const std::string& metricsFilename,
                               const std::string& decompositionFilename)
    {
        if (!roundtripApproximation_ || !sourceInput_ ||
            sourcePointEligible_.size() != static_cast<size_t>(sourceInput_->npts))
        {
            fmt::print(stderr, "ERROR: Round-trip values and eligibility must be ready before writing results.\n");
            std::exit(1);
        }

        const T nan = std::numeric_limits<T>::quiet_NaN();
        moab::Tag maxLevelCellTag = meshes_.sourceTag("maxLevelCell");
        meshes_.tagLength(Database::Source, maxLevelCellTag, "maxLevelCell");
        moab::Tag layerThicknessTag = meshes_.sourceTag("timeDaily_avg_layerThickness_3d");
        const int outputProfileLength = meshes_.tagLength(
            Database::Source, layerThicknessTag, "timeDaily_avg_layerThickness_3d");
        if (outputProfileLength < maximumLevel_)
        {
            fmt::print(stderr, "ERROR: Invalid MPAS output profile length {}.\n", outputProfileLength);
            std::exit(1);
        }

        writeCoverageTags();

        moab::Tag globalIdTag = meshes_.sourceTag("GLOBAL_ID");
        std::vector<int> sourceGlobalIds = meshes_.template readTag<int>(
            Database::Source, globalIdTag, selectedSourceElements_, 1, "GLOBAL_ID");

        std::vector<DistributionMetric> overall(variableNames_.size());
        std::vector<std::vector<DistributionMetric>> perLevel(
            variableNames_.size(), std::vector<DistributionMetric>(maximumLevel_));
        std::vector<std::vector<T>> roundtripProfiles(
            variableNames_.size(),
            std::vector<T>(selectedSourceElements_.size() * outputProfileLength, nan));
        std::vector<std::vector<T>> signedErrorProfiles(
            variableNames_.size(),
            std::vector<T>(selectedSourceElements_.size() * outputProfileLength, nan));
        std::vector<std::vector<T>> absoluteErrorProfiles(
            variableNames_.size(),
            std::vector<T>(selectedSourceElements_.size() * outputProfileLength, nan));
        std::vector<int> eligibilityProfiles(
            selectedSourceElements_.size() * outputProfileLength, 0);
        std::vector<int> cellEligibility(selectedSourceElements_.size(), 0);

        int elementIndex = 0;
        for (moab::EntityHandle element : selectedSourceElements_)
        {
            (void)element;
            for (int level = 0; level < sourceElementLevels_[elementIndex]; level++)
            {
                const int pointIndex = sourceCellIDs_[elementIndex][level];
                const int profileIndex = elementIndex * outputProfileLength + level;
                eligibilityProfiles[profileIndex] = sourcePointEligible_[pointIndex];
                if (sourcePointEligible_[pointIndex])
                    cellEligibility[elementIndex] = 1;
                for (int variable = 0; variable < variableNames_.size(); variable++)
                {
                    const T original = sourceInput_->domain(
                        pointIndex, geometryDimension_ + variable);
                    const T roundtrip = roundtripApproximation_->domain(
                        pointIndex, geometryDimension_ + variable);
                    roundtripProfiles[variable][profileIndex] = roundtrip;
                    if (sourcePointEligible_[pointIndex])
                    {
                        const T error = roundtrip - original;
                        signedErrorProfiles[variable][profileIndex] = error;
                        absoluteErrorProfiles[variable][profileIndex] = std::abs(error);
                        updateDistributionMetric(
                            overall[variable], original, roundtrip,
                            sourceGlobalIds[elementIndex], level);
                        updateDistributionMetric(
                            perLevel[variable][level], original, roundtrip,
                            sourceGlobalIds[elementIndex], level);
                    }
                }
            }
            elementIndex++;
        }

        writeEligibilityTags(outputProfileLength, eligibilityProfiles, cellEligibility);

        for (int variable = 0; variable < variableNames_.size(); variable++)
        {
            const std::vector<std::pair<std::string, std::vector<T>*>> outputs = {
                {variableNames_[variable] + "_roundtrip", &roundtripProfiles[variable]},
                {variableNames_[variable] + "_roundtrip_signed_error", &signedErrorProfiles[variable]},
                {variableNames_[variable] + "_roundtrip_absolute_error", &absoluteErrorProfiles[variable]}
            };
            for (const auto& output : outputs)
            {
                moab::Tag tag = meshes_.createDenseTag(
                    Database::Source, output.first, outputProfileLength, moab::MB_TYPE_DOUBLE);
                meshes_.writeTag(Database::Source, tag, selectedSourceElements_,
                                 output.second->data(), output.first);
            }
        }

        moab::EntityHandle outputSet;
        moab::ErrorCode result = meshes_.source().create_meshset(moab::MESHSET_SET, outputSet);
        if (result == moab::MB_SUCCESS)
            result = meshes_.source().add_entities(outputSet, selectedSourceElements_);
        if (result != moab::MB_SUCCESS)
        {
            fmt::print(stderr, "ERROR: Failed to prepare round-trip MPAS output set.\n");
            std::exit(1);
        }
        meshes_.writeMesh(Database::Source, h5mFilename, outputSet);

        std::ofstream metrics(metricsFilename);
        if (!metrics)
        {
            fmt::print(stderr, "ERROR: Failed to open metrics file '{}'.\n", metricsFilename);
            std::exit(1);
        }
        metrics << "variable,level,count,bias,rmse,nrmse_range,"
                   "median_absolute_error,p95_absolute_error,p99_absolute_error,"
                   "max_absolute_error,max_global_id,max_level,"
                   "original_min,original_max,roundtrip_min,roundtrip_max,"
                   "out_of_range_count,out_of_range_fraction\n";
        metrics << std::setprecision(17);
        auto writeMetric = [&](const std::string& variable, const std::string& level,
                               DistributionMetric& metric)
        {
            if (metric.count == 0)
                return;
            finalizeOutOfRange(metric);
            const T bias = metric.sumError / metric.count;
            const T rmse = std::sqrt(metric.sumSquaredError / metric.count);
            const T range = metric.originalMax - metric.originalMin;
            const T nrmse = range > 0 ? rmse / range :
                std::numeric_limits<T>::quiet_NaN();
            metrics << variable << ',' << level << ',' << metric.count << ',' << bias << ','
                    << rmse << ',' << nrmse << ','
                    << percentile(metric.absoluteErrors, 0.5) << ','
                    << percentile(metric.absoluteErrors, 0.95) << ','
                    << percentile(metric.absoluteErrors, 0.99) << ','
                    << metric.maxAbsoluteError << ',' << metric.maxGlobalId << ','
                    << metric.maxLevel << ',' << metric.originalMin << ','
                    << metric.originalMax << ',' << metric.reconstructedMin << ','
                    << metric.reconstructedMax << ',' << metric.outOfRangeCount << ','
                    << static_cast<T>(metric.outOfRangeCount) / metric.count << '\n';
        };
        for (int variable = 0; variable < variableNames_.size(); variable++)
        {
            writeMetric(variableNames_[variable], "overall", overall[variable]);
            for (int level = 0; level < maximumLevel_; level++)
                writeMetric(variableNames_[variable], std::to_string(level), perLevel[variable][level]);

            const DistributionMetric& metric = overall[variable];
            if (metric.count > 0)
            {
                fmt::print(stderr,
                           "Round-trip '{}': count={} bias={} RMSE={} max_abs={} at GLOBAL_ID {} level {}\n",
                           variableNames_[variable], metric.count, metric.sumError / metric.count,
                           std::sqrt(metric.sumSquaredError / metric.count), metric.maxAbsoluteError,
                           metric.maxGlobalId, metric.maxLevel);
            }
        }
        fmt::print(stderr, "Wrote round-trip fields to '{}' and metrics to '{}'.\n",
                   h5mFilename, metricsFilename);

        if (!sourceReconstruction_ ||
            sourceReconstruction_->npts != sourceInput_->npts)
        {
            fmt::print(stderr,
                       "ERROR: Source reconstruction must be ready before writing "
                       "error decomposition metrics.\n");
            std::exit(1);
        }
        std::vector<DistributionMetric> forwardError(variableNames_.size());
        std::vector<DistributionMetric> reverseProxyError(variableNames_.size());
        for (int point = 0; point < sourceInput_->npts; ++point)
        {
            if (!sourcePointEligible_[point])
                continue;
            for (int variable = 0; variable < variableNames_.size(); ++variable)
            {
                const T original = sourceInput_->domain(
                    point, geometryDimension_ + variable);
                const T forwardReconstruction = sourceReconstruction_->domain(
                    point, geometryDimension_ + variable);
                const T roundtrip = roundtripApproximation_->domain(
                    point, geometryDimension_ + variable);
                updateDistributionMetric(
                    forwardError[variable], original, forwardReconstruction);
                updateDistributionMetric(
                    reverseProxyError[variable], forwardReconstruction, roundtrip);
            }
        }

        std::ofstream decomposition(decompositionFilename);
        if (!decomposition)
        {
            fmt::print(stderr, "ERROR: Failed to open decomposition metrics file '{}'.\n",
                       decompositionFilename);
            std::exit(1);
        }
        decomposition << "component,variable,count,bias,rmse,nrmse_range,"
                         "median_absolute_error,p95_absolute_error,p99_absolute_error,"
                         "max_absolute_error,reference_min,reference_max,"
                         "approximation_min,approximation_max,out_of_range_count,"
                         "out_of_range_fraction\n";
        decomposition << std::setprecision(17);
        auto writeComponent = [&](const std::string& component,
                                  const std::string& variable,
                                  DistributionMetric& metric)
        {
            finalizeOutOfRange(metric);
            const T range = metric.originalMax - metric.originalMin;
            const T rmse = std::sqrt(metric.sumSquaredError / metric.count);
            decomposition << component << ',' << variable << ',' << metric.count << ','
                          << metric.sumError / metric.count << ',' << rmse << ','
                          << (range > 0 ? rmse / range :
                              std::numeric_limits<T>::quiet_NaN()) << ','
                          << percentile(metric.absoluteErrors, 0.5) << ','
                          << percentile(metric.absoluteErrors, 0.95) << ','
                          << percentile(metric.absoluteErrors, 0.99) << ','
                          << metric.maxAbsoluteError << ',' << metric.originalMin << ','
                          << metric.originalMax << ',' << metric.reconstructedMin << ','
                          << metric.reconstructedMax << ',' << metric.outOfRangeCount << ','
                          << static_cast<T>(metric.outOfRangeCount) / metric.count << '\n';
        };
        for (int variable = 0; variable < variableNames_.size(); ++variable)
        {
            writeComponent("forward", variableNames_[variable], forwardError[variable]);
            writeComponent(
                "reverse_proxy", variableNames_[variable], reverseProxyError[variable]);
        }
        fmt::print(stderr, "Wrote error decomposition metrics to '{}'.\n",
                   decompositionFilename);
    }

    void writeVTK()
    {
        fmt::print(stderr, "Writing remapped data to vtk...");
        meshes_.writeMesh(Database::Target, "remap_out.vtk", meshes_.targetFileSet());

        moab::EntityHandle sourceSubset;
        meshes_.source().create_meshset(moab::MESHSET_SET, sourceSubset);
        meshes_.source().add_entities(sourceSubset, selectedSourceElements_);

        const int nLevels = 15;
        const std::vector<std::string> sourceVariableNames = {
            "timeDaily_avg_activeTracers_temperature_3d",
            "timeDaily_avg_activeTracers_salinity_3d"
        };
        for (const std::string& variableName : sourceVariableNames)
        {
            moab::Tag sourceTag = meshes_.sourceTag(variableName);
            const int tagLength = meshes_.tagLength(Database::Source, sourceTag, variableName);
            if (tagLength < nLevels)
            {
                fmt::print(stderr, "ERROR: Source tag '{}' has length {}; expected at least {}.\n",
                           variableName, tagLength, nLevels);
                std::exit(1);
            }

            std::vector<T> sourceData = meshes_.template readTag<T>(
                Database::Source, sourceTag, selectedSourceElements_, tagLength, variableName);

            std::vector<T> levelData(selectedSourceElements_.size());
            for (int level = 0; level < nLevels; level++)
            {
                for (size_t index = 0; index < selectedSourceElements_.size(); index++)
                    levelData[index] = sourceData[index * tagLength + level];

                const std::string levelTagName = variableName + "_" + std::to_string(level);
                moab::Tag levelTag = meshes_.createDenseTag(
                    Database::Source, levelTagName, 1, moab::MB_TYPE_DOUBLE);
                meshes_.writeTag(Database::Source, levelTag, selectedSourceElements_,
                                 levelData.data(), levelTagName);
            }
        }

        meshes_.writeMesh(Database::Source, "source_subset.vtk", sourceSubset);
        fmt::print(stderr, "done.\n");
    }

  private:
    static constexpr const char* CoverageFractionTagName = "roundtrip_coverage_fraction";
    static constexpr const char* CoverageClassTagName = "roundtrip_coverage_class";
    static constexpr const char* LevelEligibilityTagName = "roundtrip_error_eligible";
    static constexpr const char* CellEligibilityTagName = "roundtrip_error_cell_eligible";

    struct DistributionMetric
    {
        long count = 0;
        long outOfRangeCount = 0;
        int maxGlobalId = -1;
        int maxLevel = -1;
        T maxAbsoluteError = 0;
        T sumError = 0;
        T sumSquaredError = 0;
        T originalMin = std::numeric_limits<T>::max();
        T originalMax = std::numeric_limits<T>::lowest();
        T reconstructedMin = std::numeric_limits<T>::max();
        T reconstructedMax = std::numeric_limits<T>::lowest();
        std::vector<T> originals;
        std::vector<T> reconstructed;
        std::vector<T> absoluteErrors;
    };

    static T percentile(std::vector<T> values, T probability)
    {
        if (values.empty())
            return std::numeric_limits<T>::quiet_NaN();
        std::sort(values.begin(), values.end());
        const T position = probability * static_cast<T>(values.size() - 1);
        const size_t lower = static_cast<size_t>(std::floor(position));
        const size_t upper = std::min(lower + 1, values.size() - 1);
        return values[lower] + (position - lower) * (values[upper] - values[lower]);
    }

    static void updateDistributionMetric(DistributionMetric& metric, T original,
                                         T reconstructed, int globalId = -1,
                                         int level = -1)
    {
        if (!std::isfinite(original) || !std::isfinite(reconstructed))
        {
            fmt::print(stderr, "ERROR: Non-finite source reconstruction value.\n");
            std::exit(1);
        }
        const T error = reconstructed - original;
        metric.count++;
        metric.sumError += error;
        metric.sumSquaredError += error * error;
        metric.originalMin = std::min(metric.originalMin, original);
        metric.originalMax = std::max(metric.originalMax, original);
        metric.reconstructedMin = std::min(metric.reconstructedMin, reconstructed);
        metric.reconstructedMax = std::max(metric.reconstructedMax, reconstructed);
        metric.originals.push_back(original);
        metric.reconstructed.push_back(reconstructed);
        metric.absoluteErrors.push_back(std::abs(error));
        if (std::abs(error) >= metric.maxAbsoluteError)
        {
            metric.maxAbsoluteError = std::abs(error);
            metric.maxGlobalId = globalId;
            metric.maxLevel = level;
        }
    }

    static void finalizeOutOfRange(DistributionMetric& metric)
    {
        metric.outOfRangeCount = 0;
        for (T value : metric.reconstructed)
        {
            if (value < metric.originalMin || value > metric.originalMax)
                metric.outOfRangeCount++;
        }
    }

    static void writeDistributionMetric(std::ofstream& output, const std::string& variable,
                                        const std::string& scope, const std::string& level,
                                        DistributionMetric& metric)
    {
        if (metric.count == 0)
            return;
        finalizeOutOfRange(metric);
        const T range = metric.originalMax - metric.originalMin;
        const T rmse = std::sqrt(metric.sumSquaredError / metric.count);
        const T nrmse = range > 0 ? rmse / range : std::numeric_limits<T>::quiet_NaN();
        output << variable << ',' << scope << ',' << level << ',' << metric.count << ','
               << metric.sumError / metric.count << ',' << rmse << ',' << nrmse << ','
               << percentile(metric.absoluteErrors, 0.5) << ','
               << percentile(metric.absoluteErrors, 0.95) << ','
               << percentile(metric.absoluteErrors, 0.99) << ','
               << *std::max_element(metric.absoluteErrors.begin(),
                                    metric.absoluteErrors.end()) << ','
               << metric.originalMin << ',' << metric.originalMax << ','
               << metric.reconstructedMin << ',' << metric.reconstructedMax << ','
               << metric.outOfRangeCount << ','
               << static_cast<T>(metric.outOfRangeCount) / metric.count << '\n';
    }

    RemapMeshes<T>& meshes_;
    const moab::Range& selectedSourceElements_;
    const std::vector<int>& sourceElementLevels_;
    const std::vector<std::vector<int>>& sourceCellIDs_;
    const std::vector<char>& sourceElementIsCore_;
    const std::vector<char>& sourceElementIsHeldOut_;
    const std::vector<T>& sourceCoverageFractions_;
    const std::vector<int>& sourceCoverageClasses_;
    const std::vector<char>& sourcePointEligible_;
    const std::vector<std::string>& variableNames_;
    int geometryDimension_;
    int maximumLevel_;
    mfa::PointSet<T>* sourceInput_;
    mfa::PointSet<T>* forwardApproximation_;
    mfa::PointSet<T>* sourceReconstruction_;
    mfa::PointSet<T>* roundtripApproximation_;
};

#endif // MFA_REMAP_OUTPUT_HPP
