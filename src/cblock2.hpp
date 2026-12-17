//--------------------------------------------------------------
// A custom block for climate remapping
//--------------------------------------------------------------
#ifndef MFA_REMAP_CBLOCK2_HPP
#define MFA_REMAP_CBLOCK2_HPP

#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

#include <diy/assigner.hpp>
#include <diy/decomposition.hpp>
#include <diy/io/block.hpp>
#include <diy/master.hpp>
#include <mfa/block_base.hpp>
#include <mfa/mfa.hpp>

#include "remap_domain.hpp"
#include "remap_models.hpp"
#include "remap_output.hpp"

template <typename T>
struct CBlock2 : public BlockBase<T>
{
    using Base = BlockBase<T>;
    using Base::approx;
    using Base::dom_dim;
    using Base::input;
    using Base::mfa;

    static constexpr int geomDim = RemapDomain<T>::GeometryDimension;
    static constexpr int parameterDim = RemapDomain<T>::ParameterDimension;

    int verbose = 0;
    std::vector<std::string> varNames;
    bool dumpMatrices = false;
    bool writeLegacyRemapTags = true;
    bool useDeterministicTargetPlane = false;
    bool combineScienceVariables = false;
    bool reverseSerializationActivated = false;
    bool uniformVerticalKnots = false;
    bool fieldAdaptiveVerticalKnots = false;
    T fieldKnotGamma = static_cast<T>(0.65);
    T fieldKnotFloor = static_cast<T>(0.10);
    T fieldKnotCap = static_cast<T>(0.95);
    bool cellAverageMetrics = false;
    T conservationWeight = 0;
    int conservationTiles = 0;
    T holdoutFraction = 0;
    unsigned int holdoutSeed = 42;

    std::unique_ptr<RemapMeshes<T>> remapMeshes;
    std::unique_ptr<RemapDomain<T>> remapDomain;
    RemapModels<T> remapModels;

    CBlock2() = default;
    virtual ~CBlock2() = default;

    static void* create() { return mfa::create<CBlock2>(); }
    static void destroy(void* block) { mfa::destroy<CBlock2>(block); }

    static void add(int gid, const Bounds<T>& core, const Bounds<T>& bounds,
                    const Bounds<T>& domain, const RCLink<T>& link,
                    diy::Master& master, int domainDimension, int pointDimension,
                    T ghostFactor = 0.0)
    {
        mfa::add<CBlock2, T>(gid, core, bounds, domain, link, master,
                             domainDimension, pointDimension, ghostFactor);
    }

    static void save(const void* block, diy::BinaryBuffer& buffer)
    {
        mfa::save<CBlock2, T>(block, buffer);
    }

    static void load(void* block, diy::BinaryBuffer& buffer)
    {
        mfa::load<CBlock2, T>(block, buffer);
    }

    void configureForRoundTrip()
    {
        writeLegacyRemapTags = false;
        useDeterministicTargetPlane = true;
        combineScienceVariables = true;
    }

    void initMOAB(MPI_Comm communicator)
    {
        if (dom_dim != parameterDim)
        {
            fmt::print(stderr, "ERROR: Climate remapping requires dom_dim={}.\n", parameterDim);
            std::exit(1);
        }
        remapMeshes = std::make_unique<RemapMeshes<T>>(communicator);
        typename RemapDomain<T>::Configuration configuration;
        configuration.verbose = verbose;
        configuration.variableNames = varNames;
        configuration.deterministicTargetPlane = useDeterministicTargetPlane;
        configuration.combineScienceVariables = combineScienceVariables;
        configuration.conservationTiles = conservationTiles;
        configuration.cellAverageMetrics = cellAverageMetrics;
        configuration.holdoutFraction = holdoutFraction;
        configuration.holdoutSeed = holdoutSeed;
        remapDomain = std::make_unique<RemapDomain<T>>(*remapMeshes, std::move(configuration));
    }

    template <typename V>
    void readTargetData(const diy::Master::ProxyWithLink& cp, std::string filename)
    {
        remapDomain->template readTargetData<V>(cp, filename);
    }

    template <typename V>
    void readSourceData(const diy::Master::ProxyWithLink& cp, std::string filename)
    {
        remapDomain->template readSourceData<V>(cp, filename);
    }

    template <typename V>
    void readTargetDataFull()
    {
        remapDomain->template readTargetDataFull<V>();
    }

    void classifySourceCoverage()
    {
        remapDomain->classifySourceCoverage();
    }

    void setParameterizations()
    {
        remapDomain->setParameterizations();
    }

    VerticalKnotConfig<T> verticalKnotConfig() const
    {
        VerticalKnotConfig<T> cfg;
        cfg.uniform = uniformVerticalKnots;
        cfg.fieldAdaptive = fieldAdaptiveVerticalKnots;
        cfg.gamma = fieldKnotGamma;
        cfg.floor = fieldKnotFloor;
        cfg.maxPerGap = fieldKnotCap;
        return cfg;
    }

    void fitSourceOnly(const diy::Master::ProxyWithLink& cp, mfa::MFAInfo& info)
    {
        remapDomain->setSourceOnlyParameterization();
        this->setup_MFA(cp, info);
        remapModels.fitSource(*mfa, *remapDomain, info, dumpMatrices, conservationWeight,
                              nullptr, verticalKnotConfig());
        input = remapDomain->releaseSource().release();
    }

    void computeRemap(mfa::MFAInfo& info)
    {
        auto forwardApproximation = remapModels.applyForward(
            *mfa, *remapDomain, info, dumpMatrices, conservationWeight, verticalKnotConfig());

        using Database = typename RemapMeshes<T>::Database;
        moab::Tag locationTag = remapMeshes->targetTag("ROMS3DLocations");
        const int locationTagLength = remapMeshes->tagLength(
            Database::Target, locationTag, "ROMS3DLocations");

        const size_t expectedTargetPoints =
            remapMeshes->targetElements().size() * locationTagLength;
        if (static_cast<size_t>(forwardApproximation->npts) != expectedTargetPoints)
        {
            fmt::print(stderr,
                       "ERROR: Decoded point count {} does not match {} target elements x {} levels.\n",
                       forwardApproximation->npts, remapMeshes->targetElements().size(),
                       locationTagLength);
            std::exit(1);
        }

        if (writeLegacyRemapTags)
            output(forwardApproximation.get()).writeLegacyTargetTags(
                *forwardApproximation, locationTagLength);
        fmt::print(stderr, "ROMS3DLocations tag length: {}\n", locationTagLength);
        fmt::print(stderr, "forward approximation npts: {}\n", forwardApproximation->npts);
        fmt::print(stderr, "Expected ROMS elements: {}\n",
                   forwardApproximation->npts / locationTagLength);
        fmt::print(stderr, "Actual ROMS elements: {}\n",
                   remapMeshes->targetElements().size());

        input = remapDomain->releaseSource().release();
        remapDomain->releaseTarget();
        approx = forwardApproximation.release();
    }

  private:
    RemapOutput<T> output(mfa::PointSet<T>* forwardApproximation = nullptr)
    {
        return RemapOutput<T>(
            *remapMeshes, remapDomain->selectedSourceElements(),
            remapDomain->sourceElementLevels(), remapDomain->sourceCellIDs(),
            remapDomain->sourceElementIsCore(), remapDomain->sourceElementIsHeldOut(),
            remapDomain->sourceCoverageFractions(), remapDomain->sourceCoverageClasses(),
            remapDomain->sourcePointEligible(), remapDomain->variableNames(), geomDim,
            remapDomain->maximumLevel(), input,
            forwardApproximation ? forwardApproximation : approx,
            remapModels.sourceReconstruction(),
            remapModels.roundtripApproximation());
    }

  public:
    void writeForwardRemapH5M(const std::string& filename)
    {
        output().writeForwardRemapH5M(filename);
    }

    void writeSourceReconstructionMetrics(const std::string& filename)
    {
        output().writeSourceReconstructionMetrics(filename);
    }

    void writeCellAverageMetrics(const std::string& filename)
    {
        if (!mfa || !input || !remapModels.sourceReconstruction())
        {
            fmt::print(stderr, "ERROR: Forward MFA and source reconstruction must be ready before cell-average metrics.\n");
            std::exit(1);
        }
        const auto geometry = remapDomain->cellIntegralGeometry();
        remap_cell_integrals::evaluateAndWriteMetrics(
            *mfa, *input, *remapModels.sourceReconstruction(), geometry,
            remapDomain->sourceCellIDs(), remapDomain->sourceElementIsCore(),
            remapDomain->sourceElementIsHeldOut(), remapDomain->variableNames(),
            geomDim, remapDomain->maximumLevel(), filename);
    }

    void writeSourceLevelSliceCSV(int level, const std::string& filename)
    {
        if (!input || !remapModels.sourceReconstruction())
        {
            fmt::print(stderr, "ERROR: Source reconstruction must be ready before dumping level slice.\n");
            std::exit(1);
        }
        const auto& cellIDs = remapDomain->sourceCellIDs();
        const auto& isCore = remapDomain->sourceElementIsCore();
        const auto& recon = *remapModels.sourceReconstruction();
        const auto& vnames = remapDomain->variableNames();
        const int nVars = static_cast<int>(vnames.size());
        const T minH = remapDomain->minHeight();
        const T maxH = remapDomain->maxHeight();
        constexpr double rad2deg = 180.0 / 3.14159265358979323846;

        std::ofstream out(filename);
        out << std::setprecision(10);
        out << "col_idx,lon,lat,u1,u2,u3,depth_m";
        for (int v = 0; v < nVars; ++v)
            out << ",true_" << v << ",mfa_" << v << ",err_" << v;
        out << "\n";

        for (size_t e = 0; e < cellIDs.size(); ++e)
        {
            if (e >= isCore.size() || !isCore[e])
                continue;
            if (level < 0 || static_cast<size_t>(level) >= cellIDs[e].size())
                continue;
            const int cid = cellIDs[e][level];
            const double x = static_cast<double>(input->domain(cid, 0));
            const double y = static_cast<double>(input->domain(cid, 1));
            const double z = static_cast<double>(input->domain(cid, 2));
            const double r = std::sqrt(x * x + y * y + z * z);
            const double lon = std::atan2(y, x) * rad2deg;
            const double lat = std::asin(std::max(-1.0, std::min(1.0, z / r))) * rad2deg;
            const double u1 = static_cast<double>(input->params->param_list(cid, 0));
            const double u2 = static_cast<double>(input->params->param_list(cid, 1));
            const double u3 = static_cast<double>(input->params->param_list(cid, 2));
            const double depthM = -(static_cast<double>(minH) + u3 * static_cast<double>(maxH - minH));
            out << e << "," << lon << "," << lat << "," << u1 << "," << u2 << "," << u3 << "," << depthM;
            for (int v = 0; v < nVars; ++v)
            {
                const double tval = static_cast<double>(input->domain(cid, geomDim + v));
                const double mval = static_cast<double>(recon.domain(cid, geomDim + v));
                out << "," << tval << "," << mval << "," << (mval - tval);
            }
            out << "\n";
        }
    }

    void writeTargetFieldMetrics(const std::string& filename)
    {
        output().writeTargetFieldMetrics(filename);
    }

    void writeRoundtripResults(const std::string& h5mFilename,
                               const std::string& metricsFilename,
                               const std::string& decompositionFilename)
    {
        output().writeRoundtripResults(
            h5mFilename, metricsFilename, decompositionFilename);
    }

    void writeVTK()
    {
        output().writeVTK();
    }

    void remap(const diy::Master::ProxyWithLink& cp, mfa::MFAInfo& info)
    {
        setParameterizations();
        this->setup_MFA(cp, info);
        computeRemap(info);
    }

    void reverseRemap(mfa::MFAInfo info)
    {
        if (!input || !approx)
        {
            fmt::print(stderr, "ERROR: Forward remap must complete before reverse remapping.\n");
            std::exit(1);
        }

        using Database = typename RemapMeshes<T>::Database;
        moab::Tag locationTag = remapMeshes->targetTag("ROMS3DLocations");
        const int locationTagLength = remapMeshes->tagLength(
            Database::Target, locationTag, "ROMS3DLocations");

        remapModels.applyReverse(
            info, *approx, *input, remapDomain->targetHeights(),
            remapMeshes->targetElements().size(), locationTagLength,
            remapDomain->minHeight(), remapDomain->maxHeight(), parameterDim, geomDim,
            remapDomain->variableNames());
    }

    // Terminal state transition: after this call the BlockBase fields describe
    // the reverse model and should only be serialized or destroyed.
    void activateReverseMFAForSerialization()
    {
        if (reverseSerializationActivated)
        {
            fmt::print(stderr, "ERROR: Reverse serialization is already active.\n");
            std::exit(1);
        }
        if (!remapModels.reverseMFA())
        {
            fmt::print(stderr, "ERROR: Reverse MFA is not available for serialization.\n");
            std::exit(1);
        }
        std::unique_ptr<mfa::MFA<T>> forwardMFA(mfa);
        mfa = remapModels.exchangeReverseMFA(std::move(forwardMFA)).release();

        std::unique_ptr<mfa::PointSet<T>> sourceInput(input);
        input = approx;
        approx = remapModels.exchangeRoundtripApproximation(std::move(sourceInput)).release();
        reverseSerializationActivated = true;
    }

    void print_model(const diy::Master::ProxyWithLink& cp)
    {
        RemapModels<T>::printModel(mfa, cp.gid());
    }
};

#endif // MFA_REMAP_CBLOCK2_HPP
