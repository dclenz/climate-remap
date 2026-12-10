#ifndef MFA_REMAP_CONSERVATION_HPP
#define MFA_REMAP_CONSERVATION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <mfa/mfa.hpp>

template <typename T>
struct ConservationLayer
{
    T bottom;
    T top;
    T thickness;
};

template <typename T>
struct ConservationFootprint
{
    int tile;
    T x;
    T y;
    T area;
};

template <typename T>
struct ConservationGeometry
{
    int tilesPerAxis = 0;
    T minHeight = 0;
    T maxHeight = 0;
    std::vector<ConservationLayer<T>> layers;
    std::vector<std::vector<ConservationFootprint<T>>> footprints;
};

namespace remap_conservation
{
// Eigen's matrix-free product applies the patch update without forming the
// dense outer product from the global patch.
template <typename T>
class NormalOperator;
}

namespace Eigen::internal
{
template <typename T>
struct traits<remap_conservation::NormalOperator<T>> : traits<SparseMatrix<T>> {};
}

namespace remap_conservation
{
template <typename T>
class NormalOperator : public Eigen::EigenBase<NormalOperator<T>>
{
  public:
    using Scalar = T;
    using RealScalar = T;
    using StorageIndex = int;
    enum { ColsAtCompileTime = Eigen::Dynamic, MaxColsAtCompileTime = Eigen::Dynamic,
           IsRowMajor = false };

    NormalOperator(const SparseMatrixX<T>& normal, const SparseMatrixX<T>& penalty,
                   const VectorX<T>& scale) : normal_(normal), penalty_(penalty), scale_(scale) {}

    Eigen::Index rows() const { return normal_.rows(); }
    Eigen::Index cols() const { return normal_.cols(); }

    template <typename Rhs>
    Eigen::Product<NormalOperator, Rhs, Eigen::AliasFreeProduct>
    operator*(const Eigen::MatrixBase<Rhs>& rhs) const
    {
        return {*this, rhs.derived()};
    }

    template <typename Rhs>
    VectorX<T> multiply(const Rhs& rhs) const
    {
        const VectorX<T> x = scale_.cwiseProduct(rhs);
        const VectorX<T> patchValues = penalty_.transpose() * x;
        VectorX<T> result = normal_ * x;
        result.noalias() += penalty_ * patchValues;
        return scale_.cwiseProduct(result);
    }

  private:
    const SparseMatrixX<T>& normal_;
    const SparseMatrixX<T>& penalty_;
    const VectorX<T>& scale_;
};
}

namespace Eigen::internal
{
template <typename T, typename Rhs>
struct generic_product_impl<remap_conservation::NormalOperator<T>, Rhs,
                            SparseShape, DenseShape, GemvProduct> :
    generic_product_impl_base<remap_conservation::NormalOperator<T>, Rhs,
        generic_product_impl<remap_conservation::NormalOperator<T>, Rhs>>
{
    template <typename Dest>
    static void scaleAndAddTo(Dest& dst, const remap_conservation::NormalOperator<T>& op,
                              const Rhs& rhs, const T& alpha)
    {
        dst += alpha * op.multiply(rhs);
    }
};
}

namespace remap_conservation
{
template <typename T>
struct PatchIntegrals
{
    SparseMatrixX<T> basisMeans; // columns are patch-average basis coefficients
    MatrixX<T> targetMeans;
    VectorX<T> volumes;
    std::vector<int> tiles; // -1 is the global patch
};

template <typename T>
PatchIntegrals<T> buildPatchIntegrals(
    const mfa::MFA_Data<T>& model, const mfa::PointSet<T>& source,
    const ConservationGeometry<T>& geometry, const std::vector<std::vector<int>>& cellIds,
    const std::vector<char>* skipColumns = nullptr)
{
    struct Accumulator
    {
        explicit Accumulator(int dimensions) : integral(VectorX<T>::Zero(dimensions)) {}
        T volume = 0;
        VectorX<T> integral;
        std::unordered_map<int, T> basis;
    };

    const auto& controls = model.tmesh.tensor_prods[0].nctrl_pts;
    const VectorXi integratedOrder = model.p + VectorXi::Constant(3, 2);
    mfa::BasisFunInfo<T> scratch(integratedOrder);
    std::array<std::vector<T>, 2> horizontal;
    for (int dim = 0; dim < 2; ++dim)
        horizontal[dim].resize(model.p(dim) + 1);
    std::map<int, Accumulator> wetTiles;
    const T depthRange = geometry.maxHeight - geometry.minHeight;

    for (size_t column = 0; column < geometry.footprints.size(); ++column)
    {
        if (skipColumns && column < skipColumns->size() && (*skipColumns)[column])
            continue;
        const auto& pieces = geometry.footprints[column];
        if (pieces.empty())
            continue;
        // Integrate each vertical basis over the part of the native layer
        // contained in the model's height bounds.
        VectorX<T> vertical = VectorX<T>::Zero(controls(2));
        VectorX<T> meshIntegral = VectorX<T>::Zero(model.dim());
        T totalThickness = 0;
        for (int cell : cellIds[column])
        {
            const auto& layer = geometry.layers[cell];
            if (!std::isfinite(layer.thickness) || layer.thickness < 0 ||
                !std::isfinite(layer.bottom) || !std::isfinite(layer.top))
                throw std::runtime_error("Invalid MPAS layer geometry for conservation.");
            const T bottom = std::max(layer.bottom, geometry.minHeight);
            const T top = std::min(layer.top, geometry.maxHeight);
            const T wetThickness = top - bottom;
            if (wetThickness <= 0)
                continue;
            const T a = (bottom - geometry.minHeight) / depthRange;
            const T b = (top - geometry.minHeight) / depthRange;
            const auto field = source.domain.row(cell).segment(model.min_dim, model.dim());
            if (!field.allFinite())
                throw std::runtime_error("Non-finite MPAS field value for conservation.");
            const int spanA = model.tmesh.FindSpan(2, a);
            const int spanB = model.tmesh.FindSpan(2, b);
            for (int z = spanA - model.p(2); z <= spanB; ++z)
                vertical(z) += depthRange * model.IntBasisFun(2, z, a, b, spanA, spanB, scratch);
            meshIntegral += wetThickness * field.transpose();
            totalThickness += wetThickness;
        }
        if (totalThickness == 0)
            continue;

        for (const auto& piece : pieces)
        {
            auto& tile = wetTiles.try_emplace(piece.tile, model.dim()).first->second;
            tile.volume += piece.area * totalThickness;
            tile.integral += piece.area * meshIntegral;
            const std::array<T, 2> uv = {piece.x, piece.y};
            std::array<int, 2> start;
            for (int dim = 0; dim < 2; ++dim)
            {
                const int span = model.tmesh.FindSpan(dim, uv[dim]);
                start[dim] = span - model.p(dim);
                model.FastBasisFuns(dim, uv[dim], span, horizontal[dim], scratch);
            }
            for (int z = 0; z < vertical.size(); ++z)
                for (int y = 0; y <= model.p(1); ++y)
                    for (int x = 0; x <= model.p(0); ++x)
                    {
                        const T coefficient =
                            piece.area * vertical(z) * horizontal[1][y] * horizontal[0][x];
                        if (coefficient != 0)
                        {
                            const int index = (z * controls(1) + start[1] + y) * controls(0) + start[0] + x;
                            tile.basis[index] += coefficient;
                        }
                    }
        }
    }

    if (wetTiles.empty())
        throw std::runtime_error("Conservation patches contain no wet MPAS volume.");

    // Summing tile integrals gives the global integral over the same footprint.
    // Each tile is still recorded when another tile has zero wet volume.
    const bool includeTiles = geometry.tilesPerAxis > 1;
    const size_t count = 1 + (includeTiles ? wetTiles.size() : 0);
    PatchIntegrals<T> patches{
        SparseMatrixX<T>(controls.prod(), count), MatrixX<T>::Zero(count, model.dim()),
        VectorX<T>::Zero(count), {-1}};
    VectorX<T> globalBasis = VectorX<T>::Zero(controls.prod());
    std::vector<Eigen::Triplet<T>> entries;
    for (const auto& [tile, data] : wetTiles)
    {
        patches.volumes(0) += data.volume;
        patches.targetMeans.row(0) += data.integral.transpose();
        for (const auto& [index, coefficient] : data.basis)
            globalBasis(index) += coefficient;
        if (includeTiles)
        {
            const int patch = patches.tiles.size();
            patches.tiles.push_back(tile);
            patches.volumes(patch) = data.volume;
            patches.targetMeans.row(patch) = data.integral.transpose() / data.volume;
            for (const auto& [index, coefficient] : data.basis)
                entries.emplace_back(index, patch, coefficient / data.volume);
        }
    }
    patches.targetMeans.row(0) /= patches.volumes(0);
    for (int index = 0; index < globalBasis.size(); ++index)
        if (globalBasis(index) != 0)
            entries.emplace_back(index, 0, globalBasis(index) / patches.volumes(0));
    patches.basisMeans.setFromTriplets(entries.begin(), entries.end());
    return patches;
}

template <typename T>
void encodeScience(mfa::MFA_Data<T>& model, const mfa::PointSet<T>& source,
                   const mfa::MFAInfo& info, T weight, const PatchIntegrals<T>& patches)
{
    auto& tensor = model.tmesh.tensor_prods[0];
    const int nctrl = tensor.nctrl_pts.prod();
    mfa::Encoder<T> encoder(model, source, info.verbose);
    SparseMatrixX<T> normal(nctrl, nctrl);
    MatrixX<T> rhs;
    {
        SparseMatrixX<T> design(source.npts, nctrl);
        SparseMatrixX<T> transposed(nctrl, source.npts);
        encoder.CollMatrixUnified(0, design, transposed);
        rhs = transposed * source.domain.middleCols(model.min_dim, model.dim());
        if (info.regularization > 0)
        {
            SparseMatrixX<T> second(nctrl, nctrl * model.dom_dim);
            encoder.ConsMatrix(0, 2, info.regularization, design, transposed,
                               source.mins(), source.maxs(), second);
            if (info.reg1and2)
            {
                SparseMatrixX<T> first(nctrl, nctrl * model.dom_dim);
                encoder.ConsMatrix(0, 1, info.regularization, design, transposed,
                                   source.mins(), source.maxs(), first);
                transposed.conservativeResize(nctrl, source.npts + first.cols() + second.cols());
                transposed.middleCols(source.npts, first.cols()) = first;
            }
            else
                transposed.conservativeResize(nctrl, source.npts + second.cols());
            transposed.rightCols(second.cols()) = second;
            transposed.makeCompressed();
        }
#ifdef MFA_TBB
        design = transposed.transpose();
        const int sparsity = (2 * model.p + VectorXi::Ones(model.dom_dim)).prod();
        encoder.MatProdThreaded(transposed, design, normal, sparsity);
#else
        normal = transposed * transposed.transpose();
#endif
    }

    // The pointwise term is a sum over samples in MFA. Multiply the patch loss
    // by npts so the input weight is relative to the mean pointwise loss.
    SparseMatrixX<T> penalty = patches.basisMeans;
    MatrixX<T> targets = patches.targetMeans;
    VectorX<T> diagonal = normal.diagonal();
    using Column = typename SparseMatrixX<T>::InnerIterator;
    for (int patch = 0; patch < penalty.cols(); ++patch)
    {
        const int divisor = patch == 0 ? 1 : penalty.cols() - 1;
        const T factor = std::sqrt(weight) * std::sqrt(T(source.npts) / divisor);
        targets.row(patch) *= factor;
        for (Column coefficient(penalty, patch); coefficient; ++coefficient)
        {
            coefficient.valueRef() *= factor;
            diagonal(coefficient.row()) += coefficient.value() * coefficient.value();
        }
    }
    rhs.noalias() += penalty * targets;

    // Symmetric Jacobi scaling retains the unmodified solution. An unused
    // control can have a zero diagonal and contributes nothing to the solve.
    const VectorX<T> scale = diagonal.unaryExpr([](T value)
    {
        return value > 0 ? T(1) / std::sqrt(value) : T(1);
    });
    NormalOperator<T> system(normal, penalty, scale);
    Eigen::ConjugateGradient<NormalOperator<T>, Eigen::Lower | Eigen::Upper,
                             Eigen::IdentityPreconditioner> solver;
    solver.setTolerance(1e-8);
    solver.compute(system);
    for (int field = 0; field < rhs.cols(); ++field)
    {
        const VectorX<T> solution = solver.solve(scale.cwiseProduct(rhs.col(field)));
        if (solver.info() != Eigen::Success || !solution.allFinite())
            throw std::runtime_error(fmt::format(
                "Conservation solve failed for field {} after {} iterations (relative residual {}).",
                field, solver.iterations(), solver.error()));
        fmt::print(stderr, "Conservation CG field {}: iterations={} rel_err={:.3e}\n",
                   field, solver.iterations(), solver.error());
        tensor.ctrl_pts.col(field) = scale.cwiseProduct(solution);
    }
    tensor.weights.setOnes();
}

template <typename T>
void encode(mfa::MFA<T>& model, const mfa::PointSet<T>& fitSource,
            const mfa::PointSet<T>& evalSource, const mfa::MFAInfo& info,
            T weight, const ConservationGeometry<T>& geometry,
            const std::vector<std::vector<int>>& cellIds,
            const std::vector<char>& heldOutColumns,
            const std::vector<std::string>& names)
{
    if (model.nvars() != 1 || model.var(0).ntensors() != 1 ||
        model.dom_dim != 3 || fitSource.is_structured() || info.weighted)
        throw std::runtime_error("Conservation requires one unweighted 3D science tensor.");

    // MFA exposes only a const view of the science model. The owning model is
    // mutable here, and the encoder populates its control points in place.
    auto& science = const_cast<mfa::MFA_Data<T>&>(model.var(0));
    const auto diagPatches = buildPatchIntegrals(science, evalSource, geometry, cellIds);
    const bool hasHoldout = std::any_of(heldOutColumns.begin(), heldOutColumns.end(),
                                        [](char flag) { return flag != 0; });
    if (weight > 0)
    {
        model.FixedEncodeGeom(fitSource, info.weighted);
        if (hasHoldout)
        {
            const auto fitPatches = buildPatchIntegrals(
                science, evalSource, geometry, cellIds, &heldOutColumns);
            encodeScience(science, fitSource, info, weight, fitPatches);
        }
        else
            encodeScience(science, fitSource, info, weight, diagPatches);
    }
    else
        model.FixedEncode(fitSource, info.regularization, info.reg1and2, info.weighted);

    const auto& patches = diagPatches;

    const MatrixX<T> fittedMeans = patches.basisMeans.transpose() *
                                   science.tmesh.tensor_prods[0].ctrl_pts;
    std::ofstream report("conservation_metrics.csv");
    report << std::setprecision(std::numeric_limits<T>::max_digits10);
    report << "field,patch,tile_x,tile_y,wet_volume,mesh_integral,mfa_integral,"
              "integral_error,mean_error\n";
    for (int patch = 0; patch < patches.volumes.size(); ++patch)
    {
        const int tile = patches.tiles[patch];
        for (int field = 0; field < names.size(); ++field)
        {
            const T target = patches.targetMeans(patch, field);
            const T fitted = fittedMeans(patch, field);
            const T volume = patches.volumes(patch);
            report << names[field] << ',' << (tile < 0 ? "global" : "tile") << ',';
            if (tile < 0)
                report << ',';
            else
                report << tile % geometry.tilesPerAxis << ',' << tile / geometry.tilesPerAxis;
            report << ',' << volume << ',' << target * volume << ',' << fitted * volume << ','
                   << (fitted - target) * volume << ',' << fitted - target << '\n';
        }
    }
    report.close();
    if (!report)
        throw std::runtime_error("Failed to write conservation_metrics.csv.");
}
}

#endif
