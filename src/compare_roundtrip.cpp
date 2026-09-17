#include <moab/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace
{
struct Metric
{
    long count = 0;
    double sumDifference = 0;
    double sumSquaredDifference = 0;
    double referenceMin = std::numeric_limits<double>::max();
    double referenceMax = std::numeric_limits<double>::lowest();
    double candidateMin = std::numeric_limits<double>::max();
    double candidateMax = std::numeric_limits<double>::lowest();
    std::vector<double> absoluteDifferences;
};

[[noreturn]] void fail(const std::string& message)
{
    std::cerr << "ERROR: " << message << '\n';
    std::exit(1);
}

void require(moab::ErrorCode result, const std::string& operation)
{
    if (result != moab::MB_SUCCESS)
        fail(operation);
}

double percentile(std::vector<double> values, double probability)
{
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const double position = probability * (values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = std::min(lower + 1, values.size() - 1);
    return values[lower] + (position - lower) * (values[upper] - values[lower]);
}

template <typename T>
std::vector<T> readTag(moab::Core& mesh, const moab::Range& elements,
                       const std::string& name, int& length)
{
    moab::Tag tag;
    require(mesh.tag_get_handle(name.c_str(), tag), "read tag " + name);
    require(mesh.tag_get_length(tag, length), "read tag length " + name);
    std::vector<T> values(elements.size() * length);
    require(mesh.tag_get_data(tag, elements, values.data()), "read tag values " + name);
    return values;
}

void update(Metric& metric, double reference, double candidate)
{
    if (!std::isfinite(reference) || !std::isfinite(candidate))
        fail("encountered a non-finite round-trip value");
    const double difference = candidate - reference;
    metric.count++;
    metric.sumDifference += difference;
    metric.sumSquaredDifference += difference * difference;
    metric.referenceMin = std::min(metric.referenceMin, reference);
    metric.referenceMax = std::max(metric.referenceMax, reference);
    metric.candidateMin = std::min(metric.candidateMin, candidate);
    metric.candidateMax = std::max(metric.candidateMax, candidate);
    metric.absoluteDifferences.push_back(std::abs(difference));
}

void writeMetric(std::ofstream& output, const std::string& variable,
                 const std::string& level, Metric& metric)
{
    if (metric.count == 0)
        return;
    const double rmse = std::sqrt(metric.sumSquaredDifference / metric.count);
    const double range = metric.referenceMax - metric.referenceMin;
    output << variable << ',' << level << ',' << metric.count << ','
           << metric.sumDifference / metric.count << ',' << rmse << ','
           << (range > 0 ? rmse / range : std::numeric_limits<double>::quiet_NaN()) << ','
           << percentile(metric.absoluteDifferences, 0.5) << ','
           << percentile(metric.absoluteDifferences, 0.95) << ','
           << percentile(metric.absoluteDifferences, 0.99) << ','
           << *std::max_element(metric.absoluteDifferences.begin(),
                                metric.absoluteDifferences.end()) << ','
           << metric.referenceMin << ',' << metric.referenceMax << ','
           << metric.candidateMin << ',' << metric.candidateMax << '\n';
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::cerr << "Usage: compare_roundtrip REFERENCE.h5m CANDIDATE.h5m OUTPUT.csv "
                     "[source-variable ...]\n";
        return 2;
    }
    std::vector<std::string> variables;
    for (int i = 4; i < argc; ++i)
        variables.emplace_back(argv[i]);
    if (variables.empty())
    {
        variables = {
            "timeDaily_avg_activeTracers_temperature_3d",
            "timeDaily_avg_activeTracers_salinity_3d"
        };
    }

    moab::Core referenceMesh;
    moab::Core candidateMesh;
    require(referenceMesh.load_file(argv[1]), "load reference mesh");
    require(candidateMesh.load_file(argv[2]), "load candidate mesh");
    moab::Range referenceElements;
    moab::Range candidateElements;
    require(referenceMesh.get_entities_by_dimension(0, 2, referenceElements),
            "read reference elements");
    require(candidateMesh.get_entities_by_dimension(0, 2, candidateElements),
            "read candidate elements");
    if (referenceElements.size() != candidateElements.size())
        fail("round-trip files have different element counts");

    int referenceEligibilityLength = 0;
    int candidateEligibilityLength = 0;
    const std::vector<int> referenceEligibility = readTag<int>(
        referenceMesh, referenceElements, "roundtrip_error_eligible",
        referenceEligibilityLength);
    const std::vector<int> candidateEligibility = readTag<int>(
        candidateMesh, candidateElements, "roundtrip_error_eligible",
        candidateEligibilityLength);
    if (referenceEligibilityLength != candidateEligibilityLength ||
        referenceEligibility != candidateEligibility)
        fail("round-trip eligibility differs");

    std::ofstream output(argv[3]);
    if (!output)
        fail("open output CSV");
    output << std::setprecision(17);
    output << "variable,level,count,bias,rmse,nrmse_range,"
              "median_absolute_difference,p95_absolute_difference,"
              "p99_absolute_difference,max_absolute_difference,"
              "reference_min,reference_max,candidate_min,candidate_max\n";

    for (const std::string& variable : variables)
    {
        const std::string tagName = variable + "_roundtrip";
        int referenceLength = 0;
        int candidateLength = 0;
        const std::vector<double> reference = readTag<double>(
            referenceMesh, referenceElements, tagName, referenceLength);
        const std::vector<double> candidate = readTag<double>(
            candidateMesh, candidateElements, tagName, candidateLength);
        if (referenceLength != candidateLength ||
            referenceLength != referenceEligibilityLength ||
            reference.size() != candidate.size())
            fail("tag layout differs for " + variable);

        Metric overall;
        std::vector<Metric> perLevel(referenceLength);
        for (size_t element = 0; element < referenceElements.size(); ++element)
        {
            for (int level = 0; level < referenceLength; ++level)
            {
                const size_t index = element * referenceLength + level;
                if (!referenceEligibility[index])
                    continue;
                update(overall, reference[index], candidate[index]);
                update(perLevel[level], reference[index], candidate[index]);
            }
        }
        writeMetric(output, variable, "overall", overall);
        for (int level = 0; level < referenceLength; ++level)
            writeMetric(output, variable, std::to_string(level), perLevel[level]);
    }
    return 0;
}
