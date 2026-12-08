using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using TMDB.Shared;

string inputPath = args.Length > 0
    ? SolutionPaths.Resolve(args[0])
    : Path.Combine(SolutionPaths.Root, "data", "TMDB5000", "cleaned_ml_net", "tmdb_5000_movies_clean.csv");
string artifactDirectory = args.Length > 1
    ? SolutionPaths.Resolve(args[1])
    : Path.Combine(SolutionPaths.Root, "artifacts");
if (!File.Exists(inputPath))
    throw new FileNotFoundException("Не знайдено очищений CSV. Спочатку запустіть TMDBDataPrep або передайте шлях до tmdb_5000_movies_clean.csv.", inputPath);

List<MovieModelInput> rows = MovieCsvReader.Read(inputPath);
if (rows.Count < 10)
    throw new InvalidDataException("Для поділу на навчальну і тестову вибірки потрібно щонайменше 10 записів.");

Directory.CreateDirectory(artifactDirectory);
var ml = new MLContext(seed: 42);
IDataView data = ml.Data.LoadFromEnumerable(rows);
var split = ml.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);

// Ціль: vote_average. Ознаки — числові метадані фільму.
// NormalizeMeanVariance навчається в pipeline лише на train split.
var pipeline = ml.Transforms.Concatenate(
        "Features",
        nameof(MovieModelInput.Budget),
        nameof(MovieModelInput.Popularity),
        nameof(MovieModelInput.Revenue),
        nameof(MovieModelInput.Runtime),
        nameof(MovieModelInput.VoteCount))
    .Append(ml.Transforms.NormalizeMeanVariance("Features"))
    .Append(ml.Regression.Trainers.Sdca(
        labelColumnName: "Label",
        featureColumnName: "Features"));

ITransformer model = pipeline.Fit(split.TrainSet);
IDataView scoredTest = model.Transform(split.TestSet);
RegressionMetrics metrics = ml.Regression.Evaluate(scoredTest, labelColumnName: "Label", scoreColumnName: "Score");

string modelPath = Path.Combine(artifactDirectory, "tmdb_vote_average_sdca.zip");
ml.Model.Save(model, split.TrainSet.Schema, modelPath);

// Експортуємо той самий навчений pipeline у формат ONNX.
string onnxModelPath = Path.Combine(artifactDirectory, "tmdb_vote_average_sdca.onnx");
using (var onnxStream = File.Create(onnxModelPath))
    ml.Model.ConvertToOnnx(model, split.TrainSet, onnxStream, "Score");

string metricsPath = Path.Combine(artifactDirectory, "evaluation_metrics.json");
var report = new
{
    Trainer = "SdcaRegressionTrainer",
    Target = "vote_average",
    Features = new[] { "budget", "popularity", "revenue", "runtime", "vote_count" },
    TrainingRows = split.TrainSet.GetRowCount(),
    TestRows = split.TestSet.GetRowCount(),
    metrics.MeanAbsoluteError,
    metrics.RootMeanSquaredError,
    metrics.MeanSquaredError,
    metrics.RSquared
};
File.WriteAllText(metricsPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));

Console.WriteLine("Тренер: SdcaRegressionTrainer");
Console.WriteLine("Ціль: vote_average");
Console.WriteLine($"Train rows: {report.TrainingRows:N0}; test rows: {report.TestRows:N0}");
Console.WriteLine($"MAE:  {metrics.MeanAbsoluteError:F4}");
Console.WriteLine($"RMSE: {metrics.RootMeanSquaredError:F4}");
Console.WriteLine($"MSE:  {metrics.MeanSquaredError:F4}");
Console.WriteLine($"R²:   {metrics.RSquared:F4}");
Console.WriteLine($"Модель збережено: {modelPath}");
Console.WriteLine($"ONNX-модель збережено: {onnxModelPath}");
Console.WriteLine($"Метрики збережено: {metricsPath}");
